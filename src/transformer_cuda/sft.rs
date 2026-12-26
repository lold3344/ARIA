use super::*;
use rand::{rngs::StdRng, SeedableRng};

// The index is in source order. Sample records, not windows, without replacement.
fn split_sources(sources: &[SeqSourceInfo]) -> (Vec<usize>, Vec<usize>) {
    let mut train = Vec::with_capacity(sources.len());
    let mut validation = Vec::new();
    let mut start = 0;
    for file in sources.chunk_by(|a, b| a.file_id == b.file_id) {
        let records = || file.chunk_by(|a, b| a.line_no == b.line_no);
        let mut remaining = records().count();
        // Round to the nearest percent quota, keeping singletons in training.
        let mut needed = ((remaining + 50) / 100).max(1).min(remaining - 1);
        let mut rng = StdRng::seed_from_u64(0x5346_5400_0000_0000 | u64::from(file[0].file_id));
        for record in records() {
            let end = start + record.len();
            if needed > 0 && rng.gen_range(0..remaining) < needed {
                validation.extend(start..end);
                needed -= 1;
            } else {
                train.extend(start..end);
            }
            remaining -= 1;
            start = end;
        }
    }
    (train, validation)
}

fn step_lr(peak: f32, step: usize, warmup: usize, total: usize) -> f32 {
    if step <= warmup {
        return peak * (step as f32 / warmup as f32);
    }
    let peak_step = warmup.max(1);
    let progress = (step - peak_step) as f32 / (total - peak_step).max(1) as f32;
    peak * (0.55 + 0.45 * (std::f32::consts::PI * progress).cos())
}

struct Batch {
    seqs: Vec<Vec<usize>>,
    masks: Vec<Vec<f32>>,
    tokens: usize,
}

fn validation_loss(
    model: &mut TransformerModel,
    validation: &[usize],
    batch_size: usize,
    read_batch: impl Fn(&[usize]) -> anyhow::Result<Batch>,
) -> anyhow::Result<f64> {
    let mut loss_sum = 0.0;
    let mut tokens = 0;
    for indices in validation.chunks(batch_size) {
        let batch = read_batch(indices)?;
        let loss = model.eval_batch_masked(&batch.seqs, &batch.masks);
        anyhow::ensure!(loss.is_finite(), "Non-finite SFT validation loss: {loss}");
        loss_sum += f64::from(loss) * batch.tokens as f64;
        tokens += batch.tokens;
    }
    anyhow::ensure!(tokens > 0, "No validation targets in SFT cache");
    Ok(loss_sum / tokens as f64)
}

fn setting<T: std::str::FromStr>(name: &str, default: T) -> anyhow::Result<T> {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid {name}: {value}")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => anyhow::bail!("Invalid {name}: {e}"),
    }
}

/// Saves the best validated checkpoint. The in-memory model stays at the last step.
pub fn finetune_from_files(
    model: &mut TransformerModel,
    tokenizer: &mut Tokenizer,
    data_dir: &str,
    selected_files: &[std::path::PathBuf],
    checkpoint_path: &str,
) -> anyhow::Result<()> {
    let lr = setting("ARIA_SFT_LR", 5e-5f32)?;
    let warmup = setting("ARIA_SFT_WARMUP", 50usize)?;
    let batch_size = setting("ARIA_SFT_BATCH_SIZE", 64usize)?;
    let epochs = setting("ARIA_SFT_EPOCHS", 2usize)?;
    let eval_every = setting("ARIA_SFT_EVAL_EVERY", 100usize)?;
    let patience = setting("ARIA_SFT_PATIENCE", 3usize)?;
    anyhow::ensure!(lr.is_finite() && lr > 0.0, "Invalid ARIA_SFT_LR");
    anyhow::ensure!(batch_size > 0, "ARIA_SFT_BATCH_SIZE must be positive");
    anyhow::ensure!(epochs > 0, "ARIA_SFT_EPOCHS must be positive");
    anyhow::ensure!(eval_every > 0, "ARIA_SFT_EVAL_EVERY must be positive");
    anyhow::ensure!(patience > 0, "ARIA_SFT_PATIENCE must be positive");

    let max_len = MAX_TOKENS_PER_SEQ.min(model.max_seq_len);
    let max_seqs = std::env::var("ARIA_MAX_SEQS")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?;
    let mut files = selected_files.to_vec();
    if let Some(path) = std::env::var_os("ARIA_SFT_VALIDATION") {
        anyhow::ensure!(max_seqs.is_none(), "Do not cap a cache with external validation");
        let path = fs::canonicalize(path)?;
        for file in selected_files {
            anyhow::ensure!(fs::canonicalize(file)? != path, "Validation file is also in training");
        }
        files.push(path);
    }
    let (cache_path, index_path, _) = super::prepare_sft_cache(
        tokenizer,
        data_dir,
        &files,
        max_len,
        MIN_TOKENS_PER_SEQ,
        max_seqs,
    )?;
    let offsets = load_seq_index(&index_path)?;
    let sources = load_seq_sources(&index_path)?;
    anyhow::ensure!(offsets.len() == sources.len(), "Inconsistent SFT index");
    let n = offsets.len().min(max_seqs.unwrap_or(usize::MAX));
    let (mut train, validation) = if files.len() > selected_files.len() {
        (0..n).partition::<Vec<_>, _>(|&i| (sources[i].file_id as usize) < selected_files.len())
    } else {
        split_sources(&sources[..n])
    };
    anyhow::ensure!(!train.is_empty(), "No usable SFT training records");
    anyhow::ensure!(
        !validation.is_empty(),
        "SFT needs at least two usable records in one dataset for validation"
    );
    let total_steps = epochs
        .checked_mul(train.len().div_ceil(batch_size))
        .ok_or_else(|| anyhow::anyhow!("SFT step count overflow"))?;
    let warmup = warmup.min(total_steps);
    println!(
        "SFT: train={} validation={} steps={total_steps} epochs={epochs} batch={batch_size} \
         lr={lr} warmup={warmup} eval_every={eval_every} patience={patience}",
        train.len(),
        validation.len()
    );

    let cache = unsafe { Mmap::map(&fs::File::open(cache_path)?)? };
    let read_batch = |indices: &[usize]| -> anyhow::Result<Batch> {
        let mut seqs = Vec::with_capacity(indices.len());
        let mut masks = Vec::with_capacity(indices.len());
        let mut tokens = 0;
        for &i in indices {
            let (ids, mask) = read_seq_mmap(&cache, offsets[i], max_len);
            anyhow::ensure!(!ids.is_empty(), "Invalid SFT cache entry {i}");
            tokens += mask.iter().filter(|&&weight| weight >= 0.5).count();
            seqs.push(ids);
            masks.push(mask);
        }
        anyhow::ensure!(tokens > 0, "SFT batch has no unmasked targets");
        Ok(Batch {
            seqs,
            masks,
            tokens,
        })
    };

    let mut rng = StdRng::seed_from_u64(42);
    let mut step = 0usize;
    let mut best_loss = validation_loss(model, &validation, batch_size, &read_batch)?;
    println!("SFT step 0 val_loss={best_loss:.6}");
    // Keep a valid fallback even when every fine-tuning step hurts validation.
    model.save_checkpoint(checkpoint_path, tokenizer)?;
    let mut best_step = 0;
    let mut stale = 0;
    let started = Instant::now();
    let mut seen = 0usize;
    'epochs: for epoch in 1..=epochs {
        train.shuffle(&mut rng);
        for indices in train.chunks(batch_size) {
            let batch = read_batch(indices)?;
            #[cfg(feature = "train_debug")]
            model.set_batch_sources(
                indices.iter().map(|&i| sources[i].clone()).collect(),
                selected_files
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect(),
            );
            step += 1;
            let rate = step_lr(lr, step, warmup, total_steps);
            let loss = model.train_batch_masked(&batch.seqs, &batch.masks, rate);
            anyhow::ensure!(loss.is_finite(), "Non-finite SFT loss at step {step}");
            seen += indices.len();
            if step == 1 || step % 10 == 0 || step == total_steps {
                let progress = training_progress(started, step, total_steps);
                let speed = seen as f64 / started.elapsed().as_secs_f64().max(0.001);
                println!("SFT epoch {epoch}/{epochs} step {step}/{total_steps} | {progress} | loss={loss:.6} | {speed:.0} seq/s | lr={rate:.3e}");
            }
            if step % eval_every != 0 && step != total_steps {
                continue;
            }
            let val = validation_loss(model, &validation, batch_size, &read_batch)?;
            println!("SFT step {step} val_loss={val:.6}");
            if val < best_loss {
                model.save_checkpoint(checkpoint_path, tokenizer)?;
                best_loss = val;
                best_step = step;
                stale = 0;
            } else {
                stale += 1;
                if stale >= patience {
                    println!("SFT early stopping after {stale} evaluations without improvement");
                    break 'epochs;
                }
            }
        }
    }
    println!("SFT best step={best_step} val_loss={best_loss:.6} -> {checkpoint_path}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_is_deterministic_and_stratified_by_record() {
        let mut sources = Vec::new();
        for (file_id, lines) in [(0, 100), (3, 300)] {
            for line_no in 1..=lines {
                let source = SeqSourceInfo { file_id, line_no };
                sources.extend([source.clone(), source]);
            }
        }
        let (train, validation) = split_sources(&sources);
        assert_eq!(split_sources(&sources), (train.clone(), validation.clone()));
        assert_eq!(
            validation
                .iter()
                .filter(|&&i| sources[i].file_id == 0)
                .count(),
            2
        );
        assert_eq!(
            validation
                .iter()
                .filter(|&&i| sources[i].file_id == 3)
                .count(),
            6
        );
        for &i in &validation {
            assert!(validation.contains(&(i ^ 1)), "split windows of one record");
        }
        let mut all = train;
        all.extend(validation);
        all.sort_unstable();
        assert_eq!(all, (0..sources.len()).collect::<Vec<_>>());
    }

    #[test]
    fn tiny_files_keep_training_records_and_never_leak() {
        let sources = [(0, 1), (0, 1), (1, 1), (1, 9)]
            .map(|(file_id, line_no)| SeqSourceInfo { file_id, line_no });
        assert_eq!(split_sources(&sources[..2]), (vec![0, 1], vec![]));
        let (train, validation) = split_sources(&sources);
        assert_eq!(train.len(), 3);
        assert_eq!(validation.len(), 1);
        assert!(validation[0] >= 2);
        assert!(!train.contains(&validation[0]));
    }
}
