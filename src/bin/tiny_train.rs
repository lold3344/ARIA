#![recursion_limit = "256"]

use aria::transformer_cuda::{TransformerModel, MAX_TOKENS_PER_SEQ, MIN_TOKENS_PER_SEQ};
use aria::tokenizer::Tokenizer;
use std::fs::File;
use std::io::{BufRead, BufReader};
use rand::seq::SliceRandom;

#[derive(serde::Deserialize)]
struct DialogRecord { text: String }

type Sample = (Vec<usize>, Vec<f32>);

fn dialog_windows(ids: &[usize], mask: &[f32], max_len: usize) -> Vec<Sample> {
    debug_assert_eq!(ids.len(), mask.len() + 1);
    let mut windows = Vec::new();
    let mut cursor = 0;
    while let Some(offset) = mask[cursor..].iter().position(|&weight| weight >= 0.5) {
        // Keep context before the next answer, even after a very long user turn.
        let first = cursor + offset;
        let start = first.saturating_sub(max_len / 2).min(ids.len().saturating_sub(max_len));
        let end = (start + max_len).min(ids.len());
        let mut weights = mask[start..end - 1].to_vec();
        // Overlap supplies context only: each target contributes exactly once.
        weights[..cursor.saturating_sub(start)].fill(0.0);
        windows.push((ids[start..end].to_vec(), weights));
        cursor = end - 1;
    }
    windows
}

fn load_tiny_subset(path: &str, max_records: usize, tokenizer: &mut Tokenizer, max_len: usize) -> anyhow::Result<Vec<Vec<Sample>>> {
    anyhow::ensure!(max_len >= MIN_TOKENS_PER_SEQ, "Context too short for dialog training");
    let f = File::open(path)?;
    let r = BufReader::new(f);
    let mut records = vec![];
    for line in r.lines() {
        let line = line?;
        if line.trim().is_empty() { continue; }
        let rec: DialogRecord = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let (s, m) = tokenizer.encode_dialog(&rec.text);
        if s.len() < MIN_TOKENS_PER_SEQ { continue; }
        let windows = dialog_windows(&s, &m, max_len);
        if windows.is_empty() { continue; }
        records.push(windows);
        if records.len() >= max_records { break; }
        if records.len().is_multiple_of(10_000) {
            println!("  loaded {} records", records.len());
        }
    }
    Ok(records)
}

fn greedy_generate(model: &TransformerModel, tokenizer: &mut Tokenizer, prompt: &str, max_tokens: usize) -> String {
    let ids = tokenizer.encode_prompt(prompt);
    let (mut logits, mut kv) = model.forward_seq(&ids);
    let mut generated = vec![];
    let mut space_run = 0usize;
    for _ in 0..max_tokens {
        tokenizer.mask_generation_logits(&mut logits);
        let best = model.sample_greedy(&logits);
        if best >= tokenizer.vocab_size() || tokenizer.is_stop_token(best) || tokenizer.is_special_token(best) {
            break;
        }
        generated.push(best);
        space_run = if tokenizer.is_space_token(best) { space_run + 1 } else { 0 };
        if space_run >= Tokenizer::MAX_SPACE_RUN { break; }
        let (nl, nkv) = model.step(best, &kv);
        kv = nkv;
        logits = nl;
    }
    tokenizer.decode(&generated).trim().to_string()
}

fn main() -> anyhow::Result<()> {
    let model_path = "aria json/aria_checkpoint.gguf";
    let data_path = "data base/DataBase_roles.jsonl";

    let (mut model, mut tokenizer) = TransformerModel::load_checkpoint_for_training(model_path)?;

    println!("Loading tiny subset from {data_path}...");
    let max_len = model.max_seq_len.min(MAX_TOKENS_PER_SEQ);
    let mut records = load_tiny_subset(data_path, 50_000, &mut tokenizer, max_len)?;
    anyhow::ensure!(records.len() >= 2, "Need at least two dialogs with training targets");

    // Split whole dialogs so overlapping windows cannot leak into validation.
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    records.shuffle(&mut rng);
    let val_count = (records.len() / 100).max(1);
    let mut train: Vec<Sample> = records.split_off(val_count).into_iter().flatten().collect();
    let (val_seqs, val_masks): (Vec<_>, Vec<_>) = records.into_iter().flatten().unzip();

    let prompts = [
        "привет",
        "как дела",
        "сколько будет 1 плюс 1",
        "что ты умеешь",
        "расскажи о себе",
    ];

    let batch_size = 64usize;
    let total_steps = (2 * train.len().div_ceil(batch_size)).min(1000);
    let warmup = 50.min(total_steps);
    let mut step = 0usize;
    let mut best_loss = f64::INFINITY;
    let mut stale = 0;
    println!("\nStarting tiny fine-tuning: {} train / {} val / {} steps",
        train.len(), val_seqs.len(), total_steps);
    'epochs: for _ in 0..2 {
        train.shuffle(&mut rng);
        for batch in train.chunks(batch_size) {
            step += 1;
            let lr = 5e-5f32 * step.min(warmup) as f32 / warmup as f32;
            let (seqs, masks): (Vec<_>, Vec<_>) = batch.iter().cloned().unzip();
            let loss = model.train_batch_masked(&seqs, &masks, lr);
            anyhow::ensure!(loss.is_finite(), "Non-finite training loss at step {step}");
            if step != 1 && !step.is_multiple_of(100) && step != total_steps { continue; }

            let mut val_loss = 0.0f64;
            let mut val_tokens = 0usize;
            for (seqs, masks) in val_seqs.chunks(batch_size).zip(val_masks.chunks(batch_size)) {
                let batch_loss = model.eval_batch_masked(seqs, masks);
                anyhow::ensure!(batch_loss.is_finite(), "Non-finite validation loss at step {step}");
                let tokens = masks.iter().flatten().filter(|&&weight| weight >= 0.5).count();
                val_loss += f64::from(batch_loss) * tokens as f64;
                val_tokens += tokens;
            }
            let val_avg = val_loss / val_tokens as f64;
            println!("\n[step {}] train_loss={:.4}  val_loss={:.4}", step, loss, val_avg);
            if val_avg < best_loss {
                model.save_checkpoint("aria json/aria_checkpoint_tiny.gguf", &tokenizer)?;
                best_loss = val_avg;
                stale = 0;
            } else {
                stale += 1;
            }
            for prompt in &prompts {
                let out = greedy_generate(&model, &mut tokenizer, prompt, 30);
                println!("  [{}] -> {}", prompt, out);
            }
            if step == total_steps || stale >= 3 { break 'epochs; }
        }
    }
    println!("Best validation loss: {best_loss:.4} (aria json/aria_checkpoint_tiny.gguf)");
    Ok(())
}

#[test]
fn windows_cover_each_answer_target_once() {
    let ids: Vec<usize> = (0..60).collect();
    let mut mask = vec![0.0; ids.len() - 1];
    assert!(dialog_windows(&ids, &mask, 8).is_empty());
    mask[18..42].fill(1.0);
    mask[53..55].fill(1.0);
    let mut targets = Vec::new();
    for (seq, weights) in dialog_windows(&ids, &mask, 8) {
        assert_eq!(seq.len(), 8);
        assert_eq!(weights.len(), seq.len() - 1);
        assert!(weights.contains(&1.0));
        for (&target, weight) in seq[1..].iter().zip(weights) {
            if weight >= 0.5 { targets.push(target); }
        }
    }
    assert_eq!(targets, (19..43).chain(54..56).collect::<Vec<_>>());
}
