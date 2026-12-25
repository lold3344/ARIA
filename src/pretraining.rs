use std::fs;
use std::path::Path;
use std::time::Instant;
use crate::model_cuda::LSTMModelCuda;
use crate::tokenizer::Tokenizer;
use rayon::prelude::*;
use rand::seq::SliceRandom;

const LEARNING_RATE: f64 = 0.0003;
const MAX_TOKENS_PER_SEQ: usize = 80;
const MIN_TOKENS_PER_SEQ: usize = 4;
const EPOCHS: usize = 3;
const BATCH_SIZE: usize = 1024;
// Cap sequences per epoch to keep runtime bounded
const MAX_SEQS_PER_EPOCH: usize = 2_000_000;
// Over-long records are cut into overlapping windows of MAX_TOKENS_PER_SEQ tokens:
// the window slides by half its length, so neighbouring windows share 50% of their
// tokens (context at full extent is exercised more than once).
const WINDOW_STRIDE: usize = MAX_TOKENS_PER_SEQ / 2;

// Required by the windowing below: a full window is never shorter than the minimum
// accepted sequence, and the window length is never zero.
const _: () = assert!(MIN_TOKENS_PER_SEQ <= MAX_TOKENS_PER_SEQ);
const _: () = assert!(MAX_TOKENS_PER_SEQ > 0);

pub fn pretrain_from_files(
    model: &mut LSTMModelCuda,
    tokenizer: &mut Tokenizer,
    data_dir: &str,
) -> anyhow::Result<()> {
    let path = Path::new(data_dir);
    if !path.exists() {
        println!("Data directory not found: {}", data_dir);
        return Ok(());
    }

    let start_time = Instant::now();

    println!("\nARIA - Batch Training");
    println!("===============================================");
    println!("Learning rate:   {}", LEARNING_RATE);
    println!("Epochs:          {}", EPOCHS);
    println!("Batch size:      {}", BATCH_SIZE);
    println!("Max seq length:  {}", MAX_TOKENS_PER_SEQ);
    println!("Window stride:   {} (overlap {})", WINDOW_STRIDE, MAX_TOKENS_PER_SEQ - WINDOW_STRIDE);
    println!("Optimizer:       Adam");
    println!("===============================================\n");

    println!("Stage 1: Loading text files...");
    let read_start = Instant::now();

    let file_contents: Vec<(String, String)> = fs::read_dir(path)?
        .par_bridge()
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let file_path = entry.path();
            if file_path.extension().map_or(false, |ext| ext == "txt") {
                if let Ok(content) = fs::read_to_string(&file_path) {
                    if !content.trim().is_empty() {
                        let filename = file_path.file_name()?.to_string_lossy().to_string();
                        return Some((filename, content));
                    }
                }
            }
            None
        })
        .collect();

    let read_time = read_start.elapsed();

    if file_contents.is_empty() {
        println!("No text files found.");
        return Ok(());
    }

    println!("Loaded {} files in {:.3}s", file_contents.len(), read_time.as_secs_f32());
    println!(
        "Total: {:.2} MB\n",
        file_contents.iter().map(|(_, c)| c.len()).sum::<usize>() as f32 / 1_000_000.0
    );

    println!("Stage 2: Tokenizing...");
    let process_start = Instant::now();

    let all_sentences: Vec<(String, Vec<String>)> = file_contents
        .par_iter()
        .map(|(filename, content)| {
            let sentences: Vec<String> = content
                .split(|c| c == '.' || c == '\n' || c == '!' || c == '?')
                .map(|s| s.trim().to_string())
                .filter(|s| s.len() > 5)
                .collect();
            (filename.clone(), sentences)
        })
        .collect();

    let mut all_sequences: Vec<Vec<usize>> = Vec::new();
    let mut length_stats = LengthStats::default();

    for (filename, sentences) in all_sentences {
        let seqs_before = all_sequences.len();
        let mut file_stats = LengthStats::default();
        for sentence in sentences {
            collect_record(
                tokenizer.encode(&sentence),
                &mut file_stats,
                &mut all_sequences,
            );
        }
        println!(
            "  {} ({} seqs, {} records windowed, {} dropped short, {:.1}% records kept)",
            filename,
            all_sequences.len() - seqs_before,
            file_stats.windowed,
            file_stats.dropped_short,
            file_stats.retention_percent()
        );
        length_stats.merge(&file_stats);
    }

    let process_time = process_start.elapsed();
    let total_tokens: usize = all_sequences.iter().map(|s| s.len()).sum();

    // Length accounting: how much of the input actually reached the trainer.
    // A record is "kept" if it produced at least one training sequence, so
    // windowed records count as kept rather than lost.
    println!("\nLength accounting:");
    println!("  sentences offered:      {}", length_stats.sentences);
    println!("  kept as is:             {}", length_stats.kept_as_is);
    println!(
        "  windowed (> {} tokens): {} records -> {} sequences",
        MAX_TOKENS_PER_SEQ, length_stats.windowed, length_stats.windows
    );
    println!(
        "  dropped (< {} tokens):  {}",
        MIN_TOKENS_PER_SEQ, length_stats.dropped_short
    );
    println!(
        "  records retained:       {:.2}% (target 90%+)",
        length_stats.retention_percent()
    );
    println!(
        "  source tokens retained: {:.2}%",
        length_stats.token_retention_percent()
    );

    println!(
        "\n{} sequences, {} tokens in {:.3}s",
        all_sequences.len(), total_tokens, process_time.as_secs_f32()
    );
    println!("Vocabulary: {}\n", tokenizer.vocab_size());

    if all_sequences.is_empty() {
        println!("No usable sequences.");
        return Ok(());
    }

    println!("Stage 3: Training...");
    let num_batches = (all_sequences.len() + BATCH_SIZE - 1) / BATCH_SIZE;
    println!("{} batches per epoch\n", num_batches);

    let training_start = Instant::now();

    for epoch in 0..EPOCHS {
        let epoch_start = Instant::now();
        let mut shuffled = all_sequences.clone();
        shuffled.shuffle(&mut rand::thread_rng());

        let mut epoch_loss = 0.0f32;
        let mut batch_count = 0usize;
        let report_every = (num_batches / 5).max(1);

        for chunk in shuffled.chunks(BATCH_SIZE) {
            let batch: Vec<Vec<usize>> = chunk.to_vec();
            let loss = model.train_batch(&batch, LEARNING_RATE);
            if loss.is_finite() { epoch_loss += loss; batch_count += 1; }

            if batch_count > 0 && batch_count % report_every == 0 {
                let avg = epoch_loss / batch_count as f32;
                let elapsed = epoch_start.elapsed().as_secs_f32();
                let speed = (batch_count * BATCH_SIZE) as f32 / elapsed;
                println!(
                    "  epoch {}/{}  batch {}/{}  loss={:.4}  {:.0} seq/s",
                    epoch + 1, EPOCHS, batch_count, num_batches, avg, speed
                );
            }
        }

        let et = epoch_start.elapsed();
        if batch_count > 0 {
            let avg = epoch_loss / batch_count as f32;
            let speed = all_sequences.len() as f32 / et.as_secs_f32();
            println!("Epoch {}/{}: loss={:.6}  {:.1}s  {:.0} seq/s\n", epoch + 1, EPOCHS, avg, et.as_secs_f32(), speed);
        }
    }

    let training_time = training_start.elapsed();
    let total_time = start_time.elapsed();

    println!("===============================================");
    println!("TRAINING COMPLETE");
    println!("  I/O:       {:.3}s", read_time.as_secs_f32());
    println!("  Process:   {:.3}s", process_time.as_secs_f32());
    println!("  Training:  {:.3}s", training_time.as_secs_f32());
    println!("  Total:     {:.3}s", total_time.as_secs_f32());
    println!("  Sequences: {}", all_sequences.len());
    println!("  Tokens:    {} (window overlap counted)", total_tokens);
    println!("  Records:   {:.2}% of sentences retained", length_stats.retention_percent());
    println!("===============================================\n");

    Ok(())
}

/// Turns one tokenized record into training sequences and accounts for what
/// happened to it, so that data loss is visible in the log (review F-05).
///
/// * shorter than MIN_TOKENS_PER_SEQ - dropped, as before;
/// * not longer than MAX_TOKENS_PER_SEQ - taken as a single sequence, unchanged;
/// * longer than MAX_TOKENS_PER_SEQ - cut into overlapping windows instead of
///   being thrown away, one training sequence per window.
fn collect_record(tokens: Vec<usize>, stats: &mut LengthStats, out: &mut Vec<Vec<usize>>) {
    stats.sentences += 1;
    stats.offered_tokens += tokens.len();

    if tokens.len() < MIN_TOKENS_PER_SEQ {
        stats.dropped_short += 1;
        return;
    }

    if tokens.len() <= MAX_TOKENS_PER_SEQ {
        stats.kept_as_is += 1;
        stats.covered_tokens += tokens.len();
        out.push(tokens);
        return;
    }

    let starts = window_starts(tokens.len());
    stats.windowed += 1;
    stats.windows += starts.len();
    // Every token of the record appears in at least one window; overlaps are not
    // counted twice, so this stays a truthful coverage figure.
    stats.covered_tokens += tokens.len();
    for start in starts {
        out.push(tokens[start..start + MAX_TOKENS_PER_SEQ].to_vec());
    }
}

/// Start offsets of the overlapping windows covering a record of `len` tokens.
///
/// Windows advance by WINDOW_STRIDE, so neighbours share half of their tokens.
/// The final window is right-anchored, ending exactly at the last token: it then
/// always has the full MAX_TOKENS_PER_SEQ length, so it can never fall below
/// MIN_TOKENS_PER_SEQ and no tail token is lost.
///
/// The anchored window normally replaces the last aligned one instead of being
/// appended, which is the "merge with the previous window" case of the review
/// recommendation - but only when appending would produce a near-duplicate, that
/// is when the anchored start advances by less than half a stride. Merging then
/// leaves no uncovered token, because the window before the dropped one still
/// overlaps the shifted start (`stride + advance <= MAX_TOKENS_PER_SEQ`, which the
/// explicit check below verifies rather than assumes). When the anchored start
/// lands a normal stride further on, it is simply appended and the regular 50%
/// overlap is kept. A record barely longer than one window (`len - MAX < stride`)
/// always gets that second window; there the two overlap almost completely, and
/// keeping one partly redundant sequence is preferable to dropping the head or
/// the tail.
///
/// Termination: the rollout loop only pushes starts below `len - MAX_TOKENS_PER_SEQ`
/// and advances by at least 1 each step, and at most one start is appended
/// afterwards, so the number of windows is bounded by `len / stride + 1` even for
/// degenerate values of the window constants.
fn window_starts(len: usize) -> Vec<usize> {
    debug_assert!(len > MAX_TOKENS_PER_SEQ, "window_starts is only for over-long records");

    let stride = WINDOW_STRIDE.max(1);
    let mut starts: Vec<usize> = Vec::with_capacity((len - MAX_TOKENS_PER_SEQ) / stride + 2);

    let mut start = 0;
    while start + MAX_TOKENS_PER_SEQ < len {
        starts.push(start);
        start += stride;
    }

    // `len > MAX_TOKENS_PER_SEQ`, so the loop above pushed at least one start.
    let last_start = len - MAX_TOKENS_PER_SEQ;
    if starts.len() >= 2 {
        let advance = last_start - starts[starts.len() - 1];
        let nearly_duplicate = advance < (stride / 2).max(1);
        // The window before the last one must reach `last_start` once the last one
        // is dropped, otherwise a merge would leave a hole.
        let merge_leaves_no_gap = stride + advance <= MAX_TOKENS_PER_SEQ;
        if nearly_duplicate && merge_leaves_no_gap {
            starts.pop();
        }
    }
    starts.push(last_start);
    starts
}

/// Book-keeping for the length filter, aggregated over all files.
#[derive(Clone, Copy, Default)]
struct LengthStats {
    /// Records offered by the tokenizer.
    sentences: usize,
    /// Records that already fit one window and were taken unchanged.
    kept_as_is: usize,
    /// Records longer than MAX_TOKENS_PER_SEQ, cut into windows.
    windowed: usize,
    /// Training sequences produced by those records.
    windows: usize,
    /// Records shorter than MIN_TOKENS_PER_SEQ, discarded.
    dropped_short: usize,
    /// Tokens of all offered records.
    offered_tokens: usize,
    /// Tokens of offered records that reached at least one training sequence.
    covered_tokens: usize,
}

impl LengthStats {
    /// Records that produced at least one training sequence.
    fn kept_records(&self) -> usize {
        self.kept_as_is + self.windowed
    }

    /// Share of records retained, in percent.
    fn retention_percent(&self) -> f32 {
        if self.sentences == 0 {
            100.0
        } else {
            100.0 * self.kept_records() as f32 / self.sentences as f32
        }
    }

    /// Share of source tokens retained, in percent.
    fn token_retention_percent(&self) -> f32 {
        if self.offered_tokens == 0 {
            100.0
        } else {
            100.0 * self.covered_tokens as f32 / self.offered_tokens as f32
        }
    }

    fn merge(&mut self, other: &LengthStats) {
        self.sentences += other.sentences;
        self.kept_as_is += other.kept_as_is;
        self.windowed += other.windowed;
        self.windows += other.windows;
        self.dropped_short += other.dropped_short;
        self.offered_tokens += other.offered_tokens;
        self.covered_tokens += other.covered_tokens;
    }
}
