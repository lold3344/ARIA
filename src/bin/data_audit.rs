//! F-05/F-06: estimate SFT retention per dataset, before the sequence cap and split.

use anyhow::{ensure, Result};
use aria::tokenizer::Tokenizer;
use aria::transformer_cuda::{list_jsonl_files, TransformerModel, MAX_TOKENS_PER_SEQ, MIN_TOKENS_PER_SEQ};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

fn load_tokenizer() -> Result<(Tokenizer, usize)> {
    if let Ok(path) = std::env::var("ARIA_TOKENIZER_JSON") {
        return Ok((Tokenizer::load(&path)?, MAX_TOKENS_PER_SEQ));
    }
    let path = std::env::var("ARIA_CHECKPOINT").unwrap_or_else(|_| {
        ["aria json/aria_tokenizer.json", "aria json/aria_checkpoint.gguf", "aria json/aria_10m.gguf"]
            .into_iter().find(|p| Path::new(p).is_file()).unwrap_or("aria json/aria_small_900k.gguf").to_string()
    });
    if path.ends_with(".json") { return Ok((Tokenizer::load(&path)?, MAX_TOKENS_PER_SEQ)); }
    let (model, tok) = TransformerModel::load_checkpoint(&path)?;
    Ok((tok, MAX_TOKENS_PER_SEQ.min(model.max_seq_len)))
}

#[derive(Default)]
struct Stats {
    lengths: Vec<usize>,
    invalid: usize,
    short: usize,
    no_targets: usize,
    truncated: usize,
    targets: usize,
}

// mask[i] predicts ids[i + 1]. Match the cache's window ending at the last
// trained target, even when a trailing user turn extends beyond the window.
fn sft_targets(mask: &[f32], max_len: usize) -> usize {
    let Some(last) = mask.iter().rposition(|&w| w > 0.5) else { return 0 };
    let start = (last + 2).saturating_sub(max_len);
    mask[start..=last].iter().filter(|&&w| w > 0.5).count()
}

fn audit(path: &Path, tok: &mut Tokenizer, max_len: usize, limit: usize) -> Result<Stats> {
    let mut stats = Stats::default();
    for line in BufReader::new(File::open(path)?).lines().take(limit) {
        let value = serde_json::from_str::<serde_json::Value>(&line?).ok();
        let Some(text) = value.as_ref().and_then(|v| v["text"].as_str()).filter(|s| !s.trim().is_empty()) else {
            stats.invalid += 1;
            continue;
        };
        let (ids, mask) = tok.encode_dialog(text);
        ensure!(mask.len() + 1 == ids.len(), "Invalid mask in {}", path.display());
        stats.lengths.push(ids.len());
        if ids.len() < MIN_TOKENS_PER_SEQ {
            stats.short += 1;
            continue;
        }
        let targets = sft_targets(&mask, max_len);
        if targets == 0 {
            stats.no_targets += 1;
            continue;
        }
        stats.targets += targets;
        if ids.len() > max_len { stats.truncated += 1; }
    }
    Ok(stats)
}

fn main() -> Result<()> {
    let limit = std::env::var("ARIA_AUDIT_LIMIT").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let mut paths: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if paths.is_empty() {
        let dir = std::env::var("ARIA_DATA_DIR").unwrap_or_else(|_| "data base".into());
        paths = list_jsonl_files(&dir)?;
        paths.retain(|p| !matches!(p.file_stem().and_then(|s| s.to_str()),
            Some("combined_all" | "wiki_cleaned" | "habr" | "yandex_q")));
    }
    ensure!(!paths.is_empty(), "No SFT datasets found; pass JSONL paths or set ARIA_DATA_DIR");
    let (mut tok, max_len) = load_tokenizer()?;
    ensure!(max_len >= MIN_TOKENS_PER_SEQ, "Context shorter than minimum sequence length");
    println!("SFT: {limit} lines per dataset, min={MIN_TOKENS_PER_SEQ}, context={max_len}");
    println!("Retention goal: >=90% of nonempty records with valid text per dataset");
    for path in paths {
        let mut s = audit(&path, &mut tok, max_len, limit)?;
        let n = s.lengths.len();
        let kept = n - s.short - s.no_targets;
        s.lengths.sort_unstable();
        let median = s.lengths.get(n / 2).copied().unwrap_or(0);
        println!("{}: invalid/empty={}, short={}, no_targets={}, truncated={}, median_len={median}, \
                  mean_targets={:.1}, kept={kept}/{n} ({:.1}%)", path.display(), s.invalid,
                 s.short, s.no_targets, s.truncated, s.targets as f64 / kept.max(1) as f64,
                 100.0 * kept as f64 / n.max(1) as f64);
    }
    Ok(())
}

#[test]
fn sft_window_keeps_the_last_answer_not_the_last_user_turn() {
    assert_eq!(sft_targets(&[0.0; 20], 6), 0);
    assert_eq!(sft_targets(&[1.0; 20], 6), 5);
    let mut mask = [0.0; 20];
    mask[0] = 1.0;
    mask[10..12].fill(1.0);
    assert_eq!(sft_targets(&mask, 6), 2);
}
