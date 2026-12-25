//! Data retention audit (REVIEW.md F-05, F-06, section 9).
//!
//! Measures, per dataset, how much of the data reaches training once the cache
//! builder truncates over-long records instead of dropping them:
//!
//!   * records total
//!   * records that fit inside the 256-token context window
//!   * records that will be TRUNCATED (length > 256) instead of discarded
//!   * records that are still discarded (length < 6)
//!   * median tokenized length
//!   * mean number of trainable tokens under the `encode_dialog` mask
//!   * final retention, to be compared against the >= 90% target of section 9
//!
//! Dialog shape counters (no role markers at all, preamble before the first
//! role) are reported as well, because they drive the F-06 fix.
//!
//! No CUDA work is required here: the tokenizer embedded in the checkpoint is
//! loaded, the model itself is dropped immediately. If no tokenizer can be
//! loaded the tool prints the reason and reports raw record counts only.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use aria::tokenizer::Tokenizer;
use aria::transformer_cuda::TransformerModel;

/// Context window of the shipped preset (REVIEW.md 3.1).
const MAX_TOKENS: usize = 256;
/// Lower bound of the cache builder; records below it are still discarded.
const MIN_TOKENS: usize = 6;

const DEFAULT_DATA_DIR: &str = "data base";
const DEFAULT_LIMIT: usize = 5000;

fn pct(part: usize, total: usize) -> f64 {
    if total == 0 { 0.0 } else { part as f64 * 100.0 / total as f64 }
}

// ─────────────────────────────────────────────────────────────
//  Tokenizer loading: plain json first, then the checkpoint copy
// ─────────────────────────────────────────────────────────────

fn checkpoint_candidates() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("ARIA_CHECKPOINT") {
        if !p.is_empty() { v.push(p); }
    }
    for p in [
        "aria json/aria_checkpoint.gguf",
        "aria json/aria_10m.gguf",
        "aria json/aria_small_900k.gguf",
    ] {
        if !v.iter().any(|x| x == p) { v.push(p.to_string()); }
    }
    v
}

fn load_tokenizer() -> Option<Tokenizer> {
    let mut json_candidates = Vec::new();
    if let Ok(p) = std::env::var("ARIA_TOKENIZER_JSON") {
        if !p.is_empty() { json_candidates.push(p); }
    }
    json_candidates.push("aria json/aria_tokenizer.json".to_string());

    for path in json_candidates {
        if !Path::new(&path).exists() { continue; }
        match Tokenizer::load(&path) {
            Ok(t) => {
                println!("tokenizer: {} (vocab_size = {})", path, t.vocab_size());
                return Some(t);
            }
            Err(e) => println!("  ! tokenizer json {} unusable: {}", path, e),
        }
    }

    for path in checkpoint_candidates() {
        if !Path::new(&path).exists() { continue; }
        println!("tokenizer: reading embedded copy from {} ...", path);
        match TransformerModel::load_checkpoint(&path) {
            Ok((_model, t)) => {
                println!("tokenizer: vocab_size = {} (merges_hash = {:016x})",
                         t.vocab_size(), t.merges_hash());
                return Some(t);
            }
            Err(e) => println!("  ! checkpoint {} unusable: {}", path, e),
        }
    }

    println!("ERROR: no tokenizer found. Set ARIA_TOKENIZER_JSON or ARIA_CHECKPOINT.");
    None
}

// ─────────────────────────────────────────────────────────────
//  Dataset discovery
// ─────────────────────────────────────────────────────────────

fn discover_datasets() -> Vec<PathBuf> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.is_empty() {
        let mut out = Vec::new();
        for a in args {
            let p = PathBuf::from(&a);
            if p.exists() { out.push(p); } else { println!("  ! not found: {}", a); }
        }
        return out;
    }

    let dir = std::env::var("ARIA_DATA_DIR").unwrap_or_else(|_| DEFAULT_DATA_DIR.to_string());
    let mut out = Vec::new();
    match fs::read_dir(&dir) {
        Ok(entries) => {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) != Some("jsonl") { continue; }
                let name = p.file_name().and_then(|x| x.to_str()).unwrap_or("");
                if name.is_empty() { continue; }
                // combined_all.jsonl repeats the other sets, counting it would double every row.
                if name.eq_ignore_ascii_case("combined_all.jsonl") { continue; }
                out.push(p);
            }
        }
        Err(e) => println!("ERROR: cannot read data directory '{}': {}", dir, e),
    }
    out.sort();
    out
}

// ─────────────────────────────────────────────────────────────
//  Per-dataset statistics
// ─────────────────────────────────────────────────────────────

#[derive(Default)]
struct DatasetStats {
    name: String,
    records: usize,
    broken: usize,
    fits: usize,        // length <= MAX_TOKENS
    truncated: usize,   // length >  MAX_TOKENS  -> truncated, not dropped
    too_short: usize,   // length <  MIN_TOKENS  -> still dropped
    retained: usize,    // kept by the fixed pipeline
    retained_old: usize,// kept by the old "drop everything over 256" rule
    lens: Vec<usize>,
    trainable_sum: usize,
    no_roles: usize,
    preamble: usize,
}

impl DatasetStats {
    fn new(name: &str) -> Self {
        Self { name: name.to_string(), ..Default::default() }
    }

    fn median(&self) -> usize {
        if self.lens.is_empty() { return 0; }
        let mut v = self.lens.clone();
        v.sort_unstable();
        v[v.len() / 2]
    }

    fn mean_trainable(&self) -> f64 {
        if self.retained == 0 { 0.0 } else { self.trainable_sum as f64 / self.retained as f64 }
    }
}

/// Structural facts read straight from the raw text, no tokenizer needed.
fn dialog_shape(text: &str) -> (bool, bool) {
    let mut has_role = false;
    let mut preamble = false;
    let mut seen_first = false;
    for part in text.split('\n') {
        let t = part.trim();
        if t.is_empty() { continue; }
        let is_user = t.starts_with("Пользователь:");
        let is_asst = t.starts_with("Ассистент:");
        if is_user || is_asst { has_role = true; }
        if !seen_first {
            seen_first = true;
            if !is_user && !is_asst { preamble = true; }
        }
    }
    (has_role, preamble)
}

fn audit_dataset(path: &Path, limit: usize, tok: &mut Option<Tokenizer>) -> Option<DatasetStats> {
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("?").to_string();
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            println!("  ! skip {}: cannot open ({})", path.display(), e);
            return None;
        }
    };

    let mut st = DatasetStats::new(&name);

    for line in BufReader::new(file).lines() {
        if st.records + st.broken >= limit { break; }
        let line = match line {
            Ok(l) => l,
            Err(_) => { st.broken += 1; continue; }
        };
        if line.trim().is_empty() { continue; }
        let value: serde_json::Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => { st.broken += 1; continue; }
        };
        let text = value.get("text").and_then(|x| x.as_str()).unwrap_or("");
        if text.is_empty() { continue; }
        st.records += 1;

        let (has_role, has_preamble) = dialog_shape(text);
        if !has_role { st.no_roles += 1; }
        if has_preamble { st.preamble += 1; }

        if let Some(t) = tok.as_mut() {
            let (ids, mask) = t.encode_dialog(text);
            let len = ids.len();
            if len > MAX_TOKENS { st.truncated += 1; } else { st.fits += 1; }
            if len < MIN_TOKENS { st.too_short += 1; }
            st.lens.push(len);

            // Targets are ids[1..]; the mask holds one entry per target token, so a
            // sequence truncated to MAX_TOKENS keeps the first MAX_TOKENS - 1 targets.
            let keep = len.min(MAX_TOKENS).saturating_sub(1);
            let trainable = mask.iter().take(keep).filter(|w| **w >= 0.5).count();

            if len >= MIN_TOKENS {
                st.retained += 1;
                st.trainable_sum += trainable;
                if len <= MAX_TOKENS { st.retained_old += 1; }
            }
        }
    }

    Some(st)
}

// ─────────────────────────────────────────────────────────────
//  Reporting
// ─────────────────────────────────────────────────────────────

fn print_header() {
    println!();
    println!("{:<26} {:>8} {:>7} {:>11} {:>9} {:>8} {:>10} {:>9}",
        "dataset", "records", "<=256", ">256 trunc", "<6 drop", "median", "trainable", "kept%");
    println!("{}", "-".repeat(97));
}

fn print_row(name: &str, records: usize, fits: usize, truncated: usize, too_short: usize,
             median: usize, trainable: f64, kept: f64) {
    println!("{:<26} {:>8} {:>7} {:>11} {:>9} {:>8} {:>10.1} {:>9.1}",
        name, records, fits, truncated, too_short, median, trainable, kept);
}

fn main() -> anyhow::Result<()> {
    let limit = std::env::var("ARIA_AUDIT_LIMIT")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_LIMIT);

    let datasets = discover_datasets();
    if datasets.is_empty() {
        println!("ERROR: no *.jsonl datasets found (set ARIA_DATA_DIR or pass paths as arguments)");
        return Ok(());
    }

    let mut tokenizer = load_tokenizer();
    let have_tokenizer = tokenizer.is_some();
    if !have_tokenizer {
        println!("Continuing with record counts only; tokenization is unavailable.\n");
    }

    println!("\n=== Data Audit (truncate at {} tokens, drop below {}) ===", MAX_TOKENS, MIN_TOKENS);
    println!("limit: {} records per dataset", limit);
    print_header();

    let mut total = DatasetStats::new("TOTAL");
    let mut pooled_lens: Vec<usize> = Vec::new();
    let mut rows = 0usize;

    for path in &datasets {
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("?").to_string();
        println!("  ... {}", name);
        let st = match audit_dataset(path, limit, &mut tokenizer) {
            Some(s) => s,
            None => continue,
        };

        print_row(&st.name, st.records, st.fits, st.truncated, st.too_short,
                  st.median(), st.mean_trainable(), pct(st.retained, st.records));

        total.records += st.records;
        total.broken += st.broken;
        total.fits += st.fits;
        total.truncated += st.truncated;
        total.too_short += st.too_short;
        total.retained += st.retained;
        total.retained_old += st.retained_old;
        total.trainable_sum += st.trainable_sum;
        total.no_roles += st.no_roles;
        total.preamble += st.preamble;
        pooled_lens.extend_from_slice(&st.lens);
        rows += 1;
    }

    if rows == 0 {
        println!("ERROR: no dataset could be read");
        return Ok(());
    }

    total.lens = pooled_lens;
    println!("{}", "-".repeat(97));
    print_row(&total.name, total.records, total.fits, total.truncated, total.too_short,
              total.median(), total.mean_trainable(), pct(total.retained, total.records));

    let kept_new = pct(total.retained, total.records);
    let kept_old = pct(total.retained_old, total.records);

    println!("\n=== Retention (F-05: truncate instead of dropping) ===");
    println!("records total               : {}", total.records);
    println!("records unreadable/broken   : {}", total.broken);
    if have_tokenizer {
        println!("fit inside {} tokens       : {} ({:.1}%)", MAX_TOKENS, total.fits, pct(total.fits, total.records));
        println!("truncated to {} tokens     : {} ({:.1}%)", MAX_TOKENS, total.truncated, pct(total.truncated, total.records));
        println!("still dropped (< {} tokens) : {} ({:.1}%)", MIN_TOKENS, total.too_short, pct(total.too_short, total.records));
        println!("median length (tokens)      : {}", total.median());
        println!("mean trainable tokens       : {:.1}", total.mean_trainable());
        println!("retention AFTER fix         : {:.1}%   target >= 90%  -> {}",
                 kept_new, if kept_new >= 90.0 { "PASS" } else { "FAIL" });
        println!("retention BEFORE fix        : {:.1}%   (drop > {} tokens, as measured in F-05)", kept_old, MAX_TOKENS);
    } else {
        println!("token-level metrics         : SKIPPED (no tokenizer loaded)");
    }

    println!("\n=== Dialog shape (F-06) ===");
    println!("records without role markers: {} ({:.2}%)   target: 0%",
             total.no_roles, pct(total.no_roles, total.records));
    println!("records with a preamble     : {} ({:.2}%)   (must be excluded from the loss)",
             total.preamble, pct(total.preamble, total.records));

    Ok(())
}
