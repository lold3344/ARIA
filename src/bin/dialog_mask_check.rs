//! Dialog mask audit (REVIEW.md F-06, section 9).
//!
//! For every inspected record the tool reports:
//!   * whether there is a preamble before the first role marker
//!   * whether that preamble is excluded from the loss (mask == 0)
//!   * how many tokens are trained
//!   * whether the record contains turns without a role marker
//!
//! Two invariants are checked independently of the implementation:
//!   * trained tokens must lie inside assistant spans only
//!     (trainable == expected, "extra" == 0)
//!   * a preamble sits between <START> and the first role token and must never
//!     receive mask == 1
//!
//! Aggregates over real datasets reproduce the F-06 figures: share of records
//! without role markers and share of records carrying a preamble.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use aria::tokenizer::Tokenizer;
use aria::transformer_cuda::TransformerModel;

/// Reserved identifiers of the tokenizer (see Tokenizer::with_vocab).
const START_ID: usize = 2;
const END_ID: usize = 3;
const USER_ID: usize = 5;
const ASSISTANT_ID: usize = 6;

const USER_PREFIX: &str = "Пользователь:";
const ASSISTANT_PREFIX: &str = "Ассистент:";

const DEFAULT_DATA_DIR: &str = "data base";
const DEFAULT_LIMIT: usize = 2000;

fn pct(part: usize, total: usize) -> f64 {
    if total == 0 { 0.0 } else { part as f64 * 100.0 / total as f64 }
}

// ─────────────────────────────────────────────────────────────
//  Tokenizer loading
// ─────────────────────────────────────────────────────────────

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

    let mut checkpoints = Vec::new();
    if let Ok(p) = std::env::var("ARIA_CHECKPOINT") {
        if !p.is_empty() { checkpoints.push(p); }
    }
    for p in [
        "aria json/aria_checkpoint.gguf",
        "aria json/aria_10m.gguf",
        "aria json/aria_small_900k.gguf",
    ] {
        if !checkpoints.iter().any(|x| x == p) { checkpoints.push(p.to_string()); }
    }
    for path in checkpoints {
        if !Path::new(&path).exists() { continue; }
        println!("tokenizer: reading embedded copy from {} ...", path);
        match TransformerModel::load_checkpoint(&path) {
            Ok((_model, t)) => {
                println!("tokenizer: vocab_size = {}", t.vocab_size());
                return Some(t);
            }
            Err(e) => println!("  ! checkpoint {} unusable: {}", path, e),
        }
    }

    println!("ERROR: no tokenizer found. Set ARIA_TOKENIZER_JSON or ARIA_CHECKPOINT.");
    None
}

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
//  Record analysis
// ─────────────────────────────────────────────────────────────

#[derive(Default)]
struct RecordReport {
    tokens: usize,
    mask_len: usize,
    trainable: usize,
    expected: usize,          // tokens inside assistant spans (+ terminating <END>)
    has_roles: bool,
    role_lines: usize,
    unmarked_lines: usize,
    has_preamble: bool,
    preamble_tokens: usize,
    preamble_trained: usize,
}

impl RecordReport {
    fn extra(&self) -> usize {
        self.trainable.saturating_sub(self.expected)
    }
}

fn is_role_line(line: &str) -> bool {
    line.starts_with(USER_PREFIX) || line.starts_with(ASSISTANT_PREFIX)
}

/// Tokens of the assistant spans, counted from the identifier stream alone.
fn assistant_span_tokens(ids: &[usize]) -> usize {
    let mut expected = 0usize;
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] != ASSISTANT_ID {
            i += 1;
            continue;
        }
        let start = i + 1;
        let mut end = ids.len();
        let mut j = start;
        while j < ids.len() {
            if ids[j] == USER_ID || ids[j] == ASSISTANT_ID {
                end = j;
                break;
            }
            j += 1;
        }
        expected += end.saturating_sub(start);
        i = if j > i { j } else { i + 1 };
    }
    expected
}

fn find_slice(hay: &[usize], needle: &[usize]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() { return None; }
    (0..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}

fn analyse(tok: &mut Tokenizer, text: &str) -> RecordReport {
    let mut rep = RecordReport::default();

    let mut first_line: Option<&str> = None;
    let mut preamble_text = "";
    for part in text.split('\n') {
        let t = part.trim();
        if t.is_empty() { continue; }
        if first_line.is_none() { first_line = Some(t); }
        if is_role_line(t) {
            rep.role_lines += 1;
        } else {
            rep.unmarked_lines += 1;
        }
    }
    rep.has_roles = rep.role_lines > 0;
    rep.has_preamble = matches!(first_line, Some(l) if !is_role_line(l));
    if rep.has_preamble {
        if let Some(l) = first_line { preamble_text = l; }
    }

    let (ids, mask) = tok.encode_dialog(text);
    rep.tokens = ids.len();
    rep.mask_len = mask.len();
    rep.trainable = mask.iter().filter(|w| **w >= 0.5).count();
    rep.expected = assistant_span_tokens(&ids);

    if rep.has_preamble && !preamble_text.is_empty() {
        let encoded = tok.encode(preamble_text);
        let needle: Vec<usize> = encoded.into_iter()
            .filter(|&id| id != START_ID && id != END_ID)
            .collect();
        rep.preamble_tokens = needle.len();
        if let Some(start) = find_slice(&ids, &needle) {
            for pos in start..start + needle.len() {
                if pos == 0 { continue; }
                if mask.get(pos - 1).is_some_and(|w| *w >= 0.5) {
                    rep.preamble_trained += 1;
                }
            }
        }
    }

    rep
}

fn print_record(index: usize, text: &str, rep: &RecordReport) {
    println!("[{}] text: {}", index, text.replace('\n', " | "));
    println!("    tokens: {}   mask entries: {}   trainable: {}   expected (assistant spans): {}   extra: {}",
             rep.tokens, rep.mask_len, rep.trainable, rep.expected, rep.extra());
    println!("    role lines: {}   unmarked lines: {}   no role markers: {}",
             rep.role_lines, rep.unmarked_lines, if rep.has_roles { "no" } else { "YES" });
    if rep.has_preamble {
        println!("    preamble: YES ({} tokens), excluded from loss (mask==0): {}",
                 rep.preamble_tokens,
                 if rep.preamble_trained == 0 { "yes" } else { "NO" });
    } else {
        println!("    preamble: no");
    }
    if rep.mask_len + 1 != rep.tokens {
        println!("    ! mask length {} does not match tokens-1 {}", rep.mask_len, rep.tokens - 1);
    }
    println!();
}

// ─────────────────────────────────────────────────────────────
//  Main
// ─────────────────────────────────────────────────────────────

fn main() -> anyhow::Result<()> {
    let limit = std::env::var("ARIA_AUDIT_LIMIT")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_LIMIT);

    let mut tokenizer = match load_tokenizer() {
        Some(t) => t,
        None => return Ok(()),
    };

    let samples = [
        "Пользователь: привет\nАссистент: привет",
        "Пользователь: как дела\nАссистент: хорошо, спасибо",
        "Пользователь: сколько будет 1 плюс 1\nАссистент: 2",
        // Preamble before the first role marker: must be excluded from the loss.
        "Ты певец, любишь музыку, продолжай диалог\nПользователь: спой\nАссистент: ля ля",
        // No role markers at all: the whole record would be trained (F-06).
        "просто текст без ролей, вопрос и ответ подряд",
        // Turn without a role marker in the middle of the record.
        "Пользователь: привет\nАссистент: привет\nпродолжение без роли",
    ];

    println!("\n=== Dialog mask check: illustrative records ===");
    println!("mask[t] == 1 means the target ids[t+1] is trained.\n");
    for (i, s) in samples.iter().enumerate() {
        let rep = analyse(&mut tokenizer, s);
        print_record(i + 1, s, &rep);
    }

    let datasets = discover_datasets();
    if datasets.is_empty() {
        println!("WARNING: no *.jsonl datasets found, per-dataset shares are skipped.");
        return Ok(());
    }

    println!("=== Dialog mask check: real datasets (up to {} records each) ===", limit);
    println!("{:<26} {:>8} {:>10} {:>11} {:>14} {:>11} {:>10}",
        "dataset", "records", "no_roles%", "preamble%", "preamble_lost%", "mean_train", "mean_extra");
    println!("{}", "-".repeat(96));

    let (mut n_all, mut n_no_roles, mut n_preamble, mut n_preamble_trained) = (0usize, 0usize, 0usize, 0usize);
    let (mut n_extra, mut trainable_sum, mut extra_sum) = (0usize, 0usize, 0usize);

    for path in &datasets {
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("?").to_string();
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) => {
                println!("  ! skip {}: cannot open ({})", path.display(), e);
                continue;
            }
        };

        let (mut records, mut no_roles, mut preamble, mut preamble_trained) = (0usize, 0usize, 0usize, 0usize);
        let (mut extra_records, mut train_sum, mut extra_local) = (0usize, 0usize, 0usize);

        for line in BufReader::new(file).lines() {
            if records >= limit { break; }
            let line = match line {
                Ok(l) => l,
                Err(_) => continue,
            };
            if line.trim().is_empty() { continue; }
            let value: serde_json::Value = match serde_json::from_str(&line) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let text = value.get("text").and_then(|x| x.as_str()).unwrap_or("");
            if text.is_empty() { continue; }

            let rep = analyse(&mut tokenizer, text);
            records += 1;
            train_sum += rep.trainable;
            extra_local += rep.extra();
            if !rep.has_roles { no_roles += 1; }
            if rep.has_preamble {
                preamble += 1;
                if rep.preamble_trained > 0 { preamble_trained += 1; }
            }
            if rep.extra() > 0 { extra_records += 1; }
        }

        println!("{:<26} {:>8} {:>10.2} {:>11.2} {:>14.2} {:>11.1} {:>10.1}",
            name, records,
            pct(no_roles, records),
            pct(preamble, records),
            pct(preamble_trained, records),
            if records == 0 { 0.0 } else { train_sum as f64 / records as f64 },
            if records == 0 { 0.0 } else { extra_local as f64 / records as f64 });

        n_all += records;
        n_no_roles += no_roles;
        n_preamble += preamble;
        n_preamble_trained += preamble_trained;
        n_extra += extra_records;
        trainable_sum += train_sum;
        extra_sum += extra_local;
    }

    println!("{}", "-".repeat(96));
    println!("\n=== F-06 summary ===");
    println!("records inspected                             : {}", n_all);
    println!("records without role markers                  : {} ({:.2}%)   target: 0%",
             n_no_roles, pct(n_no_roles, n_all));
    println!("records with a preamble                       : {} ({:.2}%)",
             n_preamble, pct(n_preamble, n_all));
    println!("  of which the preamble still reaches the loss: {} ({:.2}%)   target: 0%",
             n_preamble_trained, pct(n_preamble_trained, n_all));
    println!("records training tokens outside answers       : {} ({:.2}%)   target: 0%",
             n_extra, pct(n_extra, n_all));
    println!("mean trainable tokens per record              : {:.1}",
             if n_all == 0 { 0.0 } else { trainable_sum as f64 / n_all as f64 });
    println!("mean extra (non-answer) trained tokens        : {:.2}",
             if n_all == 0 { 0.0 } else { extra_sum as f64 / n_all as f64 });

    Ok(())
}
