//! Tokenizer audit (REVIEW.md F-07, section 9).
//!
//! Kept from the original tool:
//!   * vocabulary stability across two independent checkpoint loads
//!   * encode -> decode roundtrips for a handful of probe strings
//!
//! Added for the profanity-filter finding F-07:
//!   * presence of a control list of ordinary Russian words in the vocabulary
//!     (the filter used to reject "себя", "состав", "небо", "сосед", ... and the
//!     words never entered the vocabulary at all)
//!   * share of words lost over real records: a word counts as dropped when the
//!     tokenizer cannot reproduce it, i.e. encode(word) -> decode != word
//!     (et: 0.74% before the fix, target ~0%)
//!   * how many of the frequent words of the corpus are absent from the
//!     vocabulary as a single token

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use aria::tokenizer::Tokenizer;
use aria::transformer_cuda::TransformerModel;

/// Ordinary Russian words that the substring filter classified as profane (F-07).
const CONTROL_WORDS: &[&str] = &[
    "себя", "тебя", "тебе", "себе",
    "состав", "составляет", "состоит", "состояние",
    "мудрость", "мудрец",
    "небо", "небе",
    "сосед", "насос", "сосна",
    "ткань", "хулиган", "ветвь",
];

const RECORDS_PER_SET: usize = 300;
const DEFAULT_DATA_DIR: &str = "data base";

fn pct(part: usize, total: usize) -> f64 {
    if total == 0 { 0.0 } else { part as f64 * 100.0 / total as f64 }
}

// ─────────────────────────────────────────────────────────────
//  Normalisation helpers — mirror the tokenizer's cleaning step
// ─────────────────────────────────────────────────────────────

fn norm(s: &str) -> String {
    s.to_lowercase().replace('ё', "е")
}

/// Alphabetic runs of a text, normalised the same way the tokenizer cleans words.
fn words_of(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for c in text.chars() {
        if c.is_alphabetic() {
            buf.push(c);
        } else if !buf.is_empty() {
            out.push(norm(&buf));
            buf.clear();
        }
    }
    if !buf.is_empty() { out.push(norm(&buf)); }
    out
}

fn vocab_token_set(tok: &Tokenizer) -> HashSet<String> {
    let mut set = HashSet::new();
    for id in 0..tok.vocab_size() {
        if let Some(t) = tok.id_to_word(id) {
            set.insert(t);
        }
    }
    set
}

/// encode(word) -> decode(word); a word survives only when this is the identity.
fn roundtrip(tok: &mut Tokenizer, word: &str) -> String {
    let ids = tok.encode(word);
    tok.decode(&ids)
}

fn word_dropped(tok: &mut Tokenizer, word: &str) -> bool {
    norm(&roundtrip(tok, word)) != *word
}

// ─────────────────────────────────────────────────────────────
//  Tokenizer loading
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

fn load_tokenizer(verbose: bool) -> Option<Tokenizer> {
    let mut json_candidates = Vec::new();
    if let Ok(p) = std::env::var("ARIA_TOKENIZER_JSON") {
        if !p.is_empty() { json_candidates.push(p); }
    }
    json_candidates.push("aria json/aria_tokenizer.json".to_string());

    for path in json_candidates {
        if !Path::new(&path).exists() { continue; }
        match Tokenizer::load(&path) {
            Ok(t) => {
                if verbose { println!("tokenizer: {} (vocab_size = {})", path, t.vocab_size()); }
                return Some(t);
            }
            Err(e) => if verbose { println!("  ! tokenizer json {} unusable: {}", path, e) },
        }
    }

    for path in checkpoint_candidates() {
        if !Path::new(&path).exists() { continue; }
        if verbose { println!("loading tokenizer from embedded checkpoint copy {} ...", path); }
        match TransformerModel::load_checkpoint(&path) {
            Ok((_model, t)) => {
                if verbose {
                    println!("tokenizer: vocab_size = {} (merges_hash = {:016x})",
                             t.vocab_size(), t.merges_hash());
                }
                return Some(t);
            }
            Err(e) => if verbose { println!("  ! checkpoint {} unusable: {}", path, e) },
        }
    }

    if verbose {
        println!("ERROR: no tokenizer found. Set ARIA_TOKENIZER_JSON or ARIA_CHECKPOINT.");
    }
    None
}

fn discover_datasets() -> Vec<PathBuf> {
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
        Err(e) => println!("  ! cannot read data directory '{}': {}", dir, e),
    }
    out.sort();
    out
}

// ─────────────────────────────────────────────────────────────
//  Main
// ─────────────────────────────────────────────────────────────

fn main() -> anyhow::Result<()> {
    let mut tokenizer = match load_tokenizer(true) {
        Some(t) => t,
        None => return Ok(()),
    };

    // ── 1. Vocabulary stability across two independent loads ──
    println!("\n=== Vocabulary stability ===");
    println!("vocab_size load1 = {}", tokenizer.vocab_size());
    match load_tokenizer(false) {
        Some(t2) => {
            println!("vocab_size load2 = {}", t2.vocab_size());
            let mut diffs = 0usize;
            let n = tokenizer.vocab_size().max(t2.vocab_size());
            for id in 0..n {
                if tokenizer.id_to_word(id) != t2.id_to_word(id) { diffs += 1; }
            }
            if diffs == 0 {
                println!("token IDs stable across loads: yes");
            } else {
                println!("token IDs stable across loads: NO ({} differing ids)", diffs);
            }
        }
        None => println!("second load failed; stability check skipped"),
    }

    // ── 2. Roundtrip probes ──
    println!("\n=== Roundtrip probes ===");
    let samples = [
        "привет",
        "как дела",
        "сколько будет 1 плюс 1",
        "Пользователь: привет\nАссистент: привет",
        "расскажи о себе. что ты умеешь?",
        "пока, до встречи!",
    ];
    for s in &samples {
        let ids = tokenizer.encode(s);
        let dec = tokenizer.decode(&ids);
        let status = if dec == *s { "OK" } else { "MISMATCH" };
        println!("in:  {}", s.replace('\n', " | "));
        println!("ids: {:?}", ids);
        println!("out: {}", dec);
        println!("rt:  {}\n", status);
    }

    // ── 3. F-07: control word list ──
    println!("=== F-07: control words (ordinary Russian vocabulary) ===");
    let vocab = vocab_token_set(&tokenizer);
    println!("{:<14} {:>10} {:>12}", "word", "in vocab", "roundtrip");
    let mut missing = 0usize;
    let mut broken = 0usize;
    for w in CONTROL_WORDS {
        let key = norm(w);
        let present = vocab.contains(&key);
        let dec = roundtrip(&mut tokenizer, &key);
        let rt_ok = norm(&dec) == key;
        if !present { missing += 1; }
        if !rt_ok { broken += 1; }
        println!("{:<14} {:>10} {:>12}", key,
                 if present { "yes" } else { "NO" },
                 if rt_ok { "ok" } else { "LOST" });
    }
    println!();
    println!("control words checked        : {}", CONTROL_WORDS.len());
    println!("missing from vocabulary      : {}   target: 0", missing);
    println!("not reproducible (roundtrip) : {}   target: 0", broken);

    // ── 4. F-07: share of dropped words over real records ──
    println!("\n=== F-07: dropped words on real records ({} per dataset) ===", RECORDS_PER_SET);
    let datasets = discover_datasets();
    if datasets.is_empty() {
        println!("WARNING: no *.jsonl datasets found, dropping-word measurement skipped.");
        return Ok(());
    }

    println!("{:<26} {:>8} {:>9} {:>9} {:>11}",
        "dataset", "records", "words", "dropped", "dropped%");
    println!("{}", "-".repeat(70));

    let (mut all_records, mut all_words, mut all_dropped) = (0usize, 0usize, 0usize);
    let mut freq: HashMap<String, usize> = HashMap::new();

    for path in &datasets {
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("?").to_string();
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) => {
                println!("  ! skip {}: cannot open ({})", path.display(), e);
                continue;
            }
        };

        let (mut records, mut words, mut dropped) = (0usize, 0usize, 0usize);
        for line in BufReader::new(file).lines() {
            if records >= RECORDS_PER_SET { break; }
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
            records += 1;

            for w in words_of(text) {
                if w.chars().count() < 2 { continue; }
                words += 1;
                *freq.entry(w.clone()).or_insert(0) += 1;
                if word_dropped(&mut tokenizer, &w) { dropped += 1; }
            }
        }

        println!("{:<26} {:>8} {:>9} {:>9} {:>10.3}%", name, records, words, dropped,
                 pct(dropped, words));
        all_records += records;
        all_words += words;
        all_dropped += dropped;
    }

    println!("{}", "-".repeat(70));
    println!("{:<26} {:>8} {:>9} {:>9} {:>10.3}%", "TOTAL", all_records, all_words, all_dropped,
             pct(all_dropped, all_words));
    println!();
    println!("dropped word share    : {:.3}%   target ~0% (et: 0.74% before the fix)",
             pct(all_dropped, all_words));
    println!("dropped word count    : {} of {}", all_dropped, all_words);

    // Frequent words that never made it into the vocabulary as a single token.
    let mut frequent: Vec<(String, usize)> = freq.into_iter().filter(|(_, c)| *c >= 5).collect();
    frequent.sort_by_key(|b| std::cmp::Reverse(b.1));
    let frequent_total = frequent.len();
    let mut absent: Vec<(String, usize)> = frequent.into_iter()
        .filter(|(w, _)| !vocab.contains(w))
        .collect();
    absent.sort_by_key(|b| std::cmp::Reverse(b.1));
    println!("\nfrequent words in the sample (count >= 5): {}", frequent_total);
    println!("of which absent from the vocabulary     : {}   target: 0-ish (only rare inflections)",
             absent.len());
    if !absent.is_empty() {
        println!("most frequent absent words:");
        for (w, c) in absent.iter().take(10) {
            println!("  {:<16} x{}", w, c);
        }
    }

    Ok(())
}
