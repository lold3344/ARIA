//! Distribution of words in the assistant turns of the dialog corpus.
//!
//! Prints the most frequent words with their share of all assistant words.
//! Used as a qualitative cross-check of the vocabulary: an ordinary word that
//! the profanity filter used to reject (F-07) simply never appears here.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

const DEFAULT_PATH: &str = "data base/DataBase_roles.jsonl";
const TOP_N: usize = 20;
const MAX_RECORDS: usize = 1_000_000;

#[derive(serde::Deserialize)]
struct DialogRecord {
    text: String,
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1)
        .or_else(|| std::env::var("ARIA_DIALOG_PATH").ok())
        .unwrap_or_else(|| DEFAULT_PATH.to_string());

    let file = match File::open(&path) {
        Ok(f) => f,
        Err(e) => {
            println!("ERROR: cannot open '{}': {}", path, e);
            println!("Pass a path as the first argument or set ARIA_DIALOG_PATH.");
            return Ok(());
        }
    };

    let mut words: HashMap<String, usize> = HashMap::new();
    let mut total_words = 0usize;
    let mut records = 0usize;
    let mut broken = 0usize;
    let mut turns = 0usize;

    for line in BufReader::new(file).lines().take(MAX_RECORDS) {
        let line = match line {
            Ok(l) => l,
            Err(_) => { broken += 1; continue; }
        };
        if line.trim().is_empty() { continue; }
        let rec: DialogRecord = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(_) => { broken += 1; continue; }
        };
        records += 1;

        for part in rec.text.split('\n') {
            let trimmed = part.trim();
            if !trimmed.starts_with("Ассистент:") { continue; }
            turns += 1;
            let reply = trimmed.strip_prefix("Ассистент:").unwrap_or(trimmed);
            for word in reply.split_whitespace() {
                let w: String = word.to_lowercase()
                    .chars()
                    .filter(|c| c.is_alphabetic())
                    .collect();
                if w.chars().count() >= 3 {
                    *words.entry(w).or_insert(0) += 1;
                    total_words += 1;
                }
            }
        }
    }

    if total_words == 0 {
        println!("No assistant words found in '{}' ({} records read).", path, records);
        return Ok(());
    }

    let mut v: Vec<(String, usize)> = words.into_iter().collect();
    // Sort by frequency (the key), most frequent first; ties broken alphabetically.
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let distinct = v.len();

    println!("Assistant word distribution, {}", path);
    println!("records: {}   assistant turns: {}   broken lines: {}", records, turns, broken);
    println!("words: {}   distinct: {}\n", total_words, distinct);
    println!("{:>3}. {:<18} {:>8} {:>8}", "n", "word", "count", "share");
    for (i, (w, c)) in v.iter().take(TOP_N).enumerate() {
        println!("{:>3}. {:<18} {:>8} {:>7.3}%", i + 1, w, c,
                 *c as f64 * 100.0 / total_words as f64);
    }

    let top_sum: usize = v.iter().take(TOP_N).map(|(_, c)| *c).sum();
    println!("\ntop-{} covers {:.2}% of all assistant words",
             TOP_N, top_sum as f64 * 100.0 / total_words as f64);

    Ok(())
}
