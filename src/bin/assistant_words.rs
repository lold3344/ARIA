//! Raw Russian word frequencies in assistant answers, before vocabulary filtering.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

#[derive(serde::Deserialize)]
struct DialogRecord { text: String }

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1)
        .or_else(|| std::env::var("ARIA_DIALOG_PATH").ok())
        .unwrap_or_else(|| "data base/roleplay.jsonl".to_string());
    let mut words = HashMap::<String, usize>::new();
    let mut total = 0usize;
    for line in BufReader::new(File::open(&path)?).lines().take(1_000_000) {
        let Ok(rec) = serde_json::from_str::<DialogRecord>(&line?) else { continue };
        let lines = rec.text.lines().map(str::trim).filter(|s| !s.is_empty());
        let has_roles = lines.clone().any(|s| s.starts_with("Пользователь:") || s.starts_with("Ассистент:"));
        let mut assistant = false;
        for (i, line) in lines.enumerate() {
            let reply = if let Some(rest) = line.strip_prefix("Ассистент:") {
                assistant = true;
                rest
            } else if line.starts_with("Пользователь:") {
                assistant = false;
                continue;
            } else if assistant || (!has_roles && i > 0) {
                line
            } else {
                continue;
            };
            let normalized = reply.to_lowercase().replace('ё', "е");
            for word in normalized.split(|c: char| !('а'..='я').contains(&c)).filter(|w| !w.is_empty()) {
                *words.entry(word.to_owned()).or_default() += 1;
                total += 1;
            }
        }
    }

    let mut ranked: Vec<_> = words.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    println!("Assistant answers in {path}: {total} words, {} distinct", ranked.len());
    for (i, (word, count)) in ranked.iter().take(20).enumerate() {
        println!("{:2}. {word:<18} {count:>8} {:>7.3}%", i + 1, *count as f64 * 100.0 / total as f64);
    }
    Ok(())
}
