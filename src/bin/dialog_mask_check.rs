//! F-06: compare each target position before SFT truncation, not just mask sums.

use anyhow::{ensure, Result};
use aria::tokenizer::Tokenizer;
use aria::transformer_cuda::{list_jsonl_files, TransformerModel};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

const SPACE: usize = 4;
const USER: usize = 5;
const ASSISTANT: usize = 6;

fn load_tokenizer() -> Result<Tokenizer> {
    if let Ok(path) = std::env::var("ARIA_TOKENIZER_JSON") { return Tokenizer::load(&path); }
    let path = std::env::var("ARIA_CHECKPOINT").unwrap_or_else(|_| {
        ["aria json/aria_tokenizer.json", "aria json/aria_checkpoint.gguf", "aria json/aria_10m.gguf"]
            .into_iter().find(|p| Path::new(p).is_file()).unwrap_or("aria json/aria_small_900k.gguf").to_string()
    });
    if path.ends_with(".json") { return Tokenizer::load(&path); }
    Ok(TransformerModel::load_checkpoint(&path)?.1)
}

#[derive(Default)]
struct Stats {
    records: usize,
    no_roles: usize,
    preambles: usize,
    trained: usize,
    extra: usize,
    missing: usize,
}

fn check(tok: &mut Tokenizer, text: &str, stats: &mut Stats) -> Result<()> {
    let (ids, mask) = tok.encode_dialog(text);
    ensure!(ids.len() >= 2 && mask.len() + 1 == ids.len(), "Invalid mask length");
    let lines = text.lines().map(str::trim).filter(|s| !s.is_empty());
    let roles = lines.clone().enumerate().filter_map(|(i, line)| {
        if line.starts_with("Пользователь:") { Some((i, USER)) }
        else if line.starts_with("Ассистент:") { Some((i, ASSISTANT)) }
        else { None }
    }).collect::<Vec<_>>();
    let markers = ids.iter().enumerate().filter_map(|(i, &id)| matches!(id, USER | ASSISTANT).then_some(i))
        .collect::<Vec<_>>();
    ensure!(markers.iter().map(|&i| ids[i]).eq(roles.iter().map(|&(_, id)| id)), "Role sequence changed");

    let mut expected = vec![false; mask.len()];
    if let Some(&(first, _)) = roles.first() {
        if first > 0 { stats.preambles += 1; }
        for (i, &pos) in markers.iter().enumerate() {
            ensure!(pos > 0 && ids[pos - 1] == SPACE, "Missing separator before role");
            // Exclude the SPACE before the next role. Train END only after a nonempty answer.
            if ids[pos] != ASSISTANT { continue; }
            let stop = match markers.get(i + 1) {
                Some(&next) => next - 2,
                None if pos + 2 < ids.len() => mask.len(),
                None => continue,
            };
            ensure!(stop >= pos, "Adjacent role markers without a separator");
            expected[pos..stop].fill(true);
        }
    } else {
        stats.no_roles += 1;
        let mut lines = lines;
        if let (Some(task), Some(_)) = (lines.next(), lines.next()) {
            // Count the task without END, then skip the line separator if present.
            let task_end = tok.encode_dialog(task).0.len() - 1;
            let start = task_end + usize::from(ids.get(task_end) == Some(&SPACE));
            if start < ids.len() - 1 { expected[start - 1..].fill(true); }
        }
    }
    stats.records += 1;
    for (&m, target) in mask.iter().zip(expected) {
        ensure!(m == 0.0 || m == 1.0, "Invalid mask weight: {m}");
        if m == 1.0 { stats.trained += 1; }
        if m == 1.0 && !target { stats.extra += 1; }
        if m == 0.0 && target { stats.missing += 1; }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut tok = load_tokenizer()?;
    for text in [
        "Пользователь: привет\nАссистент: привет",
        "Ты певец\nпродолжай диалог\nПользователь: спой\nАссистент: ля\nля\nПользователь: еще",
        "просто текст без ролей",
        "как дела\n\nхорошо спасибо",
    ] {
        let mut s = Stats::default();
        check(&mut tok, text, &mut s)?;
        println!("{text:?}: trained={}, extra={}, missing={}", s.trained, s.extra, s.missing);
        ensure!(s.extra + s.missing == 0, "Unexpected mask for {text:?}");
    }

    let limit = std::env::var("ARIA_AUDIT_LIMIT").ok().and_then(|s| s.parse().ok()).unwrap_or(2000);
    let mut paths: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if paths.is_empty() {
        let dir = std::env::var("ARIA_DATA_DIR").unwrap_or_else(|_| "data base".into());
        paths = list_jsonl_files(&dir)?;
        paths.retain(|p| !matches!(p.file_stem().and_then(|s| s.to_str()),
            Some("combined_all" | "wiki_cleaned" | "habr" | "yandex_q")));
    }
    let mut errors = 0;
    for path in paths {
        let mut s = Stats::default();
        for line in BufReader::new(File::open(&path)?).lines().take(limit) {
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&line?) else { continue };
            let Some(text) = value["text"].as_str().filter(|s| !s.trim().is_empty()) else { continue };
            check(&mut tok, text, &mut s)?;
        }
        println!("{}: records={}, no_roles={}, preambles={}, targets={}, extra={}, missing={}",
                 path.display(), s.records, s.no_roles, s.preambles, s.trained, s.extra, s.missing);
        errors += s.extra + s.missing;
    }
    ensure!(errors == 0, "{errors} incorrect target positions");
    Ok(())
}
