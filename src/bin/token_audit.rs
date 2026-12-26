//! F-07: distinguish missing characters from generation restrictions on BPE pieces.

use anyhow::{ensure, Result};
use aria::tokenizer::Tokenizer;
use aria::transformer_cuda::{list_jsonl_files, TransformerModel};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

fn load_tokenizer() -> Result<Tokenizer> {
    if let Ok(path) = std::env::var("ARIA_TOKENIZER_JSON") { return Tokenizer::load(&path); }
    let path = std::env::var("ARIA_CHECKPOINT").unwrap_or_else(|_| {
        ["aria json/aria_tokenizer.json", "aria json/aria_checkpoint.gguf", "aria json/aria_10m.gguf"]
            .into_iter().find(|p| Path::new(p).is_file()).unwrap_or("aria json/aria_small_900k.gguf").to_string()
    });
    if path.ends_with(".json") { return Tokenizer::load(&path); }
    Ok(TransformerModel::load_checkpoint(&path)?.1)
}

fn probe(tok: &mut Tokenizer, logits: &[f32], word: &str) -> (bool, bool) {
    let ids = tok.encode(word);
    let roundtrip = tok.decode(&ids) == word;
    let blocked = ids[1..ids.len() - 1].iter().any(|&id| !logits[id].is_finite());
    (roundtrip, blocked)
}

fn main() -> Result<()> {
    let mut tok = load_tokenizer()?;
    let other = load_tokenizer()?;
    ensure!(tok.vocab_size() == other.vocab_size() && tok.merges_hash() == other.merges_hash(),
            "Vocabulary or BPE merges changed between loads");
    for id in 0..tok.vocab_size() {
        ensure!(tok.id_to_word(id) == other.id_to_word(id), "Token {id} changed between loads");
    }
    println!("Stable token IDs across loads: {}", tok.vocab_size());
    for text in ["привет", "как дела", "сколько будет 1 плюс 1", "расскажи о себе. что ты умеешь?", "пока, до встречи!"] {
        let ids = tok.encode(text);
        println!("{text:?} -> {ids:?} -> {:?}", tok.decode(&ids));
    }

    let mut logits = vec![0.0; tok.vocab_size()];
    tok.mask_generation_logits(&mut logits);
    for word in ["себя", "тебя", "тебе", "себе", "состав", "составляет", "состоит", "состояние",
                 "мудрость", "мудрец", "мудрый", "небо", "небе", "сосед", "насос", "сосна",
                 "ткань", "хулиган", "ветвь", "сукно", "сук"] {
        let (roundtrip, blocked) = probe(&mut tok, &logits, word);
        println!("{word}: roundtrip={roundtrip}, blocked_piece={blocked}");
    }

    let dir = std::env::var("ARIA_DATA_DIR").unwrap_or_else(|_| "data base".into());
    let mut freq = HashMap::<String, usize>::new();
    for path in list_jsonl_files(&dir)? {
        if path.ends_with("combined_all.jsonl") { continue; }
        let mut sample = HashMap::<String, usize>::new();
        for line in BufReader::new(File::open(&path)?).lines().take(300) {
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&line?) else { continue };
            let Some(text) = value["text"].as_str() else { continue };
            let normalized = text.to_lowercase().replace('ё', "е");
            for word in normalized.split(|c: char| !('а'..='я').contains(&c)).filter(|w| !w.is_empty()) {
                *sample.entry(word.to_owned()).or_default() += 1;
            }
        }
        let mut lost = 0;
        let mut masked = 0;
        let total: usize = sample.values().sum();
        for (word, count) in sample {
            let (roundtrip, blocked) = probe(&mut tok, &logits, &word);
            if !roundtrip { lost += count; }
            if blocked { masked += count; }
            *freq.entry(word).or_default() += count;
        }
        println!("{}: words={total}, failed_roundtrip={lost}, blocked_piece={masked}", path.display());
    }

    let mut ranked: Vec<_> = freq.into_iter().collect();
    ensure!(!ranked.is_empty(), "No Russian words found in {dir}");
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(500);
    let mut masked = 0;
    for (word, count) in &ranked {
        let (roundtrip, blocked) = probe(&mut tok, &logits, word);
        if blocked { masked += 1; }
        if blocked || !roundtrip {
            println!("{word} x{count}: roundtrip={roundtrip}, blocked_piece={blocked}");
        }
    }
    println!("Top {} sampled words with a blocked BPE piece: {masked}", ranked.len());
    Ok(())
}
