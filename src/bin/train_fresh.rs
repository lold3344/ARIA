#![recursion_limit = "256"]

use aria::transformer_cuda::TransformerModel;
use aria::tokenizer::Tokenizer;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

#[derive(serde::Deserialize)]
struct DialogRecord { text: String }

fn list_jsonl_files(dir: &str) -> anyhow::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

fn feed_tokenizer(data_dir: &str, files: &[PathBuf], tokenizer: &mut Tokenizer, max_lines: usize) -> anyhow::Result<()> {
    if files.is_empty() {
        anyhow::bail!("No .jsonl files selected from {}", data_dir);
    }
    println!("Found {} .jsonl file(s) for vocab:", files.len());
    for p in files { println!("  - {}", p.display()); }

    const CHUNK: usize = 50_000;
    let mut batch: Vec<String> = Vec::with_capacity(CHUNK);
    let mut count = 0usize;

    'outer: for path in files {
        let f = File::open(path)?;
        let r = BufReader::new(f);
        for line in r.lines() {
            if count >= max_lines { break 'outer; }
            let line = line?;
            if line.trim().is_empty() { continue; }
            let rec: DialogRecord = match serde_json::from_str(&line) {
                Ok(r) => r,
                Err(_) => continue,
            };
            batch.push(rec.text);
            count += 1;

            if batch.len() >= CHUNK {
                tokenizer.feed_batch(&batch);
                batch.clear();
                if count.is_multiple_of(200_000) {
                    println!("  vocab: processed {} records", count);
                }
            }
        }
    }
    if !batch.is_empty() {
        tokenizer.feed_batch(&batch);
    }
    println!("  vocab: total records processed: {}", count);
    Ok(())
}

fn prompt_dataset_selection(files: &[std::path::PathBuf]) -> anyhow::Result<Vec<std::path::PathBuf>> {
    use std::io::{self, Write};

    if files.is_empty() {
        anyhow::bail!("No .jsonl files found");
    }

    println!("Found {} .jsonl file(s):", files.len());
    for (i, p) in files.iter().enumerate() {
        println!("  {:2} - {}", i + 1, p.display());
    }
    println!("\nChoose datasets to use:");
    println!("  - enter numbers separated by spaces (e.g. \"1 3 7\")");
    println!("  - or type \"all\" to use every file");
    print!("> ");
    io::stdout().flush()?;

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let input = input.trim();

    if input.eq_ignore_ascii_case("all") || input.is_empty() {
        return Ok(files.to_vec());
    }

    let mut selected = Vec::new();
    for token in input.split_whitespace() {
        let idx: usize = token.parse()
            .map_err(|_| anyhow::anyhow!("'{}' is not a valid number", token))?;
        if idx == 0 || idx > files.len() {
            anyhow::bail!("number {} out of range (1..{})", idx, files.len());
        }
        selected.push(files[idx - 1].clone());
    }

    if selected.is_empty() {
        anyhow::bail!("No datasets selected");
    }

    Ok(selected)
}

fn main() -> anyhow::Result<()> {
    let data_dir = "data base";
    let checkpoint_path = std::env::var("ARIA_CHECKPOINT")
        .unwrap_or_else(|_| "aria json/aria_checkpoint.gguf".to_string());
    // Tokenizer is embedded in the GGUF checkpoint.

    let preset = std::env::var("ARIA_MODEL_PRESET").unwrap_or_else(|_| "large".to_string());
    let small_model = preset == "small-900k";
    let ten_m_model = preset == "10m";
    let (d_model, num_heads, num_layers, ffn_dim) = match preset.as_str() {
        "small-900k" => (128, 4, 3, 512),
        // 2048 vocab: approximately 9.6M parameters, with 6 transformer blocks.
        "10m" => (352, 8, 6, 1408),
        _ => (896, 14, 20, 3584),
    };
    if (small_model || ten_m_model) && !std::path::Path::new(&checkpoint_path).exists() {
        std::fs::create_dir_all(std::path::Path::new(&checkpoint_path).parent().unwrap_or(std::path::Path::new(".")))?;
    }
    let max_seq = aria::transformer_cuda::MAX_TOKENS_PER_SEQ;

    let all_files = list_jsonl_files(data_dir)?;
    let selected_files = if let Ok(names) = std::env::var("ARIA_DATASETS") {
        let mut selected = Vec::new();
        for name in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let path = all_files.iter().find(|p| p.file_name().and_then(|s| s.to_str()) == Some(name))
                .ok_or_else(|| anyhow::anyhow!("Dataset not found in {}: {}", data_dir, name))?;
            selected.push(path.clone());
        }
        anyhow::ensure!(!selected.is_empty(), "ARIA_DATASETS did not select any datasets");
        selected
    } else {
        prompt_dataset_selection(&all_files)?
    };

    let vocab_lines: usize = std::env::var("ARIA_VOCAB_LINES")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(2_000_000);

    println!("Building vocabulary from selected datasets (max {} records)...", vocab_lines);
    let mut tokenizer = if small_model || ten_m_model {
        Tokenizer::with_vocab(2_048)
    } else {
        Tokenizer::new()
    };
    feed_tokenizer(data_dir, &selected_files, &mut tokenizer, vocab_lines)?;
    tokenizer.freeze();
    let vocab_size = tokenizer.vocab_size();
    println!("Vocab size: {}\n", vocab_size);
    println!("Selected {} dataset(s):", selected_files.len());
    for p in &selected_files { println!("  - {}", p.display()); }
    println!();

    // Build cache while GPU memory is still free.
    let max_seqs: Option<usize> = std::env::var("ARIA_MAX_SEQS")
        .ok().and_then(|s| s.parse().ok());
    let (_, _, n) = aria::transformer_cuda::prepare_seq_cache(
        &mut tokenizer, data_dir, &selected_files, max_seq, aria::transformer_cuda::MIN_TOKENS_PER_SEQ, max_seqs
    )?;
    println!("Cache ready: {} sequences\n", n);

    println!("Initializing fresh Transformer model...");
    let mut model = TransformerModel::new(vocab_size, d_model, num_heads, num_layers, ffn_dim, max_seq);

    println!("Starting supervised dialog training...");
    aria::transformer_cuda::pretrain_from_files(
        &mut model, &mut tokenizer, data_dir, &selected_files, &checkpoint_path
    )?;

    println!("\nSaving final checkpoint...");
    model.save_checkpoint(&checkpoint_path, &tokenizer)?;

    println!("Done.");
    Ok(())
}
