#![recursion_limit = "256"]

use aria::transformer_cuda::TransformerModel;
use std::path::PathBuf;

const DEFAULT_DATASETS: &[&str] = &[
    "instruct_ru.jsonl",
    "sberquad.jsonl",
    "dataset_rus_converted.jsonl",
    "russian_facts_qa.jsonl",
    "turbo_alpaca.jsonl",
    "arithmetic.jsonl",
    "instruct_gpt4.jsonl",
    "roleplay.jsonl",
    "roleplay2.jsonl",
];

fn main() -> anyhow::Result<()> {
    let model_path = std::env::var("ARIA_CHECKPOINT")
        .unwrap_or_else(|_| "aria json/aria_small_900k.gguf".to_string());
    let data_dir = "data base";
    let datasets = std::env::var("ARIA_DATASETS").unwrap_or_else(|_| DEFAULT_DATASETS.join(","));
    let available = aria::transformer_cuda::list_jsonl_files(data_dir)?;
    let mut selected: Vec<PathBuf> = Vec::new();
    for name in datasets.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let path = available.iter()
            .find(|p| p.file_name().and_then(|s| s.to_str()) == Some(name))
            .ok_or_else(|| anyhow::anyhow!("Dataset not found in {}: {}", data_dir, name))?;
        selected.push(path.clone());
    }
    anyhow::ensure!(!selected.is_empty(), "No SFT datasets selected");

    let (mut model, mut tokenizer) = TransformerModel::load_checkpoint_for_training(&model_path)?;
    println!("Starting SFT from {} with {} dataset(s):", model_path, selected.len());
    for path in &selected {
        println!("  - {}", path.display());
    }
    aria::transformer_cuda::pretrain_from_files(
        &mut model, &mut tokenizer, data_dir, &selected, &model_path
    )?;

    println!("\nFine-tuning complete. Running greedy test...");
    let prompts = [
        "привет",
        "как дела",
        "сколько будет 1 плюс 1",
        "что ты умеешь",
        "расскажи о себе",
    ];
    for prompt in &prompts {
        let ids = tokenizer.encode_prompt(prompt);
        let (mut logits, mut kv) = model.forward_seq(&ids);
        let mut generated = vec![];
        for _ in 0..40 {
            tokenizer.mask_logits(&mut logits);
            let best = model.sample_greedy(&logits);
            if best == 0 || best == 3 || best >= tokenizer.vocab_size() { break; }
            generated.push(best);
            let (nl, nkv) = model.step(best, &kv);
            kv = nkv;
            logits = nl;
        }
        let out = tokenizer.decode(&generated).trim().to_string();
        println!("[{}] -> {}", prompt.replace('\n', " | "), out);
    }

    Ok(())
}
