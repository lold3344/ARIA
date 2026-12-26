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
    let output_path = std::env::var("ARIA_SFT_OUTPUT")
        .unwrap_or_else(|_| format!("{model_path}.sft.gguf"));
    if std::path::Path::new(&output_path).try_exists()? {
        anyhow::ensure!(
            std::fs::canonicalize(&output_path)? != std::fs::canonicalize(&model_path)?,
            "ARIA_SFT_OUTPUT must differ from ARIA_CHECKPOINT"
        );
    }
    let data_dir = "data base";
    let datasets = std::env::var("ARIA_DATASETS").unwrap_or_else(|_| DEFAULT_DATASETS.join(","));
    let available = aria::transformer_cuda::list_jsonl_files(data_dir)?;
    let mut selected: Vec<PathBuf> = Vec::new();
    for name in datasets.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let path = available.iter()
            .find(|p| p.file_name().and_then(|s| s.to_str()) == Some(name))
            .ok_or_else(|| anyhow::anyhow!("Dataset not found in {}: {}", data_dir, name))?;
        anyhow::ensure!(!selected.contains(path), "Duplicate SFT dataset: {name}");
        selected.push(path.clone());
    }
    anyhow::ensure!(!selected.is_empty(), "No SFT datasets selected");

    let (mut model, mut tokenizer) = TransformerModel::load_checkpoint_for_training(&model_path)?;
    println!("Starting SFT from {} with {} dataset(s):", model_path, selected.len());
    for path in &selected {
        println!("  - {}", path.display());
    }
    aria::transformer_cuda::finetune_from_files(
        &mut model, &mut tokenizer, data_dir, &selected, &output_path
    )?;
    drop(model);
    drop(tokenizer);

    println!("\nFine-tuning complete. Running greedy test on best checkpoint: {output_path}");
    let (mut model, tokenizer) = TransformerModel::load_checkpoint(&output_path)?;
    model.free_training_buffers();
    let prompts = [
        "привет",
        "как дела",
        "сколько будет 1 плюс 1",
        "что ты умеешь",
        "расскажи о себе",
    ];
    for prompt in &prompts {
        let mut ids = tokenizer.encode_prompt(prompt);
        let prompt_len = ids.len();
        let mut space_run = 0usize;
        for _ in 0..40.min(model.max_seq_len.saturating_sub(prompt_len)) {
            let mut logits = model.forward_gpu(&ids);
            tokenizer.mask_generation_logits(&mut logits);
            let best = model.sample_greedy(&logits);
            if best >= tokenizer.vocab_size() || tokenizer.is_stop_token(best)
                || tokenizer.is_special_token(best) { break; }

            ids.push(best);
            space_run = if tokenizer.is_space_token(best) { space_run + 1 } else { 0 };
            if space_run >= aria::tokenizer::MAX_SPACE_RUN { break; }
        }
        let out = tokenizer.decode(&ids[prompt_len..]).trim().to_string();
        println!("[{}] -> {}", prompt.replace('\n', " | "), out);
    }

    Ok(())
}
