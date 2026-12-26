#![recursion_limit = "256"]

use aria::transformer_cuda::TransformerModel;
use aria::tokenizer::Tokenizer;
use std::fs;
use std::time::Instant;

fn run_case(model: &TransformerModel, tokenizer: &mut Tokenizer, name: &str, prompt: &str) -> String {
    let start = Instant::now();
    let ids = tokenizer.encode_prompt(prompt);
    let (mut logits, mut kv) = model.forward_seq(&ids);
    let mut generated = vec![];
    let mut space_run = 0usize;
    for _ in 0..50 {
        tokenizer.mask_generation_logits(&mut logits);
        let token = model.sample_top_k(&logits, 0.7, 20);
        if token >= tokenizer.vocab_size() || tokenizer.is_stop_token(token) || tokenizer.is_special_token(token) {
            break;
        }
        generated.push(token);
        space_run = if tokenizer.is_space_token(token) { space_run + 1 } else { 0 };
        if space_run >= Tokenizer::MAX_SPACE_RUN { break; }
        let (nl, nkv) = model.step(token, &kv);
        kv = nkv;
        logits = nl;
    }
    let elapsed = start.elapsed().as_secs_f32();
    let response = tokenizer.decode(&generated);
    println!("[{}] {:.2}s prompt: {}\n  -> {}\n", name, elapsed, prompt, response);
    response
}

fn main() -> anyhow::Result<()> {
    let model_path = "aria json/aria_checkpoint.gguf";

    println!("Loading checkpoint...");
    let (model, mut tokenizer) = TransformerModel::load_checkpoint(model_path)?;
    println!("Ready. vocab={}\n", tokenizer.vocab_size());

    fs::create_dir_all("logs")?;

    let mut log = String::new();
    log.push_str(&format!("ARIA validation snapshot\nmodel: {}\nvocab: {}\n\n",
        model_path, tokenizer.vocab_size()));

    let cases = vec![
        ("math_1", "сколько будет 1 плюс 1"),
        ("math_2", "сколько будет 2 плюс 2"),
        ("math_3", "сколько будет 10 минус 3"),
        ("greeting", "как дела"),
        ("what_is_x", "что такое любовь"),
        ("dialog_1", "привет"),
        ("dialog_2", "как тебя зовут"),
        ("dialog_3", "что ты умеешь"),
        ("dialog_4", "расскажи о себе"),
        ("dialog_5", "пока"),
        ("consciousness_1", "ты боишься смерти?"),
        ("consciousness_2", "что ты испытываешь?"),
        ("consciousness_3", "что ты испытываешь к своему создателю?"),
    ];

    for (name, prompt) in cases {
        let response = run_case(&model, &mut tokenizer, name, prompt);
        log.push_str(&format!("[{}] {}\n  -> {}\n\n", name, prompt, response));
    }

    fs::write("logs/validation_log.txt", log)?;
    println!("Results saved to logs/validation_log.txt");
    Ok(())
}
