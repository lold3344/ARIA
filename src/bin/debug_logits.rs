#![recursion_limit = "256"]

pub mod inference;
use aria::tokenizer;
use aria::transformer_cuda::TransformerModel;

const TRACE_STEPS: usize = 5;

fn main() -> anyhow::Result<()> {
    let (model_path, prompt) = inference::arguments()?;
    let (mut model, mut tokenizer) = TransformerModel::load_checkpoint(&model_path)?;
    model.free_training_buffers();
    let mut ids = inference::prompt_ids(&mut tokenizer, &prompt);
    let space_id = (0..tokenizer.vocab_size()).find(|&id| tokenizer.is_space_token(id)).unwrap();
    println!("Prompt tokens: {:?}", ids);
    let steps = TRACE_STEPS.min(model.max_seq_len.saturating_sub(ids.len()));
    anyhow::ensure!(steps > 0, "Prompt fills the context ({} tokens)", model.max_seq_len);

    let (mut logits, mut state) = model.forward_seq(&ids);
    let mut space_run = 0usize;
    for step in 0..steps {
        let raw = (step == 0).then(|| logits.clone());
        tokenizer.mask_generation_logits(&mut logits);
        if let Some(raw) = raw {
            println!("\n--- Special and space token logits after prompt ---");
            for (id, &value) in raw.iter().enumerate() {
                if tokenizer.is_special_token(id) || tokenizer.is_space_token(id) || tokenizer.is_stop_token(id) {
                    println!("  id={} ({:?})  raw={:.4}  masked={:.4}",
                        id, tokenizer.id_to_word(id), value, logits[id]);
                }
            }
            println!("\n--- Generation trace ({} steps) ---", steps);
        }
        if !logits.iter().any(|v| v.is_finite()) {
            eprintln!("[WARN] step {}: no finite logit left after masking — trace stopped", step);
            break;
        }
        let best = model.sample_greedy(&logits);
        if best >= tokenizer.vocab_size() || best >= logits.len() {
            eprintln!("[WARN] step {}: out-of-vocabulary id {}", step, best);
            break;
        }
        let mut gpu = model.forward_gpu(&ids);
        tokenizer.mask_generation_logits(&mut gpu);
        let gpu_best = model.sample_greedy(&gpu);
        let mass: f32 = logits.iter().filter(|x| x.is_finite()).map(|x| (x - logits[best]).exp()).sum();
        let space_prob = (logits[space_id] - logits[best]).exp() / mass;
        println!("  prev={:?} P(SPACE)={space_prob:.4} CPU={best} GPU={gpu_best}",
                 ids.last().and_then(|&id| tokenizer.id_to_word(id)));
        ids.push(best);
        let space = tokenizer.is_space_token(best);
        space_run = if space { space_run + 1 } else { 0 };
        let stop = if tokenizer.is_stop_token(best) {
            Some("stop token")
        } else if tokenizer.is_special_token(best) {
            Some("special token, F-08")
        } else if space_run >= tokenizer::MAX_SPACE_RUN {
            Some("space run")
        } else {
            None
        };
        let action = match stop {
            Some(reason) => format!("BREAK ({})", reason),
            None if space => "push (SPACE)".to_string(),
            None => "push".to_string(),
        };
        println!("  step {}: best_id={} logit={:.4} token={:?}  → {}",
            step, best, logits[best], tokenizer.id_to_word(best), action);
        if stop.is_some() || step + 1 == steps { break; }
        (logits, state) = model.step(best, &state);
    }
    Ok(())
}
