#![recursion_limit = "256"]

use aria::tokenizer;
use aria::transformer_cuda::TransformerModel;
use std::cmp::Ordering;

const TRACE_STEPS: usize = 5;

/// Argmax over the finite logits only. Ties resolve to the smallest id and a
/// NaN never wins (review F-13).
fn argmax_finite(logits: &[f32]) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for (id, &v) in logits.iter().enumerate() {
        if !v.is_finite() { continue; }
        match best {
            Some((_, bv)) if v.total_cmp(&bv) == Ordering::Greater => best = Some((id, v)),
            Some(_) => {}
            None => best = Some((id, v)),
        }
    }
    best
}

fn main() -> anyhow::Result<()> {
    let model_path = "aria json/aria_checkpoint.gguf";

    let (model, tokenizer) = TransformerModel::load_checkpoint(model_path)?;

    let prompt = "привет";
    let ids = tokenizer.encode_prompt(prompt);
    println!("Prompt tokens: {:?}", ids);

    let (logits0, state0) = model.forward_seq(&ids);

    let mut logits0m = logits0.clone();
    tokenizer.mask_logits(&mut logits0m);
    println!("\n--- Logits for special token ids 0..=6 after ASSISTANT ---");
    for id in 0..=6 {
        println!("  id={} ({:?})  raw={:.4}  masked={}",
            id, tokenizer.id_to_word(id),
            logits0[id],
            if logits0m[id].is_finite() { format!("{:.4}", logits0m[id]) } else { "-inf".to_string() });
    }

    println!("\n--- Generation trace ({} steps) ---", TRACE_STEPS);
    let mut logits = logits0;
    let mut state = state0;
    let mut space_run = 0usize;
    for step in 0..TRACE_STEPS {
        let mut masked = logits.clone();
        tokenizer.mask_logits(&mut masked);

        let (best, best_val) = match argmax_finite(&masked) {
            Some(found) => found,
            None => {
                eprintln!("[WARN] step {}: no finite logit left after masking — trace stopped", step);
                break;
            }
        };

        let action = if best >= tokenizer.vocab_size() {
            "→ BREAK (out of vocabulary)"
        } else if tokenizer.is_stop_token(best) {
            "→ BREAK (stop token)"
        } else if tokenizer.is_special_token(best) {
            "→ BREAK (special token, F-08)"
        } else if tokenizer.is_space_token(best) {
            "→ push (SPACE)"
        } else {
            "→ push"
        };

        println!("  step {}: best_id={} logit={:.4} token={:?}  {}",
            step, best, best_val, tokenizer.id_to_word(best), action);

        if best >= tokenizer.vocab_size() || tokenizer.is_stop_token(best) {
            break;
        }
        if tokenizer.is_special_token(best) {
            eprintln!(
                "[WARN] special token {:?} (id {}) sampled at step {}, trace stopped (see F-08)",
                tokenizer.id_to_word(best), best, step,
            );
            break;
        }

        space_run = if tokenizer.is_space_token(best) { space_run + 1 } else { 0 };
        if space_run >= tokenizer::MAX_SPACE_RUN {
            eprintln!(
                "[WARN] generation stopped: {} consecutive space tokens — model is degenerate",
                space_run,
            );
            break;
        }

        let (nl, ns) = model.step(best, &state);
        state = ns;
        logits = nl;
    }

    Ok(())
}
