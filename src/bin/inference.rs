#![recursion_limit = "256"]

use aria::tokenizer::{self, Tokenizer};
use aria::transformer_cuda::TransformerModel;
use std::env;
use std::time::Instant;

const MAX_CTX: usize = 256;
/// Window for the review section 9 metric: share of the space token in the
/// first generated tokens.
const STATS_WINDOW: usize = 40;
/// Target from review section 9: the space share in the first tokens must stay
/// below this value.
const SPACE_SHARE_TARGET: f32 = 0.30;

/// Statistics over the first `STATS_WINDOW` generated tokens (review section 9).
#[derive(Default)]
struct GenMetrics {
    total: usize,
    window: usize,
    spaces: usize,
    specials: usize,
    repeats: usize,
    max_repeat_run: usize,
    nonempty: usize,
}

impl GenMetrics {
    fn new(tokenizer: &Tokenizer, generated: &[usize]) -> Self {
        let window = generated.len().min(STATS_WINDOW);
        let mut m = GenMetrics {
            total: generated.len(),
            window,
            ..Default::default()
        };

        for &id in &generated[..window] {
            if tokenizer.is_space_token(id) { m.spaces += 1; }
            if tokenizer.is_special_token(id) || tokenizer.is_stop_token(id) { m.specials += 1; }
        }

        let mut run = 0usize;
        let mut prev: Option<usize> = None;
        for &id in &generated[..window] {
            if prev == Some(id) {
                run += 1;
                m.repeats += 1;
                m.max_repeat_run = m.max_repeat_run.max(run + 1);
            } else {
                run = 0;
            }
            prev = Some(id);
        }

        m.nonempty = generated.iter()
            .filter(|&&id| !tokenizer.is_space_token(id)
                && !tokenizer.is_special_token(id)
                && !tokenizer.is_stop_token(id))
            .count();

        m
    }

    fn space_share(&self) -> f32 {
        if self.window == 0 { 0.0 } else { self.spaces as f32 / self.window as f32 }
    }

    fn print(&self, stop_reason: &str) {
        println!(
            "[stats] first {} tok: space={:.1}% ({}/{}), specials={}, repeats={}, max_repeat_run={}, nonempty={}/{}, stop={}",
            self.window, self.space_share() * 100.0, self.spaces, self.window,
            self.specials, self.repeats, self.max_repeat_run, self.nonempty, self.total,
            stop_reason,
        );
        let share = self.space_share();
        if share >= SPACE_SHARE_TARGET {
            eprintln!(
                "[WARN] space-token share {:.1}% in the first {} tokens is above the {:.0}% target (review section 9)",
                share * 100.0, self.window, SPACE_SHARE_TARGET * 100.0,
            );
        }
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = env::args().collect();
    let prompt = args.get(1).cloned().unwrap_or_else(|| "привет".to_string());

    let model_path = "aria json/aria_checkpoint.gguf";

    println!("Loading checkpoint from {}...", model_path);
    let (mut model, tokenizer) = TransformerModel::load_checkpoint(model_path)?;
    let vocab = tokenizer.vocab_size();
    model.free_training_buffers();
    println!("Model ready (inference mode). vocab={}", vocab);

    let max_tokens = 50usize;
    let k = 20usize;
    let temperature = 0.7f32;
    let repeat_penalty = 1.3f32;

    println!("Prompt: {}", prompt);
    let mut ids = tokenizer.encode_prompt(&prompt);
    let mut generated: Vec<usize> = Vec::new();
    let mut space_run = 0usize;
    let mut stop_reason = "max tokens";

    let t0 = Instant::now();
    for _ in 0..max_tokens {
        let mut logits = model.forward_gpu(&ids);
        tokenizer.mask_logits(&mut logits);

        for &prev in &generated {
            if prev < logits.len() {
                if logits[prev] > 0.0 { logits[prev] /= repeat_penalty; }
                else { logits[prev] *= repeat_penalty; }
            }
        }

        let token = model.sample_top_k(&logits, temperature, k);

        if token >= vocab {
            eprintln!("[WARN] sampler returned id {} outside the vocabulary ({}), generation stopped", token, vocab);
            stop_reason = "out of vocabulary";
            break;
        }
        if tokenizer.is_stop_token(token) {
            stop_reason = "stop token";
            break;
        }
        if tokenizer.is_special_token(token) {
            eprintln!(
                "[WARN] special token {:?} (id {}) sampled, generation stopped (see F-08)",
                tokenizer.id_to_word(token), token,
            );
            stop_reason = "special token";
            break;
        }

        generated.push(token);
        ids.push(token);

        space_run = if tokenizer.is_space_token(token) { space_run + 1 } else { 0 };
        if space_run >= tokenizer::MAX_SPACE_RUN {
            eprintln!(
                "[WARN] generation stopped: {} consecutive space tokens — model is degenerate",
                space_run,
            );
            stop_reason = "space run";
            break;
        }
        if ids.len() >= MAX_CTX {
            stop_reason = "context limit";
            break;
        }
    }
    let elapsed = t0.elapsed().as_secs_f32();
    let tps = generated.len() as f32 / elapsed.max(0.001);
    let metrics = GenMetrics::new(&tokenizer, &generated);
    let decoded = tokenizer.decode(&generated);

    if decoded.trim().is_empty() {
        println!("Response: <blank output>");
    } else {
        println!("Response: {}", decoded);
    }
    println!("[{} tokens in {:.2}s = {:.1} tok/s, stop={}]", generated.len(), elapsed, tps, stop_reason);
    metrics.print(stop_reason);

    if metrics.nonempty == 0 {
        eprintln!(
            "[DIAG] 0 non-empty tokens in {} generated (stop={}) — the model produced no text. \
             Check the constraint mask (F-08), the space-token bias and the trunk gradient (F-01/F-02/F-03).",
            generated.len(), stop_reason,
        );
    }

    Ok(())
}
