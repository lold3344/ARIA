#![recursion_limit = "256"]

use aria::tokenizer::{self, Tokenizer};
use aria::transformer_cuda::TransformerModel;
use std::time::Instant;

const MAX_NEW_TOKENS: usize = 50;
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
    /// Number of generated tokens in total, including those outside the window.
    total: usize,
    /// Size of the measurement window, that is `min(total, STATS_WINDOW)`.
    window: usize,
    spaces: usize,
    specials: usize,
    repeats: usize,
    max_repeat_run: usize,
    /// Tokens in the whole sequence that are neither space nor special.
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

    fn print(&self, prompt: &str, stop_reason: &str) {
        println!(
            "[stats] {:?} first {} tok: space={:.1}% ({}/{}), specials={}, repeats={}, max_repeat_run={}, nonempty={}/{}, stop={}",
            prompt, self.window, self.space_share() * 100.0, self.spaces, self.window,
            self.specials, self.repeats, self.max_repeat_run, self.nonempty, self.total,
            stop_reason,
        );
        let share = self.space_share();
        if share >= SPACE_SHARE_TARGET {
            eprintln!(
                "[WARN] {:?}: space-token share {:.1}% in the first {} tokens is above the {:.0}% target (review section 9)",
                prompt, share * 100.0, self.window, SPACE_SHARE_TARGET * 100.0,
            );
        }
    }
}

fn main() -> anyhow::Result<()> {
    let model_path = std::env::var("ARIA_CHECKPOINT")
        .unwrap_or_else(|_| "aria json/aria_checkpoint.gguf".to_string());

    let (mut model, tokenizer) = TransformerModel::load_checkpoint(&model_path)?;
    model.free_training_buffers();

    let cases = [
        "привет",
        "как дела",
        "сколько будет 1 плюс 1",
        "что такое любовь",
        "расскажи о себе",
    ];

    for prompt in &cases {
        let mut ids = tokenizer.encode_prompt(prompt);
        let mut generated: Vec<usize> = Vec::new();
        let mut space_run = 0usize;
        let mut stop_reason = "max tokens";
        let t0 = Instant::now();
        for _ in 0..MAX_NEW_TOKENS {
            let mut logits = model.forward_gpu(&ids);
            tokenizer.mask_logits(&mut logits);
            let best = model.sample_greedy(&logits);

            if best >= tokenizer.vocab_size() {
                eprintln!(
                    "[WARN] sampler returned id {} outside the vocabulary ({}), generation stopped",
                    best, tokenizer.vocab_size(),
                );
                stop_reason = "out of vocabulary";
                break;
            }
            if tokenizer.is_stop_token(best) {
                stop_reason = "stop token";
                break;
            }
            if tokenizer.is_special_token(best) {
                eprintln!(
                    "[WARN] special token {:?} (id {}) sampled, generation stopped (see F-08)",
                    tokenizer.id_to_word(best), best,
                );
                stop_reason = "special token";
                break;
            }

            generated.push(best);
            ids.push(best);

            space_run = if tokenizer.is_space_token(best) { space_run + 1 } else { 0 };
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
        let out = tokenizer.decode(&generated);
        let metrics = GenMetrics::new(&tokenizer, &generated);

        if out.trim().is_empty() {
            println!(
                "[{}] -> <blank output>  ({} tok, {:.1} tok/s, stop={})",
                prompt, generated.len(), tps, stop_reason,
            );
        } else {
            println!(
                "[{}] -> {}  ({} tok, {:.1} tok/s, stop={})",
                prompt, out, generated.len(), tps, stop_reason,
            );
        }
        metrics.print(prompt, stop_reason);

        if metrics.nonempty == 0 {
            eprintln!(
                "[DIAG] {:?}: 0 non-empty tokens in {} generated (stop={}) — the model produced no text. \
                 Check the constraint mask (F-08), the space-token bias and the trunk gradient (F-01/F-02/F-03).",
                prompt, generated.len(), stop_reason,
            );
        }
    }

    Ok(())
}
