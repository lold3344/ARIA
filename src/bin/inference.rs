// Shared by the inference CLI and its greedy, sampling and logit diagnostics.
use aria::tokenizer::{self, Tokenizer};
use aria::transformer_cuda::TransformerModel;
use std::env;
use std::path::Path;
use std::time::Instant;

pub const TEST_PROMPTS: &[&str] = &[
    "привет",
    "как дела",
    "сколько будет 1 плюс 1",
    "что такое любовь",
    "расскажи о себе",
];

const STATS_WINDOW: usize = 40;
const SPACE_SHARE_TARGET: f32 = 0.30;

pub fn arguments() -> anyhow::Result<(String, String)> {
    // Tauri passes [checkpoint.gguf, prompt]; the CLI also accepts just a prompt.
    let mut args = env::args().skip(1).peekable();
    let checkpoint = args.next_if(|arg| arg.to_ascii_lowercase().ends_with(".gguf"))
        .or_else(|| env::var("ARIA_CHECKPOINT").ok().filter(|s| !s.is_empty()))
        .or_else(|| [
            "aria json/aria_checkpoint.gguf",
            "aria json/aria_10m.gguf",
            "aria json/aria_small_900k.gguf",
        ].into_iter().find(|path| Path::new(path).is_file()).map(String::from))
        .ok_or_else(|| anyhow::anyhow!("No checkpoint found; pass a .gguf path or set ARIA_CHECKPOINT"))?;
    let prompt = args.collect::<Vec<_>>().join(" ");
    Ok((checkpoint, if prompt.trim().is_empty() { "привет".to_string() } else { prompt }))
}

pub fn prompt_ids(tokenizer: &mut Tokenizer, prompt: &str) -> Vec<usize> {
    let last_role = prompt.lines().map(str::trim).rev().find(|line| {
        line.starts_with("Пользователь:") || line.starts_with("Ассистент:")
    });
    let Some(role) = last_role else {
        return tokenizer.encode_prompt(&prompt.split_whitespace().collect::<Vec<_>>().join(" "));
    };

    // Preserve the training prefix for a transcript, without wrapping it in a second USER turn.
    let mut dialog = prompt.to_string();
    if role.starts_with("Пользователь:") {
        dialog.push_str("\nАссистент:");
    }
    let (mut ids, _) = tokenizer.encode_dialog(&dialog);
    if ids.last().is_some_and(|&id| tokenizer.is_stop_token(id)) {
        ids.pop();
    }
    ids
}

#[derive(Default)]
struct GenMetrics {
    total: usize,
    window: usize,
    spaces: usize,
    specials: usize,
    repeats: usize,
    repeated_pairs: usize,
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
        let mut run = 0;
        let mut prev = None;
        for &id in &generated[..window] {
            if tokenizer.is_space_token(id) { m.spaces += 1; }
            if tokenizer.is_special_token(id) || tokenizer.is_stop_token(id) { m.specials += 1; }
            if prev == Some(id) {
                run += 1;
                m.repeats += 1;
            } else {
                run = 1;
            }
            m.max_repeat_run = m.max_repeat_run.max(run);
            prev = Some(id);
        }
        // A cycle such as SPACE, и, SPACE, и has no adjacent repetitions.
        m.repeated_pairs = generated[..window].windows(4).filter(|w| w[..2] == w[2..]).count();
        m.nonempty = generated.iter()
            .filter(|&&id| !tokenizer.is_space_token(id)
                && !tokenizer.is_special_token(id)
                && !tokenizer.is_stop_token(id))
            .count();
        m
    }

    fn space_share(&self) -> Option<f32> {
        (self.window != 0).then(|| self.spaces as f32 / self.window as f32)
    }

    fn print(&self, prompt: &str, stop_reason: &str) {
        let share = self.space_share();
        let space = match share {
            Some(value) => format!("{:.1}% ({}/{})", value * 100.0, self.spaces, self.window),
            None => "n/a".to_string(),
        };
        println!(
            "[stats] {:?} first {} tok: space={}, specials={}, repeats={}, repeated_pairs={}, max_repeat_run={}, nonempty={}/{}, stop={}",
            prompt, self.window, space, self.specials, self.repeats, self.repeated_pairs, self.max_repeat_run,
            self.nonempty, self.total, stop_reason,
        );
        if share.is_some_and(|value| value >= SPACE_SHARE_TARGET) {
            eprintln!(
                "[WARN] {:?}: space-token share {} must be below {:.0}% (review section 9)",
                prompt, space, SPACE_SHARE_TARGET * 100.0,
            );
        }
        if self.nonempty == 0 {
            eprintln!("[DIAG] {:?}: no text generated (stop={})", prompt, stop_reason);
        }
    }
}

pub fn generate(
    model: &mut TransformerModel,
    tokenizer: &mut Tokenizer,
    prompt: &str,
    max_tokens: usize,
    sample: impl Fn(&TransformerModel, &mut [f32], &[usize]) -> usize,
) {
    let mut ids = prompt_ids(tokenizer, prompt);
    let prompt_len = ids.len();
    let mut space_run = 0usize;
    let mut stop_reason = "max tokens";
    let t0 = Instant::now();
    for _ in 0..max_tokens {
        if ids.len() >= model.max_seq_len {
            stop_reason = "context limit";
            break;
        }
        let mut logits = model.forward_gpu(&ids);
        tokenizer.mask_generation_logits(&mut logits);
        if !logits.iter().any(|v| v.is_finite()) {
            stop_reason = "no finite logits";
            eprintln!("[WARN] {:?}: no finite logit left after masking", prompt);
            break;
        }
        let token = sample(model, &mut logits, &ids[prompt_len..]);
        if token >= tokenizer.vocab_size() || token >= logits.len() {
            eprintln!("[WARN] sampler returned out-of-vocabulary id {}", token);
            stop_reason = "out of vocabulary";
            break;
        }
        if !logits[token].is_finite() {
            eprintln!("[WARN] sampler returned masked or non-finite id {}", token);
            stop_reason = "invalid logit";
            break;
        }
        if tokenizer.is_stop_token(token) {
            stop_reason = "stop token";
            break;
        }
        if tokenizer.is_special_token(token) {
            eprintln!("[WARN] sampled special token {:?} (id {}, F-08)", tokenizer.id_to_word(token), token);
            stop_reason = "special token";
            break;
        }
        ids.push(token);
        space_run = if tokenizer.is_space_token(token) { space_run + 1 } else { 0 };
        if space_run >= tokenizer::MAX_SPACE_RUN {
            eprintln!("[WARN] generation stopped: {} consecutive space tokens", space_run);
            stop_reason = "space run";
            break;
        }
    }
    let elapsed = t0.elapsed().as_secs_f32();
    let generated = &ids[prompt_len..];
    let tps = generated.len() as f32 / elapsed.max(0.001);
    let decoded = tokenizer.decode(generated);
    let out = if decoded.trim().is_empty() { "<blank output>" } else { decoded.trim() };
    println!("[{}] -> {}  ({} tok in {:.2}s, {:.1} tok/s, stop={})",
        prompt, out, generated.len(), elapsed, tps, stop_reason);
    GenMetrics::new(tokenizer, generated).print(prompt, stop_reason);
}

pub fn main() -> anyhow::Result<()> {
    let (model_path, prompt) = arguments()?;
    let (mut model, mut tokenizer) = TransformerModel::load_checkpoint(&model_path)?;
    model.free_training_buffers();
    generate(&mut model, &mut tokenizer, &prompt, 50, |model, logits, generated| {
        let repeat_penalty = 1.3f32;
        for &prev in generated {
            if logits[prev] > 0.0 { logits[prev] /= repeat_penalty; }
            else { logits[prev] *= repeat_penalty; }
        }
        model.sample_top_k(logits, 0.7, 20)
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> Tokenizer {
        let mut tokenizer = Tokenizer::with_vocab(512);
        tokenizer.feed_batch(&vec!["привет пока".to_string(); 5]);
        tokenizer.freeze();
        tokenizer
    }

    #[test]
    fn prompt_matches_training_prefix_without_end_or_duplicate_roles() {
        let mut tokenizer = tokenizer();
        let plain = tokenizer.encode_prompt("привет");
        assert_eq!(prompt_ids(&mut tokenizer, "Пользователь: привет"), plain);
        let history = "Пользователь: привет\nАссистент: привет\nПользователь: пока";
        let prefix = format!("{history}\nАссистент:");
        let (mut expected, _) = tokenizer.encode_dialog(&prefix);
        assert!(tokenizer.is_stop_token(expected.pop().unwrap()));
        assert_eq!(prompt_ids(&mut tokenizer, history), expected);
        assert_eq!(prompt_ids(&mut tokenizer, &prefix), expected);
        assert!(expected.len() > plain.len());
    }

    #[test]
    fn space_metric_uses_only_the_first_40_output_ids() {
        let tokenizer = tokenizer();
        let ids = tokenizer.encode_prompt("привет");
        let space = ids.iter().copied().find(|&id| tokenizer.is_space_token(id)).unwrap();
        let text = ids.iter().copied().find(|&id| !tokenizer.is_special_token(id) && !tokenizer.is_space_token(id)).unwrap();
        assert_eq!(GenMetrics::new(&tokenizer, &[]).space_share(), None);
        assert_eq!(GenMetrics::new(&tokenizer, &[space; 4]).space_share(), Some(1.0));
        let cycle = GenMetrics::new(&tokenizer, &[space, text, space, text, space]);
        assert_eq!((cycle.repeats, cycle.repeated_pairs), (0, 2));
        let mut tokens = [text; 50];
        tokens[..12].fill(space);
        tokens[40..].fill(space);
        let metrics = GenMetrics::new(&tokenizer, &tokens);
        assert_eq!(metrics.window, 40);
        assert_eq!(metrics.space_share(), Some(SPACE_SHARE_TARGET));
    }
}
