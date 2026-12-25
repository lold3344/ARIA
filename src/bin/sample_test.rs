#![recursion_limit = "256"]

use aria::tokenizer::{self, Tokenizer};
use aria::transformer_cuda::TransformerModel;

const MAX_NEW_TOKENS: usize = 40;
const MAX_CTX: usize = 256;
/// Window for the review section 9 metric: share of the space token in the
/// first generated tokens.
const STATS_WINDOW: usize = 40;
/// Target from review section 9: the space share in the first tokens must stay
/// below this value.
const SPACE_SHARE_TARGET: f32 = 0.30;

#[derive(Clone, Copy)]
enum Mode {
    TopK { temp: f32, k: usize },
    TopP { temp: f32, p: f32 },
}

impl Mode {
    fn label(&self) -> String {
        match *self {
            Mode::TopK { temp, k } => format!("top-k={} temp={:.1}", k, temp),
            Mode::TopP { temp, p } => format!("top-p={:.2} temp={:.1}", p, temp),
        }
    }
}

fn is_text(tokenizer: &Tokenizer, id: usize) -> bool {
    !tokenizer.is_space_token(id)
        && !tokenizer.is_special_token(id)
        && !tokenizer.is_stop_token(id)
}

/// Space-token share and empty-output diagnostics for one prompt (review section 9).
fn report(tokenizer: &Tokenizer, label: &str, stop_reason: &str, generated: &[usize]) {
    let window = generated.len().min(STATS_WINDOW);
    let spaces = generated[..window].iter().filter(|&&id| tokenizer.is_space_token(id)).count();
    let specials = generated[..window]
        .iter()
        .filter(|&&id| tokenizer.is_special_token(id) || tokenizer.is_stop_token(id))
        .count();
    let nonempty = generated.iter().filter(|&&id| is_text(tokenizer, id)).count();
    let share = if window == 0 { 0.0 } else { spaces as f32 / window as f32 };

    println!(
        "    [stats] first {} tok: space={:.1}% ({}/{}), specials={}, nonempty={}/{}, stop={}",
        window, share * 100.0, spaces, window, specials, nonempty, generated.len(), stop_reason,
    );
    if share >= SPACE_SHARE_TARGET {
        eprintln!(
            "[WARN] {}: space-token share {:.1}% is above the {:.0}% target (review section 9)",
            label, share * 100.0, SPACE_SHARE_TARGET * 100.0,
        );
    }
    if nonempty == 0 {
        eprintln!(
            "[DIAG] {}: 0 non-empty tokens in {} generated (stop={}) — the model produced no text. \
             Check the constraint mask (F-08) and the trunk gradient (F-01/F-02/F-03).",
            label, generated.len(), stop_reason,
        );
    }
}

fn run(model: &mut TransformerModel, tokenizer: &Tokenizer, prompt: &str, mode: Mode) -> String {
    let mut ids = tokenizer.encode_prompt(prompt);
    let mut generated: Vec<usize> = Vec::new();
    let mut space_run = 0usize;
    let mut stop_reason = "max tokens";

    for _ in 0..MAX_NEW_TOKENS {
        let mut logits = model.forward_gpu(&ids);
        tokenizer.mask_logits(&mut logits);
        let token = match mode {
            Mode::TopK { temp, k } => model.sample_top_k(&logits, temp, k),
            Mode::TopP { temp, p } => model.sample_top_p(&logits, temp, p),
        };

        if token >= tokenizer.vocab_size() {
            eprintln!(
                "[WARN] sampler returned id {} outside the vocabulary ({}), generation stopped",
                token, tokenizer.vocab_size(),
            );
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

    let label = format!("{} / {:?}", mode.label(), prompt);
    report(tokenizer, &label, stop_reason, &generated);
    tokenizer.decode(&generated)
}

fn show(model: &mut TransformerModel, tokenizer: &Tokenizer, prompt: &str, mode: Mode) {
    let out = run(model, tokenizer, prompt, mode);
    if out.trim().is_empty() {
        println!("  [{}] -> <blank output>", prompt);
    } else {
        println!("  [{}] -> {}", prompt, out);
    }
}

fn main() -> anyhow::Result<()> {
    let model_path = "aria json/aria_checkpoint.gguf";

    let (mut model, tokenizer) = TransformerModel::load_checkpoint(model_path)?;
    model.free_training_buffers();

    let cases = [
        "привет",
        "как дела",
        "сколько будет 1 плюс 1",
        "что такое любовь",
        "расскажи о себе",
    ];

    for &(k, temp) in &[(10, 0.7f32), (20, 0.7), (20, 1.0), (20, 1.3)] {
        println!("\n=== top-k={}  temp={:.1} ===", k, temp);
        for prompt in &cases {
            show(&mut model, &tokenizer, prompt, Mode::TopK { temp, k });
        }
    }

    for &(p, temp) in &[(0.9f32, 0.7f32), (0.9, 1.0)] {
        println!("\n=== top-p={:.2}  temp={:.1} ===", p, temp);
        for prompt in &cases {
            show(&mut model, &tokenizer, prompt, Mode::TopP { temp, p });
        }
    }

    Ok(())
}
