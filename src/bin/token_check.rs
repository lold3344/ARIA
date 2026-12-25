//! Tokenizer surgery check on a freshly built vocabulary (REVIEW.md F-06, F-07).
//!
//! Builds a tiny vocabulary from a dialog corpus plus a control list of ordinary
//! Russian words, then verifies:
//!   * none of the control words is rejected by the profanity filter, i.e. every
//!     one of them reaches the vocabulary and survives encode -> decode (F-07)
//!   * a preamble before the first role marker is excluded from the loss, while
//!     assistant spans stay trained (F-06)
//!   * the mask length invariant mask.len() == tokens.len() - 1 holds
//!
//! This is the CPU-only counterpart of `token_audit`: it needs no checkpoint, so
//! it can run as a plain regression test of the tokenizer itself.

#![recursion_limit = "256"]

use aria::tokenizer::Tokenizer;

use std::collections::HashSet;

/// Reserved identifiers of the tokenizer (see Tokenizer::with_vocab).
const START_ID: usize = 2;
const END_ID: usize = 3;
const USER_ID: usize = 5;
const ASSISTANT_ID: usize = 6;

/// Ordinary Russian words that the substring filter classified as profane (F-07).
const CONTROL_WORDS: &[&str] = &[
    "себя", "тебя", "тебе", "себе",
    "состав", "составляет", "состоит", "состояние",
    "мудрость", "мудрец",
    "небо", "небе",
    "сосед", "насос", "сосна",
    "ткань", "хулиган", "ветвь",
];

/// The filter drops words seen fewer than 5 times, so feed each control word 5×.
const CONTROL_REPEATS: usize = 5;

fn norm(s: &str) -> String {
    s.to_lowercase().replace('ё', "е")
}

fn vocab_token_set(tok: &Tokenizer) -> HashSet<String> {
    let mut set = HashSet::new();
    for id in 0..tok.vocab_size() {
        if let Some(t) = tok.id_to_word(id) { set.insert(t); }
    }
    set
}

fn is_role_line(line: &str) -> bool {
    line.starts_with("Пользователь:") || line.starts_with("Ассистент:")
}

/// Trained tokens expected from assistant spans, derived from the identifier stream only.
fn assistant_span_tokens(ids: &[usize]) -> usize {
    let mut expected = 0usize;
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] != ASSISTANT_ID {
            i += 1;
            continue;
        }
        let start = i + 1;
        let mut end = ids.len();
        let mut j = start;
        while j < ids.len() {
            if ids[j] == USER_ID || ids[j] == ASSISTANT_ID {
                end = j;
                break;
            }
            j += 1;
        }
        expected += end.saturating_sub(start);
        i = if j > i { j } else { i + 1 };
    }
    expected
}

fn find_slice(hay: &[usize], needle: &[usize]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() { return None; }
    (0..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}

/// Number of preamble tokens that receive mask == 1 (must be 0 after the F-06 fix).
fn find_preamble_trained(ids: &[usize], mask: &[f32], needle: &[usize]) -> usize {
    match find_slice(ids, needle) {
        Some(start) => (start..start + needle.len())
            .filter(|&pos| pos > 0 && mask.get(pos - 1).is_some_and(|w| *w >= 0.5))
            .count(),
        None => 0,
    }
}

fn main() -> anyhow::Result<()> {
    let mut tokenizer = Tokenizer::new();

    // Feed a small dialog corpus to build the vocabulary.
    let mut corpus = String::from(
        "Пользователь: привет
Ассистент: привет
Пользователь: как дела
Ассистент: хорошо спасибо
Пользователь: сколько будет 1 плюс 1
Ассистент: 2
Пользователь: что ты умеешь
Ассистент: я могу отвечать на вопросы
");
    for w in CONTROL_WORDS {
        for _ in 0..CONTROL_REPEATS {
            corpus.push_str(w);
            corpus.push('\n');
        }
    }
    let _ = tokenizer.encode(&corpus);
    tokenizer.freeze();

    println!("\nvocab_size = {}", tokenizer.vocab_size());
    println!("reserved ids: PAD=0 UNK=1 START=2 END=3 SPACE=4 USER=5 ASSISTANT=6");
    println!("control words fed with frequency {} so the min_freq=5 filter applies to them\n",
             CONTROL_REPEATS);

    // ── 1. F-07: control words must reach the vocabulary ──
    println!("=== F-07: control words ===");
    println!("{:<14} {:>10} {:>12}", "word", "in vocab", "roundtrip");
    let vocab = vocab_token_set(&tokenizer);
    let mut missing = 0usize;
    let mut broken = 0usize;
    for w in CONTROL_WORDS {
        let key = norm(w);
        let present = vocab.contains(&key);
        let ids = tokenizer.encode(&key);
        let rt_ok = norm(&tokenizer.decode(&ids)) == key;
        if !present { missing += 1; }
        if !rt_ok { broken += 1; }
        println!("{:<14} {:>10} {:>12}", key,
                 if present { "yes" } else { "NO" },
                 if rt_ok { "ok" } else { "LOST" });
    }
    println!();
    println!("control words checked        : {}", CONTROL_WORDS.len());
    println!("missing from vocabulary      : {}   target: 0", missing);
    println!("not reproducible (roundtrip) : {}   target: 0", broken);

    // ── 2. Dialog masks, including the preamble case ──
    println!("\n=== Dialog masks (F-06) ===");
    let samples = [
        ("plain dialog", "Пользователь: привет\nАссистент: привет"),
        ("preamble", "Ты певец, любишь музыку, продолжай диалог\nПользователь: спой\nАссистент: ля ля"),
        ("no roles", "просто текст без ролей"),
        ("unmarked turn", "Пользователь: привет\nАссистент: привет\nпродолжение без роли"),
    ];
    for (label, text) in samples {
        let (ids, mask) = tokenizer.encode_dialog(text);
        let trainable = mask.iter().filter(|w| **w >= 0.5).count();
        let expected = assistant_span_tokens(&ids);
        let has_roles = text.split('\n')
            .map(|l| l.trim())
            .any(|l| !l.is_empty() && is_role_line(l));
        let first_line = text.split('\n').map(|l| l.trim()).find(|l| !l.is_empty()).unwrap_or("");
        let preamble = !first_line.is_empty() && !is_role_line(first_line);
        let preamble_trained = if preamble {
            let needle: Vec<usize> = tokenizer.encode(first_line)
                .into_iter()
                .filter(|&id| id != START_ID && id != END_ID)
                .collect();
            find_preamble_trained(&ids, &mask, &needle)
        } else {
            0
        };
        println!("[{}]", label);
        println!("  text      : {}", text.replace('\n', " | "));
        println!("  ids       : {:?}", ids);
        println!("  mask      : {:?}", mask);
        println!("  decoded   : {}", tokenizer.decode(&ids));
        println!("  tokens    : {}   mask entries: {}   trainable: {}   expected from answers: {}   extra: {}",
                 ids.len(), mask.len(), trainable, expected, trainable.saturating_sub(expected));
        println!("  role markers: {}   preamble: {} ({})",
                 if has_roles { "yes" } else { "NO" },
                 if preamble { "yes" } else { "no" },
                 if preamble {
                     if preamble_trained == 0 { "excluded from loss".to_string() } else { format!("TRAINED: {} tokens", preamble_trained) }
                 } else { "no preamble".to_string() });
        if mask.len() + 1 != ids.len() {
            println!("  ! mask length invariant violated");
        }
        println!();
    }

    // ── 3. Decoding constraint sanity (context for F-08) ──
    let mut logits = vec![0.0f32; tokenizer.vocab_size()];
    tokenizer.mask_logits(&mut logits);
    let allowed = logits.iter().filter(|v| v.is_finite()).count();
    let specials_allowed = (0..7).filter(|&id| logits.get(id).is_some_and(|v| v.is_finite())).count();
    println!("=== Decoding constraints ===");
    println!("allowed (finite) ids        : {} of {}", allowed, tokenizer.vocab_size());
    println!("reserved special ids allowed: {} of 7   (0 expected)", specials_allowed);

    // ── 4. Summary ──
    println!("\n=== Summary ===");
    println!("control words missing   : {}   target: 0  -> {}", missing,
             if missing == 0 { "PASS" } else { "FAIL" });
    println!("control words not decodable: {}   target: 0  -> {}", broken,
             if broken == 0 { "PASS" } else { "FAIL" });

    Ok(())
}
