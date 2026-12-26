//! CPU-only regression probes for F-06 and F-07; no checkpoint required.

use anyhow::{ensure, Result};
use aria::tokenizer::Tokenizer;

const CONTROL_WORDS: &[&str] = &[
    "себя", "тебя", "тебе", "себе", "состав", "составляет", "состоит", "состояние",
    "мудрость", "мудрец", "мудрый", "небо", "небе", "сосед", "насос", "сосна",
    "ткань", "хулиган", "ветвь", "сукно", "сук",
];

fn main() -> Result<()> {
    let mut tok = Tokenizer::with_vocab(1024);
    let corpus = format!("{} привет как дела хорошо еще строка вопрос ответ", CONTROL_WORDS.join(" "));
    tok.feed_batch(&vec![corpus; 5]);
    tok.freeze();

    let mut logits = vec![0.0; tok.vocab_size()];
    tok.mask_generation_logits(&mut logits);
    for &word in CONTROL_WORDS {
        let ids = tok.encode(word);
        ensure!(tok.decode(&ids) == word, "F-07: failed roundtrip: {word}");
        ensure!(ids[1..ids.len() - 1].iter().all(|&id| logits[id].is_finite()),
                "F-07: blocked BPE piece in {word}");
    }
    println!("F-07: {} control words reproducible and allowed", CONTROL_WORDS.len());

    // Compare every target, including the answer's leading SPACE for explicit roles only.
    let samples = [
        ("Пользователь: привет\nАссистент: хорошо", " хорошо", true),
        ("еще строка\nПользователь: как дела\nАссистент: хорошо\nеще строка", " хорошо еще строка", true),
        ("Пользователь: привет\nАссистент: хорошо\nПользователь: вопрос", " хорошо", false),
        ("привет как дела", "", false),
        ("вопрос\n\nответ\nеще строка", "ответ еще строка", true),
    ];
    for (text, answer, train_end) in samples {
        let (ids, mask) = tok.encode_dialog(text);
        ensure!(mask.len() + 1 == ids.len(), "F-06: wrong mask length for {text:?}");
        let trained: Vec<_> = ids[1..].iter().zip(&mask)
            .filter_map(|(&id, &m)| (m > 0.5).then_some(id)).collect();
        let expected = tok.encode(answer);
        let stop = if train_end { expected.len() } else { expected.len() - 1 };
        let targets = &expected[1..stop];
        ensure!(trained == targets, "F-06: {text:?}: trained {trained:?}, expected {targets:?}");
        println!("{text:?}: {} trained targets", trained.len());
    }
    Ok(())
}
