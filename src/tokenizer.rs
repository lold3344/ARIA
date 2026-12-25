#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use rayon::prelude::*;

const PAD:        usize = 0;
const UNK:        usize = 1;
const START:      usize = 2;
const END:        usize = 3;
const SPACE:      usize = 4;
const USER:       usize = 5;
const ASSISTANT:  usize = 6;
const SPACE_TOKEN:    &str = "<SP>";
const USER_TOKEN:     &str = "<USER>";
const ASSISTANT_TOKEN:&str = "<ASSISTANT>";

const PUNCTUATION: &[&str] = &[".", ",", "!", "?", ";", ":", "\"", "'", "(", ")", "-"];

// Заголовки ролей в диалоговых записях (отдельные строки текста).
const USER_PREFIX:      &str = "Пользователь:";
const ASSISTANT_PREFIX: &str = "Ассистент:";

// Максимум подряд идущих SPACE-токенов при генерации (F-08).
// Модульная копия нужна для вызовов вида tokenizer::MAX_SPACE_RUN.
pub const MAX_SPACE_RUN: usize = Tokenizer::MAX_SPACE_RUN;

#[inline]
fn is_punctuation(c: char) -> bool {
    matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')' | '-')
}

// ─────────────────────────────────────────────────────────────
//  Фильтр матерщины.
//
//  Два списка, разные способы сравнения:
//
//    BAD_WORDS — точные отсечённые формы (то, чем реально ругаются).
//                Слово считается матерным только если оно ЦЕЛИКОМ равно
//                элементу списка. Благодаря этому «себя», «состав»,
//                «небо», «сосед» и прочая обычная лексика не страдает.
//
//    BAD_ROOTS — только однозначные корни, которые не встречаются в
//                нормальных словах («хуй», «пизд», «бляд», «заеб»…).
//                Для них допустим поиск подстроки: такой корень не может
//                «просочиться» внутрь бытового слова. Поэтому здесь НЕТ
//                «ебя», «ебе», «еби», «ебо», «сос», «муд», «сук», «хул»:
//                именно они вырезали себя/тебя/тебе/себе, состав/состоит,
//                мудрость, небо, сосед/насос/сосна, ткань, хулиган.
//
//  Оба списка записаны в нижнем регистре и без «ё»: сравнение идёт с
//  normalize_for_profanity(), где «ё» приводится к «е».
// ─────────────────────────────────────────────────────────────

// Точные формы — сравнение по полному слову.
const BAD_WORDS: &[&str] = &[
    // хуй
    "хуй", "хуя", "хую", "хуем", "хуе", "хуи", "хуев",
    "хуйня", "хуйни", "хуйню", "хуйней", "хуйло", "хуйла",
    "нахуй", "нахуя",
    // пизд
    "пизда", "пизды", "пизде", "пизду", "пиздой",
    "пиздец", "пиздеца", "пиздецом", "пиздеть", "пиздит", "пиздишь", "пиздят",
    "пиздеж", "пиздюк", "пиздюли",
    // пидор / пидар
    "пидор", "пидора", "пидоры", "пидорский",
    "пидар", "пидара", "пидары", "пидр", "пидра", "пидры",
    // бля
    "бля", "блядь", "бляди", "блядью", "блядский", "блядская", "блядство",
    "блядина", "блядун",
    // ебать / еби
    "ебать", "ебал", "ебала", "ебали", "ебу", "ебет", "ебут", "еби", "ебите",
    "ебись", "ебало", "ебалу", "ебло", "еблом", "ебла",
    "ебанутый", "ебанутая", "ебанутые", "ебануться",
    "ебаный", "ебаная", "ебаное", "ебаные", "ебучий", "ебучая", "ебучие",
    // приставочные формы (в списке целиком, чтобы не ловить «гребет»)
    "заебал", "заебала", "заебали", "заебало", "заебись", "заебу", "заебет", "заеби",
    "наебал", "наебала", "наебали", "наебать", "наебу", "наебет", "наеби",
    "уебал", "уебала", "уебали", "уебался", "уебан", "уебище", "уебак",
    "выебал", "выебала", "выебали", "выебать", "выебу", "выебался",
    "доебал", "доебался", "доебаться", "доебу",
    "отъебись", "отъебитесь", "съебался", "съебаться", "съебу",
    "разъебал", "разъебать", "разъебался",
    "долбоеб", "долбоебы", "долбаеб",
    "охуел", "охуела", "охуели", "охуеть", "охуею", "охуенно",
    "ахуел", "ахуела", "ахуели", "ахуеть", "ахуею",
    // жопа / говно / дерьмо
    "жопа", "жопы", "жопе", "жопу", "жопой",
    "говно", "говна", "говне", "говну", "говном", "говнюк", "говнюки",
    "дерьмо", "дерьма", "дерьме", "дерьмом",
    // сосать (раньше корень «сос» съедал «сосед», «насос», «сосна»)
    "сосу", "сосешь", "сосет", "сосут", "соси", "сосите", "сосать",
    "сосал", "сосала", "сосали", "сосало",
    "посос", "пососал", "пососать", "пососи", "отсоси", "отсосал", "отсосать",
    // сука (раньше корень «сук» съедал «сукно», «сук»)
    "сука", "суки", "суке", "суку", "сукой", "сукин", "сучара", "сучары",
    "сучка", "сучку",
    // мудак (раньше корень «муд» съедал «мудрость», «мудрец», «мудрый»)
    "мудак", "мудака", "мудаки", "мудаков", "мудаку", "мудила", "мудилы", "мудило",
    // хули (не корень: «хулиган» начинается так же)
    "хули", "хуле",
];

// Однозначные корни — подстрочный поиск допустим, в нормальной лексике не встречаются.
const BAD_ROOTS: &[&str] = &[
    "хуй", "хуя", "хую", "хуе", "хуев", "хуйн",
    "пизд", "пидор", "пидар", "пидр",
    "бляд",
    "долбоеб", "долбаеб",
    "заеб", "наеб", "уеб", "выеб", "доеб",
    "отъеб", "съеб", "разъеб", "въеб",
    "охуе", "ахуе",
    "нахуй", "нахуя",
    "жоп", "говн", "дерьм",
    "сучар", "мудак", "мудил",
];

// Нижний регистр + ё→е (списки выше записаны без «ё»).
fn normalize_for_profanity(w: &str) -> String {
    w.chars()
     .map(|c| match c {
         'ё' | 'Ё' => 'е',
         _ => c.to_lowercase().next().unwrap_or(c),
     })
     .collect()
}

fn bad_words_set() -> &'static HashSet<&'static str> {
    static SET: std::sync::OnceLock<HashSet<&'static str>> = std::sync::OnceLock::new();
    SET.get_or_init(|| BAD_WORDS.iter().copied().collect())
}

// Слово матерное, если оно целиком равно известной форме или содержит
// однозначный корень. Обычные слова («себя», «состав», «небо») не блокируются.
fn is_bad_word(word: &str) -> bool {
    let w = normalize_for_profanity(word);
    if w.is_empty() { return false; }
    if bad_words_set().contains(w.as_str()) { return true; }
    BAD_ROOTS.iter().any(|r| w.contains(r))
}

// Проверка BPE-токена: точное совпадение с формой или безопасный корень.
fn is_bad_token(tok: &str) -> bool {
    if tok.starts_with('<') { return false; }   // служебные токены
    let t = normalize_for_profanity(tok);
    if t.is_empty() || t.chars().all(|c| !c.is_alphabetic()) { return false; }
    if bad_words_set().contains(t.as_str()) { return true; }
    BAD_ROOTS.iter().any(|r| t.contains(r))
}

// Текст токена, который разрешён к генерации (F-08).
// SPACE разрешён, остальные служебные «<...>» (PAD/UNK/START/END/USER/ASSISTANT) — нет:
// именно `<`-фильтр раньше пропускал служебные токены в маску ограничений, из-за чего
// модель зацикливалась на SPACE.
fn is_generation_allowed_text(tok: &str) -> bool {
    if tok.is_empty() { return false; }
    if tok == SPACE_TOKEN { return true; }
    if tok.starts_with('<') { return false; }   // служебный маркер, не SPACE
    if PUNCTUATION.contains(&tok) { return true; }
    tok.chars().all(|c| is_cyrillic(c) || c.is_ascii_digit())
}

// ─────────────────────────────────────────────────────────────
//  Unicode whitelist: кириллица + базовая пунктуация + цифры
// ─────────────────────────────────────────────────────────────

#[inline]
fn is_allowed_char(c: char) -> bool {
    matches!(c,
        'а'..='я' | 'А'..='Я' | 'ё' | 'Ё'  // кириллица
        | '0'..='9'
        | ' ' | '-' | ',' | '.' | '!' | '?' | ':' | ';' | '\'' | '"' | '(' | ')'
    )
}

#[inline]
fn is_cyrillic(c: char) -> bool {
    matches!(c, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё')
}

// Возвращает true если строка ≥90% кириллицы (по буквам)
fn cyrillic_ratio(s: &str) -> bool {
    let letters: usize = s.chars().filter(|c| c.is_alphabetic()).count();
    if letters == 0 { return false; }
    let cyr: usize = s.chars().filter(|c| is_cyrillic(*c)).count();
    cyr * 100 / letters >= 90
}

// Очистка слова: только whitelist символы, ё→е, нижний регистр
fn clean_word(w: &str) -> String {
    w.chars()
     .filter(|&c| is_allowed_char(c))
     .map(|c| match c {
         'ё' | 'Ё' => 'е',  // нормализация ё→е для стабильности
         _ => c.to_lowercase().next().unwrap_or(c),
     })
     .collect::<String>()
     .trim_matches(|c: char| !c.is_alphanumeric())
     .to_string()
}

// Фильтрует строку: убирает non-whitelist символы полностью
fn clean_line(s: &str) -> String {
    s.chars().filter(|&c| is_allowed_char(c)).collect()
}

// ─────────────────────────────────────────────────────────────
//  Fast incremental BPE training (CPU + Rayon)
// ─────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────
//  Tokenizer
// ─────────────────────────────────────────────────────────────
pub struct Tokenizer {
    merges:       Vec<(String, String)>,
    merge_rank:   HashMap<(String, String), usize>,
    token_to_id:  HashMap<String, usize>,
    id_to_token:  HashMap<usize, String>,
    // Set of token IDs that pass the Cyrillic whitelist (for constrained decoding)
    allowed_ids:  HashSet<usize>,
    // Set of token IDs that contain profanity / vulgar substrings
    bad_ids:      HashSet<usize>,
    target_vocab: usize,
    frozen:       bool,
    word_freq:    HashMap<String, usize>,
    // Versioning: hash of (sorted merges list) — prevents loading stale caches
    merges_hash:  u64,
}

fn hash_merges(merges: &[(String, String)]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for (a, b) in merges {
        for byte in a.bytes().chain(b.bytes()).chain(std::iter::once(b'|')) {
            h ^= byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

// ─────────────────────────────────────────────────────────────
//  BPE training — fast incremental CPU implementation
//
//  Key idea: maintain a pair_freq HashMap and update only the
//  pairs *affected* by each merge, instead of recomputing all
//  pairs from scratch on every step.  This turns O(steps × words)
//  into O(steps × affected_words) which is 100-1000× faster.
//
//  Words are stored as Vec<u32> (token ids) to avoid String
//  heap allocations inside the hot loop.
// ─────────────────────────────────────────────────────────────
fn bpe_get_id(tok: &str, tok_to_id: &mut HashMap<String, u32>, id_to_tok: &mut Vec<String>) -> u32 {
    if let Some(&id) = tok_to_id.get(tok) { return id; }
    let id = id_to_tok.len() as u32;
    tok_to_id.insert(tok.to_string(), id);
    id_to_tok.push(tok.to_string());
    id
}

fn train_bpe(word_freq: &HashMap<String, usize>, num_merges: usize) -> Vec<(String, String)> {
    // ── Build initial token table (single chars) ──────────────
    let mut id_to_tok: Vec<String> = Vec::new();
    let mut tok_to_id: HashMap<String, u32> = HashMap::new();

    // Each word: (token_ids, freq).  Only Cyrillic chars + digits.
    // Build char→id first (single-threaded, needs mut tok_to_id/id_to_tok)
    let mut vocab: Vec<(Vec<u32>, usize)> = word_freq.iter()
        .filter(|(_, &f)| f > 0)
        .filter_map(|(w, &f)| {
            let ids: Vec<u32> = w.chars()
                .filter(|c| is_cyrillic(*c) || c.is_ascii_digit())
                .map(|c| bpe_get_id(&c.to_string(), &mut tok_to_id, &mut id_to_tok))
                .collect();
            if ids.is_empty() { None } else { Some((ids, f)) }
        })
        .collect();

    let n_words = vocab.len();

    // ── Initial pair frequency count (parallel) ───────────────
    let mut pair_freq: HashMap<(u32, u32), i64> = vocab.par_iter()
        .fold(HashMap::new, |mut acc, (ids, f)| {
            for w in ids.windows(2) {
                *acc.entry((w[0], w[1])).or_insert(0) += *f as i64;
            }
            acc
        })
        .reduce(HashMap::new, |mut a, b| {
            for (k, v) in b { *a.entry(k).or_insert(0) += v; }
            a
        });

    // For each pair, which word indices contain it — for incremental update
    // We rebuild this lazily: recount from pair_freq after each merge.
    // To avoid O(n_words) scan per step we maintain pair→word_set.
    // Build it once, then update incrementally.
    let mut pair_to_words: HashMap<(u32, u32), Vec<usize>> = {
        let mut m: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (wi, (ids, _)) in vocab.iter().enumerate() {
            for w in ids.windows(2) {
                m.entry((w[0], w[1])).or_default().push(wi);
            }
        }
        m
    };

    let mut merges: Vec<(String, String)> = Vec::with_capacity(num_merges);

    println!("BPE: {} merges on {} words...", num_merges, n_words);
    let _ = std::io::stdout().flush();

    for step in 0..num_merges {
        // ── Find best pair ────────────────────────────────────
        let best = pair_freq.iter()
            .filter(|(_, &v)| v > 0)
            .max_by(|(pa, &va), (pb, &vb)| {
                va.cmp(&vb).then_with(|| {
                    // tie-break: lexicographic on token strings for determinism
                    let sa = format!("{}{}", id_to_tok[pa.0 as usize], id_to_tok[pa.1 as usize]);
                    let sb = format!("{}{}", id_to_tok[pb.0 as usize], id_to_tok[pb.1 as usize]);
                    sb.cmp(&sa)
                })
            });

        let (&(a_id, b_id), &freq) = match best {
            Some(r) => r,
            None => break,
        };
        if freq <= 0 { break; }

        let a_tok  = id_to_tok[a_id as usize].clone();
        let b_tok  = id_to_tok[b_id as usize].clone();
        let merged = format!("{}{}", a_tok, b_tok);

        // Only allow fully-Cyrillic merges
        if !merged.chars().all(|c| is_cyrillic(c) || c.is_ascii_digit()) {
            pair_freq.insert((a_id, b_id), 0);
            continue;
        }

        let ab_id = bpe_get_id(&merged, &mut tok_to_id, &mut id_to_tok);

        if step % 500 == 0 {
            println!("  BPE step {}/{} best={} (freq={})", step, num_merges, merged, freq);
            let _ = std::io::stdout().flush();
        }

        merges.push((a_tok.clone(), b_tok.clone()));

        // ── Apply merge to affected words only ────────────────
        let affected: Vec<usize> = pair_to_words
            .get(&(a_id, b_id))
            .cloned()
            .unwrap_or_default();

        for wi in &affected {
            let (ids, wf) = &mut vocab[*wi];
            if ids.len() < 2 { continue; }
            let f = *wf as i64;

            let mut i = 0;
            while i < ids.len().saturating_sub(1) {
                if ids[i] == a_id && ids[i + 1] == b_id {
                    // Remove pairs touching this position from pair_freq
                    if i > 0 {
                        *pair_freq.entry((ids[i - 1], ids[i])).or_insert(0) -= f;
                        *pair_freq.entry((ids[i - 1], ab_id)).or_insert(0) += f;
                        pair_to_words.entry((ids[i - 1], ab_id)).or_default().push(*wi);
                    }
                    // ids[i+1] might become ab_id's right neighbour
                    let right_exists = i + 2 < ids.len();
                    if right_exists {
                        *pair_freq.entry((ids[i + 1], ids[i + 2])).or_insert(0) -= f;
                        *pair_freq.entry((ab_id, ids[i + 2])).or_insert(0) += f;
                        pair_to_words.entry((ab_id, ids[i + 2])).or_default().push(*wi);
                    }
                    // Remove the merged pair itself
                    *pair_freq.entry((a_id, b_id)).or_insert(0) -= f;

                    ids[i] = ab_id;
                    ids.remove(i + 1);
                    // Don't advance i — newly merged token may pair with next
                } else {
                    i += 1;
                }
            }
        }

        // Remove exhausted entry
        pair_freq.remove(&(a_id, b_id));
        pair_to_words.remove(&(a_id, b_id));
    }

    merges
}

fn encode_word(word: &str, tokens: &mut Vec<usize>, token_to_id: &HashMap<String, usize>, merge_rank: &HashMap<(String, String), usize>) {
    let w: String = word.chars().filter(|c| is_cyrillic(*c) || c.is_ascii_digit()).collect();
    if w.is_empty() { return; }
    let pieces = apply_merges(&w, merge_rank);
    for piece in pieces {
        if let Some(&id) = token_to_id.get(&piece) {
            tokens.push(id);
        }
    }
}

fn apply_merges(word: &str, merge_rank: &HashMap<(String, String), usize>) -> Vec<String> {
    if word.is_empty() { return vec![]; }
    let mut pieces: Vec<String> = word.chars()
        .filter(|c| is_cyrillic(*c) || c.is_ascii_digit())
        .map(|c| c.to_string())
        .collect();
    loop {
        if pieces.len() <= 1 { break; }
        let mut best_rank = usize::MAX;
        let mut best_idx  = usize::MAX;
        for i in 0..pieces.len() - 1 {
            if let Some(&rank) = merge_rank.get(&(pieces[i].clone(), pieces[i+1].clone())) {
                if rank < best_rank { best_rank = rank; best_idx = i; }
            }
        }
        if best_idx == usize::MAX { break; }
        let merged = format!("{}{}", pieces[best_idx], pieces[best_idx+1]);
        pieces.remove(best_idx + 1);
        pieces[best_idx] = merged;
    }
    pieces
}

// ─────────────────────────────────────────────────────────────
//  Dialog helpers (F-06)
// ─────────────────────────────────────────────────────────────

// Push a role marker, keeping it separated from the surrounding text:
// a SPACE is inserted in front of the marker when the previous token is not SPACE,
// so role tokens never glue to text ("...ответ<USER>" must not happen).
fn push_role_token(tokens: &mut Vec<usize>, labels: &mut Vec<f32>, role: usize) {
    if tokens.last().copied() != Some(SPACE) {
        tokens.push(SPACE);
        labels.push(0.0);
    }
    tokens.push(role);
    labels.push(0.0); // the role marker itself is never a training target
}

// Encode one dialog line, marking every token it produces with `label`.
// A SPACE is inserted between the line and the previous token, so lines never merge
// into one word.
fn push_dialog_line(
    tok: &Tokenizer,
    tokens: &mut Vec<usize>,
    labels: &mut Vec<f32>,
    line: &str,
    label: f32,
) {
    if line.trim().is_empty() { return; }
    if tokens.last().copied().map(|t| t != SPACE && t != START).unwrap_or(false) {
        tokens.push(SPACE);
        labels.push(label);
    }
    tok.encode_text_to_tokens(&clean_line(line), tokens);
    labels.resize(tokens.len(), label);
}

// ─────────────────────────────────────────────────────────────
//  Tokenizer impl
// ─────────────────────────────────────────────────────────────
impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    pub fn new() -> Self {
        let target = std::env::var("ARIA_VOCAB_SIZE")
            .ok().and_then(|s| s.parse().ok()).filter(|&n| n >= 512)
            .unwrap_or(32_000);
        Self::with_vocab(target)
    }

    pub fn with_vocab(target: usize) -> Self {
        let mut t = Self {
            merges:       Vec::new(),
            merge_rank:   HashMap::new(),
            token_to_id:  HashMap::new(),
            id_to_token:  HashMap::new(),
            allowed_ids:  HashSet::new(),
            bad_ids:      HashSet::new(),
            target_vocab: target,
            frozen:       false,
            word_freq:    HashMap::new(),
            merges_hash:  0,
        };
        t.add_special("<PAD>",   PAD);
        t.add_special("<UNK>",   UNK);
        t.add_special("<START>", START);
        t.add_special("<END>",   END);
        t.add_special(SPACE_TOKEN, SPACE);
        t.add_special(USER_TOKEN, USER);
        t.add_special(ASSISTANT_TOKEN, ASSISTANT);
        t
    }

    fn add_special(&mut self, tok: &str, id: usize) {
        self.token_to_id.insert(tok.to_string(), id);
        self.id_to_token.insert(id, tok.to_string());
    }

    // ─────────────────────────────────────────────────────────
    //  Ограничения декодирования (F-08)
    // ─────────────────────────────────────────────────────────

    /// Максимум подряд идущих SPACE-токенов, после которого SPACE запрещается.
    pub const MAX_SPACE_RUN: usize = 4;

    /// true для PAD и END — терминаторы генерации.
    pub fn is_stop_token(&self, id: usize) -> bool {
        id == PAD || id == END
    }

    /// true для SPACE — единственного служебного токена, который можно генерировать.
    pub fn is_space_token(&self, id: usize) -> bool {
        id == SPACE
    }

    /// true для любого служебного id, помеченного «<...>», кроме SPACE.
    pub fn is_special_token(&self, id: usize) -> bool {
        if id == SPACE { return false; }
        if matches!(id, PAD | UNK | START | END | USER | ASSISTANT) { return true; }
        self.id_to_token.get(&id).map(|t| t.starts_with('<')).unwrap_or(false)
    }

    // allowed_ids: SPACE, пунктуация, кириллица/цифры. Служебные токены
    // (PAD/UNK/START/END/USER/ASSISTANT) исключены — иначе модель зацикливается
    // на SPACE и уходит в пустой ответ.
    fn build_allowed_ids(&self) -> HashSet<usize> {
        let mut ids = HashSet::new();
        for (tok, &id) in self.token_to_id.iter() {
            if self.is_special_token(id) { continue; }
            if is_generation_allowed_text(tok) { ids.insert(id); }
        }
        ids
    }

    pub fn freeze(&mut self) {
        let num_merges = self.target_vocab.saturating_sub(4 + 512);

        // Only keep words with ≥90% Cyrillic content and min_freq >= 5
        let filtered: HashMap<String, usize> = self.word_freq.iter()
            .filter(|(w, &f)| f >= 5 && cyrillic_ratio(w) && !is_bad_word(w))
            .map(|(w, &f)| (w.clone(), f))
            .collect();

        println!("BPE: training {} merges on {} unique words (min_freq=5, cyrillic≥90%)...",
                 num_merges, filtered.len());

        let merges = train_bpe(&filtered, num_merges);
        self.merges_hash = hash_merges(&merges);
        self.merge_rank  = merges.iter().enumerate()
            .map(|(i, (a, b))| ((a.clone(), b.clone()), i))
            .collect();
        self.merges = merges;

        // Build vocab: only Cyrillic chars from filtered words
        let mut chars: HashSet<String> = HashSet::new();
        for word in filtered.keys() {
            for c in word.chars() {
                if is_cyrillic(c) || c.is_ascii_digit() {
                    chars.insert(c.to_string());
                }
            }
        }
        let mut sorted_chars: Vec<String> = chars.into_iter().collect();
        sorted_chars.sort();

        let mut next_id = 7usize; // 0-6 reserved for special tokens incl. SPACE, USER, ASSISTANT
        for tok in &sorted_chars {
            if !self.token_to_id.contains_key(tok) {
                self.token_to_id.insert(tok.clone(), next_id);
                self.id_to_token.insert(next_id, tok.clone());
                next_id += 1;
            }
        }
        for (a, b) in &self.merges {
            let tok = format!("{}{}", a, b);
            if !self.token_to_id.contains_key(&tok) {
                self.token_to_id.insert(tok.clone(), next_id);
                self.id_to_token.insert(next_id, tok);
                next_id += 1;
            }
        }
        // Punctuation tokens
        for p in PUNCTUATION {
            if !self.token_to_id.contains_key(*p) {
                self.token_to_id.insert(p.to_string(), next_id);
                self.id_to_token.insert(next_id, p.to_string());
                next_id += 1;
            }
        }

        // Build bad_ids: profanity / vulgar tokens that must not be generated
        self.bad_ids = self.token_to_id.iter()
            .filter(|(tok, _)| is_bad_token(tok))
            .map(|(_, &id)| id)
            .collect();

        // Build allowed_ids: SPACE, punctuation, Cyrillic/digit tokens.
        // Service tokens (PAD/UNK/START/END/USER/ASSISTANT) are excluded, profanity too.
        let bad_ids = self.bad_ids.clone();
        self.allowed_ids = self.build_allowed_ids()
            .into_iter()
            .filter(|id| !bad_ids.contains(id))
            .collect();

        println!("BPE: vocab size = {}  allowed_ids = {}  bad_ids = {}",
                 self.token_to_id.len(), self.allowed_ids.len(), self.bad_ids.len());
        self.frozen = true;
    }

    // Feed a large batch of texts in parallel for vocabulary building.
    // Must be called before freeze(). Much faster than calling encode() line by line.
    pub fn feed_batch(&mut self, texts: &[String]) {
        assert!(!self.frozen, "feed_batch called after freeze");
        // Count word frequencies in parallel, then merge into self.word_freq
        let merged: HashMap<String, usize> = texts.par_iter()
            .fold(HashMap::new, |mut acc, text| {
                let cleaned = clean_line(text);
                for word in cleaned.split_whitespace() {
                    let w = clean_word(word);
                    if w.len() >= 2 && cyrillic_ratio(&w) && !is_bad_word(&w) {
                        *acc.entry(w).or_insert(0) += 1;
                    }
                }
                acc
            })
            .reduce(HashMap::new, |mut a, b| {
                for (k, v) in b { *a.entry(k).or_insert(0) += v; }
                a
            });
        for (k, v) in merged {
            *self.word_freq.entry(k).or_insert(0) += v;
        }
    }

    pub fn encode(&mut self, text: &str) -> Vec<usize> {
        if !self.frozen {
            // Pre-training: accumulate word frequencies — only Russian words
            let cleaned = clean_line(text);
            for word in cleaned.split_whitespace() {
                let w = clean_word(word);
                // UNK not counted in statistics — skip unknown/short/non-Cyrillic
                if w.len() >= 2 && cyrillic_ratio(&w) && !is_bad_word(&w) {
                    *self.word_freq.entry(w).or_insert(0) += 1;
                }
            }
            return vec![];
        }

        let mut tokens = vec![START];
        self.encode_text_to_tokens(&clean_line(&text.replace('\n', " ")), &mut tokens);
        tokens.push(END);
        tokens
    }

    // Encode a user prompt for inference, matching the SFT training format:
    //   <START> <SP> <USER> [user tokens] <SP> <ASSISTANT>
    // The model then generates tokens starting from the ASSISTANT position.
    // The separators repeat exactly what encode_dialog produces, so the inference
    // prefix is identical to the training prefix (role markers never touch text).
    pub fn encode_prompt(&self, user_text: &str) -> Vec<usize> {
        let mut tokens = vec![START];
        let mut labels = vec![0.0f32];
        push_role_token(&mut tokens, &mut labels, USER);
        push_dialog_line(self, &mut tokens, &mut labels, user_text, 0.0);
        push_role_token(&mut tokens, &mut labels, ASSISTANT);
        tokens
    }

    // Encode text and build a target mask for supervised dialog fine-tuning.
    //
    // Shape: <START> <SP> <USER> <SP> text... <SP> <ASSISTANT> <SP> text... <END>
    //
    // mask[t] == 1.0 means the target token at position t+1 (seq[t+1]) belongs to an
    // assistant answer and should contribute to the loss. Invariant:
    // mask.len() == tokens.len() - 1.
    //
    // Supported input shapes (F-06):
    //   * "Пользователь: ...\nАссистент: ..."  — role markers;
    //   * preamble lines before the first role marker are a SYSTEM prompt: they are
    //     tokenised (the model sees them) but never trained;
    //   * a record without any role marker is split by the "task → answer" heuristic:
    //     the first line is the task (mask 0), the remaining lines are the answer.
    pub fn encode_dialog(&mut self, text: &str) -> (Vec<usize>, Vec<f32>) {
        let mut tokens: Vec<usize> = vec![START];
        // labels[i] refers to tokens[i]: 1.0 -> predicting tokens[i] is trained.
        // mask[t] is labels[t + 1], therefore labels[0] (START) is never used.
        let mut labels: Vec<f32> = vec![0.0];

        let mut saw_role = false;
        let mut current_is_assistant = false;
        // Token span (start, end) of every non-empty line; end is only used for
        // diagnostics, the no-role heuristic needs the start of the answer line.
        let mut line_spans: Vec<(usize, usize)> = Vec::new();

        for raw in text.split('\n') {
            let trimmed = raw.trim();
            if trimmed.is_empty() { continue; }
            let span_start = tokens.len();

            if let Some(rest) = trimmed.strip_prefix(USER_PREFIX) {
                saw_role = true;
                current_is_assistant = false;
                push_role_token(&mut tokens, &mut labels, USER);
                push_dialog_line(self, &mut tokens, &mut labels, rest, 0.0);
            } else if let Some(rest) = trimmed.strip_prefix(ASSISTANT_PREFIX) {
                saw_role = true;
                current_is_assistant = true;
                push_role_token(&mut tokens, &mut labels, ASSISTANT);
                push_dialog_line(self, &mut tokens, &mut labels, rest, 1.0);
            } else if !saw_role {
                // System preamble (before the first role marker): kept in the sequence,
                // excluded from the loss. Previously this branch injected <USER> in the
                // middle of the preceding assistant answer.
                push_dialog_line(self, &mut tokens, &mut labels, trimmed, 0.0);
            } else {
                // Continuation of the current turn (multi-line answer or question).
                // No extra role token is injected, so turn boundaries stay intact.
                let label = if current_is_assistant { 1.0 } else { 0.0 };
                push_dialog_line(self, &mut tokens, &mut labels, trimmed, label);
            }

            line_spans.push((span_start, tokens.len()));
        }

        // <END> is a target only when the record ends with an assistant answer;
        // after a trailing user question there is nothing to learn.
        let end_label = if saw_role && !current_is_assistant { 0.0 } else { 1.0 };
        tokens.push(END);
        labels.push(end_label);

        if !saw_role {
            if !text.contains('\n') {
                // Last resort: a single unstructured line. There is no way to tell task
                // from answer, so the whole line is trained (old behaviour) instead of
                // silently producing a sequence with no loss at all.
                for label in labels.iter_mut().skip(1) { *label = 1.0; }
            } else if line_spans.len() >= 2 {
                // Heuristic "task → answer": everything up to the first '\n' is the task,
                // the rest is the answer and is trained.
                let answer_start = line_spans[1].0;
                for (i, label) in labels.iter_mut().enumerate().skip(1) {
                    *label = if i >= answer_start { 1.0 } else { 0.0 };
                }
            } else {
                // A newline is present but there is no answer line: nothing to train
                // (training the question alone is exactly the F-06 defect).
                for label in labels.iter_mut().skip(1) { *label = 0.0; }
            }
        }

        debug_assert_eq!(labels.len(), tokens.len());
        let mask: Vec<f32> = labels[1..].to_vec();
        debug_assert_eq!(mask.len(), tokens.len() - 1);
        (tokens, mask)
    }

    fn encode_text_to_tokens(&self, text: &str, tokens: &mut Vec<usize>) {
        let mut word_buf = String::new();
        for c in text.chars() {
            if c.is_alphabetic() || c.is_ascii_digit() {
                word_buf.push(c);
            } else if c == ' ' {
                if !word_buf.is_empty() {
                    encode_word(&word_buf, tokens, &self.token_to_id, &self.merge_rank);
                    word_buf.clear();
                }
                if tokens.last() != Some(&SPACE) {
                    tokens.push(SPACE);
                }
            } else if is_punctuation(c) {
                if !word_buf.is_empty() {
                    encode_word(&word_buf, tokens, &self.token_to_id, &self.merge_rank);
                    word_buf.clear();
                }
                if let Some(&id) = self.token_to_id.get(&c.to_string()) {
                    tokens.push(id);
                }
            }
        }
        if !word_buf.is_empty() {
            encode_word(&word_buf, tokens, &self.token_to_id, &self.merge_rank);
        }
    }

    pub fn vocab_size(&self) -> usize { self.token_to_id.len() }

    pub fn id_to_word(&self, id: usize) -> Option<String> {
        self.id_to_token.get(&id).cloned()
    }

    // Decode a sequence of token IDs back into a string.
    // BPE subwords are concatenated directly; punctuation is preserved; SPACE becomes a real space.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        for &id in ids {
            if id == SPACE {
                out.push(' ');
                continue;
            }
            if let Some(word) = self.id_to_token.get(&id) {
                if word.starts_with('<') { continue; }
                out.push_str(word);
            }
        }
        out
    }

    // Constrained decoding: mask logits of non-Cyrillic, service (F-08) and profanity
    // tokens to -inf. SPACE, punctuation and Cyrillic/digit tokens stay available.
    pub fn mask_logits(&self, logits: &mut [f32]) {
        for (id, v) in logits.iter_mut().enumerate() {
            if !self.allowed_ids.contains(&id) || self.bad_ids.contains(&id) {
                *v = f32::NEG_INFINITY;
            }
        }
    }

    // Sanity check: encode → decode roundtrip
    pub fn roundtrip_check(&mut self, text: &str) -> bool {
        let ids = self.encode(text);
        let decoded = self.decode(&ids);
        // Check decoded contains only allowed chars
        decoded.chars().all(|c| is_allowed_char(c) || c == ' ')
    }

    pub fn merges_hash(&self) -> u64 { self.merges_hash }

    pub fn to_json_string(&self) -> String {
        let id_to_word_str: HashMap<String, String> = self.id_to_token.iter()
            .map(|(k, v)| (k.to_string(), v.clone())).collect();
        let merges_list: Vec<[String; 2]> = self.merges.iter()
            .map(|(a, b)| [a.clone(), b.clone()]).collect();
        serde_json::to_string(&serde_json::json!({
            "version":     "bpe_v3_roles",
            "merges_hash": self.merges_hash,
            "word_to_id":  self.token_to_id,
            "id_to_word":  id_to_word_str,
            "merges":      merges_list,
        })).unwrap_or_default()
    }

    pub fn from_json_string(s: &str) -> anyhow::Result<Self> {
        Self::load_from_value(serde_json::from_str(s)?)
    }

    pub fn save(&self, path: &str) -> anyhow::Result<()> {
        let id_to_word_str: HashMap<String, String> = self.id_to_token.iter()
            .map(|(k, v)| (k.to_string(), v.clone())).collect();
        let merges_list: Vec<[String; 2]> = self.merges.iter()
            .map(|(a, b)| [a.clone(), b.clone()]).collect();
        let data = serde_json::json!({
            "version": "bpe_v3_roles",
            "merges_hash": self.merges_hash,
            "word_to_id":  self.token_to_id,
            "id_to_word":  id_to_word_str,
            "merges":      merges_list,
        });
        fs::write(path, serde_json::to_string(&data)?)?;
        Ok(())
    }

    pub fn load(path: &str) -> anyhow::Result<Self> {
        Self::load_from_value(serde_json::from_str(&fs::read_to_string(path)?)?)
    }

    fn load_from_value(data: serde_json::Value) -> anyhow::Result<Self> {
        // Version guard — refuse to load old tokenizers
        let ver = data["version"].as_str().unwrap_or("");
        if ver != "bpe_v3_roles" {
            anyhow::bail!("Stale tokenizer (version='{}'), please retrain from scratch", ver);
        }

        let mut t = Tokenizer::new();
        t.token_to_id.clear();
        t.id_to_token.clear();

        if let Some(obj) = data["word_to_id"].as_object() {
            for (word, id) in obj {
                if let Some(n) = id.as_u64() {
                    t.token_to_id.insert(word.clone(), n as usize);
                }
            }
        }
        if let Some(obj) = data["id_to_word"].as_object() {
            for (id_str, word) in obj {
                if let (Ok(n), Some(w)) = (id_str.parse::<usize>(), word.as_str()) {
                    t.id_to_token.insert(n, w.to_string());
                }
            }
        }
        if let Some(arr) = data["merges"].as_array() {
            for item in arr {
                if let Some(pair) = item.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            t.merges.push((a.to_string(), b.to_string()));
                        }
                    }
                }
            }
        }

        t.merges_hash = data["merges_hash"].as_u64().unwrap_or(0);
        t.merge_rank  = t.merges.iter().enumerate()
            .map(|(i, (a, b))| ((a.clone(), b.clone()), i)).collect();

        // Ensure reserved special tokens exist in a loaded tokenizer
        if !t.token_to_id.contains_key(SPACE_TOKEN) {
            t.token_to_id.insert(SPACE_TOKEN.to_string(), SPACE);
            t.id_to_token.insert(SPACE, SPACE_TOKEN.to_string());
        }
        if !t.token_to_id.contains_key(USER_TOKEN) {
            t.token_to_id.insert(USER_TOKEN.to_string(), USER);
            t.id_to_token.insert(USER, USER_TOKEN.to_string());
        }
        if !t.token_to_id.contains_key(ASSISTANT_TOKEN) {
            t.token_to_id.insert(ASSISTANT_TOKEN.to_string(), ASSISTANT);
            t.id_to_token.insert(ASSISTANT, ASSISTANT_TOKEN.to_string());
        }
        let mut next_id = t.token_to_id.len();
        for p in PUNCTUATION {
            if !t.token_to_id.contains_key(*p) {
                t.token_to_id.insert(p.to_string(), next_id);
                t.id_to_token.insert(next_id, p.to_string());
                next_id += 1;
            }
        }

        // Rebuild bad_ids and allowed_ids (F-08: service tokens are not generable)
        t.bad_ids = t.token_to_id.iter()
            .filter(|(tok, _)| is_bad_token(tok))
            .map(|(_, &id)| id)
            .collect();
        // PAD/UNK/START/END are not present in older checkpoints; is_special_token
        // still recognises them by reserved id, and they are masked as not allowed.
        let bad_ids = t.bad_ids.clone();
        t.allowed_ids = t.build_allowed_ids()
            .into_iter()
            .filter(|id| !bad_ids.contains(id))
            .collect();

        t.frozen = true;
        Ok(t)
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> Tokenizer {
        let mut tokenizer = Tokenizer::with_vocab(512);
        let texts = vec![
            "Пользователь: привет\nАссистент: здравствуйте".to_string();
            5
        ];
        tokenizer.feed_batch(&texts);
        tokenizer.freeze();
        tokenizer
    }

    #[test]
    fn dialog_mask_trains_assistant_response_and_end_only() {
        let mut tokenizer = tokenizer();
        let (tokens, mask) = tokenizer.encode_dialog(
            "Пользователь: привет\nАссистент: здравствуйте"
        );
        let assistant = tokens.iter().position(|&id| id == ASSISTANT).unwrap();
        assert_eq!(mask.len(), tokens.len() - 1);
        assert!(mask[assistant..].iter().all(|&weight| weight == 1.0));
        assert!(mask[..assistant].iter().all(|&weight| weight == 0.0));
    }

    #[test]
    fn dialog_mask_does_not_train_following_user_turn() {
        let mut tokenizer = tokenizer();
        let (tokens, mask) = tokenizer.encode_dialog(
            "Пользователь: привет\nАссистент: здравствуйте\nПользователь: как дела"
        );
        let user = tokens.iter().rposition(|&id| id == USER).unwrap();
        assert!(mask[..user].contains(&1.0));
        assert!(mask[user..].iter().all(|&weight| weight == 0.0));
    }

    // ── F-07: фильтр матерщины не режет обычную лексику ──────────────

    #[test]
    fn ordinary_words_are_not_profane() {
        const CONTROL: &[&str] = &[
            "себя", "тебя", "тебе", "себе",
            "состав", "составляет", "состоит", "состояние",
            "мудрость", "мудрец", "мудрый",
            "небо", "небе",
            "сосед", "насос", "сосна",
            "ткань", "хулиган", "ветвь",
        ];
        for w in CONTROL {
            assert!(!is_bad_word(w), "обычное слово '{}' помечено как матерное", w);
        }
        // Раньше эти корни резали сосед/небо/мудрость/хулигана.
        for tok in ["сос", "небо", "муд", "хул", "ебя", "сук", "ткань"] {
            assert!(!is_bad_token(tok), "обычный токен '{}' помечен как матерный", tok);
        }
        // Настоящая матерщина по-прежнему отсекается.
        for w in ["хуй", "хуйня", "пизда", "блядь", "заебал", "долбоеб"] {
            assert!(is_bad_word(w), "мат '{}' не отсечён", w);
        }
        for tok in ["хуй", "пизд", "бляд", "заеб"] {
            assert!(is_bad_token(tok), "матерный токен '{}' не отсечён", tok);
        }
        assert!(!is_bad_token("<USER>"), "служебный токен не должен фильтроваться");
    }

    // ── F-06: преамбула — системный промпт, не лосс ─────────────────

    #[test]
    fn dialog_mask_excludes_system_preamble() {
        let mut tokenizer = tokenizer();
        let (tokens, mask) = tokenizer.encode_dialog(
            "ты певец\nПользователь: привет\nАссистент: здравствуйте"
        );
        assert_eq!(mask.len(), tokens.len() - 1);

        let user = tokens.iter().position(|&id| id == USER).unwrap();
        let assistant = tokens.iter().position(|&id| id == ASSISTANT).unwrap();
        assert!(user > 1, "преамбула должна занимать токены перед маркером роли");
        assert!(mask[..user].iter().all(|&w| w == 0.0),
                "преамбула не должна попадать в лосс: {:?}", &mask[..user]);
        assert!(mask[assistant..].iter().all(|&w| w == 1.0),
                "ответ ассистента должен обучаться");

        // Маркеры ролей отделены от текста пробелом.
        assert_eq!(tokens[user - 1], SPACE);
        assert_eq!(tokens[assistant - 1], SPACE);
    }

    #[test]
    fn dialog_continuation_lines_do_not_inject_user_token() {
        let mut tokenizer = tokenizer();
        let (tokens, mask) = tokenizer.encode_dialog(
            "преамбула\nПользователь: привет\nАссистент: здравствуйте\nеще строка"
        );
        assert_eq!(tokens.iter().filter(|&&id| id == USER).count(), 1);
        assert_eq!(tokens.iter().filter(|&&id| id == ASSISTANT).count(), 1);
        assert_eq!(mask.len(), tokens.len() - 1);
        // Продолжение ответа ассистента — тоже цель обучения.
        assert_eq!(*mask.last().unwrap(), 1.0);
    }

    #[test]
    fn dialog_mask_without_roles_splits_task_and_answer() {
        let mut tokenizer = tokenizer();
        let (tokens, mask) = tokenizer.encode_dialog("вопрос\nответ");
        assert_eq!(mask.len(), tokens.len() - 1);
        assert_eq!(mask[0], 0.0, "первый токен задания не обучается");

        // В задании нет пробелов, поэтому первый SPACE — это разделитель строк:
        // токены после него принадлежат ответу.
        let sep = tokens.iter().position(|&id| id == SPACE)
            .expect("между заданием и ответом должен стоять SPACE");
        assert!(tokens.iter().any(|&id| id != START && id != SPACE),
                "в словаре нет букв задания/ответа: {:?}", tokens);

        // mask[t] относится к tokens[t+1]: всё до разделителя включительно — задание.
        assert!(mask[..sep].iter().all(|&w| w == 0.0),
                "задание не должно обучаться: {:?}", &mask[..sep]);
        assert!(mask[sep..].iter().all(|&w| w == 1.0),
                "ответ (и END) должен обучаться целиком: {:?}", &mask[sep..]);
    }

    #[test]
    fn dialog_mask_single_line_without_roles_keeps_full_mask() {
        // Последний фолбэк: одна строка без '\n' и без ролей — обучаем целиком.
        let mut tokenizer = tokenizer();
        let (tokens, mask) = tokenizer.encode_dialog("привет");
        assert_eq!(mask.len(), tokens.len() - 1);
        assert!(mask.iter().all(|&w| w == 1.0));
    }

    // ── F-08: маска декодирования не пускает служебные токены ───────

    #[test]
    fn allowed_ids_exclude_service_tokens() {
        let tokenizer = tokenizer();
        for id in [PAD, UNK, START, END, USER, ASSISTANT] {
            assert!(!tokenizer.allowed_ids.contains(&id),
                    "служебный id {} не должен быть в allowed_ids", id);
        }
        assert!(tokenizer.allowed_ids.contains(&SPACE), "SPACE должен быть разрешён");

        assert!(tokenizer.is_space_token(SPACE));
        assert!(!tokenizer.is_special_token(SPACE));
        assert!(tokenizer.is_stop_token(PAD));
        assert!(tokenizer.is_stop_token(END));
        assert!(!tokenizer.is_stop_token(SPACE));
        for id in [PAD, UNK, START, END, USER, ASSISTANT] {
            assert!(tokenizer.is_special_token(id), "id {} должен считаться служебным", id);
        }
        assert_eq!(Tokenizer::MAX_SPACE_RUN, 4);
        assert_eq!(MAX_SPACE_RUN, Tokenizer::MAX_SPACE_RUN);
        // SPACE по-прежнему декодируется в настоящий пробел.
        assert_eq!(tokenizer.decode(&[SPACE]), " ");
    }

    #[test]
    fn mask_logits_forbids_service_tokens_and_allows_space() {
        let tokenizer = tokenizer();
        let mut logits = vec![0.0f32; tokenizer.vocab_size() + 8];
        tokenizer.mask_logits(&mut logits);
        for id in [PAD, UNK, START, END, USER, ASSISTANT] {
            assert_eq!(logits[id], f32::NEG_INFINITY,
                       "логит служебного id {} должен быть -inf", id);
        }
        assert!(logits[SPACE].is_finite(), "SPACE должен остаться доступным");
    }
}
