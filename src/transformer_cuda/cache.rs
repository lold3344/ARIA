use crate::tokenizer::Tokenizer;
use anyhow::{ensure, Context, Result};
use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

// Both files start with a little-endian u64 count. Each index entry is
// (offset: u64, len: u32, file_id: u32, line_no: u32).
const HEADER_BYTES: u64 = 8;
const INDEX_BYTES: u64 = 20;

// u32 length + len u32 ids + (len - 1) f32 next-token weights.
fn record_bytes(len: u32) -> u64 {
    8 * u64::from(len)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode {
    Pretrain,
    Sft,
}

#[derive(Clone, Copy, Hash)]
struct Config {
    mode: Mode,
    max_len: usize,
    min_len: usize,
    max_seqs: Option<usize>,
}

impl Config {
    fn stride(self) -> usize {
        self.max_len / 2
    }

    fn key(self, tok: &Tokenizer, files: &[PathBuf]) -> Result<u64> {
        let mut h = DefaultHasher::new();
        "transformer-cache-v3".hash(&mut h);
        if self.mode == Mode::Sft {
            "require-dialog-pair-v1".hash(&mut h);
        }
        self.hash(&mut h);
        self.stride().hash(&mut h);
        // Hash maps by content, not their serialization order. Includes both
        // vocabulary mappings, the ordered BPE pairs and the saved merges_hash.
        let tokenizer: serde_json::Value = serde_json::from_str(&tok.to_json_string())?;
        tokenizer.hash(&mut h);
        for path in files {
            let meta =
                fs::metadata(path).with_context(|| format!("Cannot stat {}", path.display()))?;
            (path, meta.len(), meta.modified()?).hash(&mut h);
        }
        Ok(h.finish())
    }
}

/// Build or verify the pretraining cache before allocating the CUDA model.
/// Returns `(cache_path, index_path, total_sequences)`.
pub fn prepare_seq_cache(
    tokenizer: &mut Tokenizer,
    data_dir: &str,
    selected_files: &[PathBuf],
    max_len: usize,
    min_len: usize,
    max_seqs: Option<usize>,
) -> Result<(String, String, usize)> {
    let config = Config {
        mode: Mode::Pretrain,
        max_len,
        min_len,
        max_seqs,
    };
    prepare_cache(tokenizer, data_dir, selected_files, config)
}

pub(super) fn prepare_sft_cache(
    tokenizer: &mut Tokenizer,
    data_dir: &str,
    selected_files: &[PathBuf],
    max_len: usize,
    min_len: usize,
    max_seqs: Option<usize>,
) -> Result<(String, String, usize)> {
    let config = Config {
        mode: Mode::Sft,
        max_len,
        min_len,
        max_seqs,
    };
    prepare_cache(tokenizer, data_dir, selected_files, config)
}

fn prepare_cache(
    tok: &mut Tokenizer,
    data_dir: &str,
    files: &[PathBuf],
    config: Config,
) -> Result<(String, String, usize)> {
    ensure!(!files.is_empty(), "No .jsonl files selected");
    ensure!(
        config.max_len >= config.min_len.max(2) && u32::try_from(config.max_len).is_ok(),
        "Invalid sequence lengths: min={}, max={}",
        config.min_len,
        config.max_len
    );
    let key = config.key(tok, files)?;
    let cache_path = format!(
        "{data_dir}/sequences_cache_transformer_{:?}_{key:016x}.bin",
        config.mode
    );
    let index_path = format!("{cache_path}.idx");
    if let Ok(n) = validate_cache(&cache_path, &index_path, config, files.len()) {
        return Ok((cache_path, index_path, n));
    }

    // Don't truncate a mapped file or expose a partially written cache on failure.
    let tmp = format!("{cache_path}.{}.tmp", uuid::Uuid::new_v4());
    let tmp_idx = format!("{tmp}.idx");
    let result = build_seq_cache_streaming(tok, files, &tmp, &tmp_idx, config).and_then(|n| {
        fs::rename(&tmp, &cache_path)?;
        fs::rename(&tmp_idx, &index_path)?;
        Ok(n)
    });
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(&tmp_idx);
    }
    Ok((cache_path, index_path, result?))
}

pub fn list_jsonl_files(data_dir: &str) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(data_dir).with_context(|| format!("Cannot read {data_dir}"))? {
        let path = entry?.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// Index entry linking a cached sequence back to its source file and line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqSourceInfo {
    pub file_id: u32,
    pub line_no: u32,
}

enum Encoded {
    Pair(Vec<usize>, Vec<f32>),
    // No role markers: usable as prose for pretraining, not as an SFT target.
    NoRoles,
}

fn encode(tok: &Tokenizer, text: &str, mode: Mode) -> Encoded {
    if mode == Mode::Sft && !crate::tokenizer::has_dialog_pair(text) {
        return Encoded::NoRoles;
    }
    if mode == Mode::Sft || crate::tokenizer::has_dialog_roles(text) {
        let (ids, mask) = tok.encode_dialog(text);
        return Encoded::Pair(ids, mask);
    }
    let ids = tok.encode_frozen(text);
    let mask = vec![1.0; ids.len().saturating_sub(1)];
    Encoded::Pair(ids, mask)
}

fn write_sequence(
    cache: &mut impl Write,
    index: &mut impl Write,
    offset: &mut u64,
    source: SeqSourceInfo,
    ids: &[usize],
    mask: &[f32],
) -> Result<()> {
    debug_assert_eq!(ids.len(), mask.len() + 1);
    let len = u32::try_from(ids.len())?;
    index.write_all(&offset.to_le_bytes())?;
    index.write_all(&len.to_le_bytes())?;
    index.write_all(&source.file_id.to_le_bytes())?;
    index.write_all(&source.line_no.to_le_bytes())?;
    cache.write_all(&len.to_le_bytes())?;
    for &id in ids {
        cache.write_all(&u32::try_from(id)?.to_le_bytes())?;
    }
    for &weight in mask {
        cache.write_all(&weight.to_le_bytes())?;
    }
    *offset += record_bytes(len);
    Ok(())
}

fn build_seq_cache_streaming(
    tok: &mut Tokenizer,
    files: &[PathBuf],
    cache_path: &str,
    index_path: &str,
    config: Config,
) -> Result<usize> {
    let mut cache = BufWriter::new(File::create(cache_path)?);
    let mut index = BufWriter::new(File::create(index_path)?);
    cache.write_all(&0u64.to_le_bytes())?;
    index.write_all(&0u64.to_le_bytes())?;
    let mut offset = HEADER_BYTES;
    let mut count = 0;
    let cap = config.max_seqs.unwrap_or(usize::MAX);
    let min_len = config.min_len.max(2);
    let max_len = config.max_len;

    println!(
        "Building {:?} sequence cache from {} files",
        config.mode,
        files.len()
    );
    for (file_id, path) in files.iter().enumerate() {
        if count >= cap {
            break;
        }
        let file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
        let before = count;
        let mut lines = 0usize;
        let mut invalid = 0usize;
        let mut empty = 0usize;
        let mut short = 0usize;
        let mut no_targets = 0usize;
        let mut long = 0usize;
        let mut targets = 0usize;
        use rayon::prelude::*;
        let mut input = BufReader::new(file).lines();
        // Bound the working set for large articles. Collect in source order so that
        // line numbers, cap semantics and deterministic validation splits are stable.
        while count < cap {
            let mut chunk = Vec::new();
            let mut bytes = 0;
            for line in input.by_ref().take(4096) {
                let line = line?;
                bytes += line.len();
                chunk.push(line);
                if bytes >= 8 * 1024 * 1024 {
                    break;
                }
            }
            if chunk.is_empty() {
                break;
            }
            let encoded: Vec<_> = chunk
                .par_iter()
                .map(|line| {
                    let obj = serde_json::from_str::<serde_json::Value>(line.trim())?;
                    Ok::<_, serde_json::Error>(
                        obj.get("text")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .map(|text| encode(tok, text, config.mode)),
                    )
                })
                .collect();
            for record in encoded {
                lines += 1;
                let (ids, mut mask) = match record {
                    Ok(Some(Encoded::Pair(ids, mask))) => (ids, mask),
                    Ok(Some(Encoded::NoRoles)) => {
                        no_targets += 1;
                        continue;
                    }
                    Ok(None) => {
                        empty += 1;
                        continue;
                    }
                    Err(_) => {
                        invalid += 1;
                        continue;
                    }
                };
                if ids.len() < min_len {
                    short += 1;
                    continue;
                }
                ensure!(
                    mask.len() == ids.len() - 1,
                    "Invalid target mask at {}:{lines}",
                    path.display()
                );
                let Some(last) = mask.iter().rposition(|&m| m > 0.5) else {
                    no_targets += 1;
                    continue;
                };
                if ids.len() > max_len {
                    long += 1;
                }
                let source = SeqSourceInfo {
                    file_id: u32::try_from(file_id)?,
                    line_no: u32::try_from(lines)?,
                };
                // SFT keeps the latest answer plus as much preceding context as fits,
                // even when a long, unlabelled user turn follows that answer.
                let mut start = match config.mode {
                    Mode::Pretrain => 0,
                    Mode::Sft => (last + 2).saturating_sub(max_len),
                };
                loop {
                    let end = (start + max_len).min(ids.len());
                    let weights = &mask[start..end - 1];
                    let trained = weights.iter().filter(|&&m| m > 0.5).count();
                    if trained > 0 {
                        write_sequence(
                            &mut cache,
                            &mut index,
                            &mut offset,
                            source,
                            &ids[start..end],
                            weights,
                        )?;
                        count += 1;
                        targets += trained;
                        if count.is_multiple_of(100_000) {
                            println!("  cached {count} sequences...");
                        }
                    }
                    if config.mode == Mode::Sft || end == ids.len() || count == cap {
                        break;
                    }
                    start = (start + config.stride()).min(ids.len() - min_len);
                    // mask[i] predicts ids[i+1]: 128 shared tokens duplicate 127 targets.
                    mask[start..end - 1].fill(0.0);
                }
                if count == cap {
                    break;
                }
            }
        }
        let kept = lines - invalid - empty - short - no_targets;
        println!("  [{file_id}] {}: lines={lines} kept={kept} invalid={invalid} empty={empty} short={short} no_targets={no_targets} long={long} sequences={} targets={targets}",
                 path.display(), count - before);
    }
    for writer in [&mut cache, &mut index] {
        writer.rewind()?;
        writer.write_all(&(count as u64).to_le_bytes())?;
        writer.flush()?;
    }
    Ok(count)
}

fn read_count(reader: &mut impl Read) -> Result<u64> {
    let mut buf = [0; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn visit_index(
    index_path: &str,
    mut visit: impl FnMut(u64, usize, SeqSourceInfo) -> Result<()>,
) -> Result<(usize, u64)> {
    let mut reader = BufReader::new(File::open(index_path)?);
    let n = read_count(&mut reader)?;
    let size = reader.get_ref().metadata()?.len();
    ensure!(
        n.checked_mul(INDEX_BYTES) == Some(size - HEADER_BYTES),
        "Invalid index size"
    );
    let mut next = HEADER_BYTES;
    let mut entry = [0; INDEX_BYTES as usize];
    for _ in 0..n {
        reader.read_exact(&mut entry)?;
        let offset = u64::from_le_bytes(entry[..8].try_into().unwrap());
        let len = u32::from_le_bytes(entry[8..12].try_into().unwrap());
        let file_id = u32::from_le_bytes(entry[12..16].try_into().unwrap());
        let line_no = u32::from_le_bytes(entry[16..].try_into().unwrap());
        ensure!(
            offset == next && len >= 2 && line_no > 0,
            "Invalid cache index entry"
        );
        next = offset
            .checked_add(record_bytes(len))
            .context("Cache offset overflow")?;
        visit(offset, len as usize, SeqSourceInfo { file_id, line_no })?;
    }
    Ok((usize::try_from(n)?, next))
}

fn validate_cache(
    cache_path: &str,
    index_path: &str,
    config: Config,
    files: usize,
) -> Result<usize> {
    let mut cache = File::open(cache_path)?;
    let count = read_count(&mut cache)?;
    let mut last = None;
    let (n, end) = visit_index(index_path, |offset, len, source| {
        ensure!(
            (config.min_len..=config.max_len).contains(&len),
            "Wrong sequence length"
        );
        ensure!((source.file_id as usize) < files, "Unknown source file");
        last = Some((offset, len));
        Ok(())
    })?;
    ensure!(
        n as u64 == count && n <= config.max_seqs.unwrap_or(usize::MAX),
        "Wrong cache count"
    );
    ensure!(end == cache.metadata()?.len(), "Wrong cache size");
    if let Some((offset, len)) = last {
        cache.seek(SeekFrom::Start(offset))?;
        let mut bytes = [0; 4];
        cache.read_exact(&mut bytes)?;
        ensure!(
            u32::from_le_bytes(bytes) as usize == len,
            "Wrong last sequence length"
        );
    }
    Ok(n)
}

pub(super) fn load_seq_index(index_path: &str) -> Result<Vec<u64>> {
    let mut offsets = Vec::new();
    visit_index(index_path, |offset, _, _| {
        offsets.push(offset);
        Ok(())
    })?;
    Ok(offsets)
}

pub fn load_seq_sources(index_path: &str) -> Result<Vec<SeqSourceInfo>> {
    let mut sources = Vec::new();
    visit_index(index_path, |_, _, source| {
        sources.push(source);
        Ok(())
    })?;
    Ok(sources)
}

pub(super) fn read_seq_mmap(data: &[u8], offset: u64, max_len: usize) -> (Vec<usize>, Vec<f32>) {
    let Some(record) = usize::try_from(offset).ok().and_then(|off| data.get(off..)) else {
        return Default::default();
    };
    let Some(header) = record.get(..4) else {
        return Default::default();
    };
    let len = u32::from_le_bytes(header.try_into().unwrap());
    if len < 2 || len as usize > max_len || record_bytes(len) > record.len() as u64 {
        return Default::default();
    }
    let (ids, mask) = record[4..record_bytes(len) as usize].split_at(len as usize * 4);
    let ids = ids
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
        .collect();
    let mask = mask
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    (ids, mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dataset(PathBuf);

    impl Dataset {
        fn new(rows: &[&str]) -> Result<Self> {
            let path = std::env::temp_dir().join(format!("aria-cache-{}", uuid::Uuid::new_v4()));
            fs::create_dir(&path)?;
            let dir = Self(path);
            let mut file = File::create(dir.0.join("a.jsonl"))?;
            for row in rows {
                writeln!(file, "{}", serde_json::json!({ "text": row }))?;
            }
            Ok(dir)
        }

        fn path(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }

    impl Drop for Dataset {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn tokenizer() -> Tokenizer {
        let mut tok = Tokenizer::with_vocab(512);
        tok.feed_batch(&vec!["да нет".to_string(); 5]);
        tok.freeze();
        tok
    }

    #[test]
    fn roundtrip_distinct_lengths_masks_and_sources() -> Result<()> {
        let mut tok = tokenizer();
        let plain = "да\nнет";
        let dialog = "Пользователь: да\nАссистент: нет";
        let dir = Dataset::new(&["", plain])?;
        fs::write(
            dir.0.join("b.jsonl"),
            serde_json::json!({"text": dialog}).to_string(),
        )?;
        let files = list_jsonl_files(dir.path())?;
        let (path, idx, n) = prepare_seq_cache(&mut tok, dir.path(), &files, 256, 2, None)?;
        assert_eq!(n, 2);
        let data = fs::read(path)?;
        let offsets = load_seq_index(&idx)?;
        let ids = tok.encode(plain);
        let weights = vec![1.0; ids.len() - 1];
        assert_eq!(offsets, [8, 8 + 8 * ids.len() as u64]);
        assert_eq!(read_seq_mmap(&data, offsets[0], 256), (ids, weights));
        assert_eq!(
            read_seq_mmap(&data, offsets[1], 256),
            tok.encode_dialog(dialog)
        );
        assert_eq!(
            load_seq_sources(&idx)?,
            [
                SeqSourceInfo {
                    file_id: 0,
                    line_no: 2
                },
                SeqSourceInfo {
                    file_id: 1,
                    line_no: 1
                },
            ]
        );
        assert!(read_seq_mmap(&data[..data.len() - 1], offsets[1], 256)
            .0
            .is_empty());
        Ok(())
    }

    #[test]
    fn pretrain_predicts_each_target_once_including_one_token_tail() -> Result<()> {
        let mut tok = tokenizer();
        let text = "!".repeat(383);
        let dir = Dataset::new(&[&text])?;
        let files = list_jsonl_files(dir.path())?;
        let (path, idx, n) = prepare_seq_cache(&mut tok, dir.path(), &files, 256, 6, None)?;
        assert_eq!(n, 3);
        let data = fs::read(path)?;
        let ids = tok.encode(&text);
        let mut paid = vec![0.0; ids.len() - 1];
        for (i, offset) in load_seq_index(&idx)?.into_iter().enumerate() {
            let (window, mask) = read_seq_mmap(&data, offset, 256);
            let start = i * 128;
            assert_eq!(window, ids[start..(start + 256).min(ids.len())]);
            assert_eq!(mask.len(), window.len() - 1);
            for (j, weight) in mask.into_iter().enumerate() {
                paid[start + j] += weight;
            }
        }
        assert_eq!(paid, vec![1.0; ids.len() - 1]);
        let (limited, _, n) = prepare_seq_cache(&mut tok, dir.path(), &files, 256, 6, Some(2))?;
        assert_eq!(n, 2);
        assert_eq!(fs::metadata(limited)?.len(), 8 + 2 * 256 * 8);
        Ok(())
    }

    #[test]
    fn sft_preserves_answer_after_long_prompt_and_skips_unlabelled_rows() -> Result<()> {
        let mut tok = tokenizer();
        let prompt = "да ".repeat(150);
        let dialog = format!("Пользователь: {prompt}\nАссистент: нет");
        let trailing = format!("{dialog}\nПользователь: {prompt}");
        let dir = Dataset::new(&[
            &prompt,
            "Пользователь: да нет",
            "да да\nнет нет",
            "Ассистент: нет нет",
            "Ассистент: нет\nПользователь: да",
            "Пользователь:\nАссистент: нет",
            &dialog,
            &trailing,
        ])?;
        let files = list_jsonl_files(dir.path())?;
        let (path, idx, n) = prepare_sft_cache(&mut tok, dir.path(), &files, 256, 6, None)?;
        assert_eq!(n, 2);
        let data = fs::read(path)?;
        for (offset, text) in load_seq_index(&idx)?.into_iter().zip([dialog, trailing]) {
            let (ids, mask) = tok.encode_dialog(&text);
            let end = mask.iter().rposition(|&m| m == 1.0).unwrap() + 2;
            let (actual_ids, actual_mask) = read_seq_mmap(&data, offset, 256);
            assert_eq!(actual_ids, ids[end - 256..end]);
            assert_eq!(actual_mask, mask[end - 256..end - 1]);
            assert!(actual_mask.contains(&1.0));
        }
        Ok(())
    }

    #[test]
    fn invalidation_tracks_mode_limits_vocab_merges_size_and_mtime() -> Result<()> {
        let tok = tokenizer();
        let dir = Dataset::new(&["да нет"])?;
        let files = list_jsonl_files(dir.path())?;
        let cfg = Config {
            mode: Mode::Pretrain,
            max_len: 256,
            min_len: 6,
            max_seqs: None,
        };
        let key = cfg.key(&tok, &files)?;
        for other in [
            Config {
                mode: Mode::Sft,
                ..cfg
            },
            Config {
                max_len: 128,
                ..cfg
            },
            Config { min_len: 5, ..cfg },
            Config {
                max_seqs: Some(1),
                ..cfg
            },
        ] {
            assert_ne!(key, other.key(&tok, &files)?);
        }
        let json = tok.to_json_string();
        assert_eq!(key, cfg.key(&Tokenizer::from_json_string(&json)?, &files)?);
        let mut value: serde_json::Value = serde_json::from_str(&json)?;
        let a = value["word_to_id"]["а"].as_u64().unwrap();
        let d = value["word_to_id"]["д"].as_u64().unwrap();
        value["word_to_id"]["а"] = d.into();
        value["word_to_id"]["д"] = a.into();
        value["id_to_word"][a.to_string()] = "д".into();
        value["id_to_word"][d.to_string()] = "а".into();
        let remapped = Tokenizer::from_json_string(&value.to_string())?;
        assert_eq!(tok.vocab_size(), remapped.vocab_size());
        assert_ne!(key, cfg.key(&remapped, &files)?);
        let mut value: serde_json::Value = serde_json::from_str(&json)?;
        value["merges"] = serde_json::json!([["д", "а"]]);
        assert_ne!(
            key,
            cfg.key(&Tokenizer::from_json_string(&value.to_string())?, &files)?
        );

        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_600_000_000);
        let touch = || {
            File::options()
                .write(true)
                .open(&files[0])?
                .set_modified(time)
        };
        touch()?;
        let touched = cfg.key(&tok, &files)?;
        assert_ne!(key, touched);
        fs::write(&files[0], "")?;
        touch()?;
        assert_ne!(touched, cfg.key(&tok, &files)?);
        Ok(())
    }

    #[test]
    fn truncated_cache_or_corrupt_index_is_rebuilt() -> Result<()> {
        let mut tok = tokenizer();
        let dir = Dataset::new(&["да нет", "нет да"])?;
        let files = list_jsonl_files(dir.path())?;
        let mut prepare = || prepare_seq_cache(&mut tok, dir.path(), &files, 256, 2, None);
        let (path, idx, n) = prepare()?;
        assert_eq!(n, 2);
        let data = fs::read(&path)?;
        let index = fs::read(&idx)?;
        fs::write(&path, &data[..data.len() - 1])?;
        prepare()?;
        assert_eq!(fs::read(&path)?, data);
        let mut bad = index.clone();
        bad[28] ^= 4;
        fs::write(&idx, bad)?;
        prepare()?;
        assert_eq!(fs::read(&idx)?, index);
        fs::write(&idx, &index[..index.len() - 1])?;
        prepare()?;
        assert_eq!(fs::read(&idx)?, index);
        Ok(())
    }
}
