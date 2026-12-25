#![allow(dead_code)]

use anyhow::{Context, Result};
use std::fs;
use std::path::Path;
use serde_json::json;
use crate::storage::DialogEntry;

pub fn init_db(db_path: &str) -> Result<()> {
    let path = Path::new(db_path);
    if !path.exists() {
        fs::write(db_path, "[]")?;
    }
    Ok(())
}

pub fn insert_dialog(
    db_path: &str,
    entry: &DialogEntry,
    session_id: &str,
) -> Result<()> {
    let content = fs::read_to_string(db_path)
        .with_context(|| format!("cannot read dialog db {db_path}"))?;
    // The file is rewritten at the end of this function, so a parse failure must
    // abort instead of starting from an empty list: `unwrap_or_default()` here
    // silently erased every stored dialog whenever the db was malformed.
    let mut dialogs: Vec<serde_json::Value> = serde_json::from_str(&content)
        .with_context(|| format!("dialog db {db_path} is not valid JSON, refusing to overwrite it"))?;
    
    let mut dialog_json = serde_json::to_value(entry)?;
    dialog_json["session_id"] = json!(session_id);
    
    dialogs.push(dialog_json);
    fs::write(db_path, serde_json::to_string_pretty(&dialogs)?)
        .with_context(|| format!("cannot write dialog db {db_path}"))?;
    
    Ok(())
}

pub fn load_recent_dialogs(db_path: &str, n: usize) -> Result<Vec<DialogEntry>> {
    let content = match fs::read_to_string(db_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("db: cannot read {db_path}: {e}; returning empty history");
            return Ok(Vec::new());
        }
    };
    let dialogs: Vec<serde_json::Value> = match serde_json::from_str(&content) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("db: {db_path} is not valid JSON ({e}); returning empty history");
            return Ok(Vec::new());
        }
    };
    let limit = n.saturating_mul(2);
    let recent = dialogs.iter().rev().take(limit).collect::<Vec<_>>();
    let mut dropped = 0usize;
    let mut result: Vec<DialogEntry> = recent.iter().rev()
        .filter_map(|v| match serde_json::from_value((*v).clone()) {
            Ok(entry) => Some(entry),
            Err(e) => {
                if dropped == 0 {
                    eprintln!("db: skipping malformed dialog record in {db_path}: {e}");
                }
                dropped += 1;
                None
            }
        })
        .collect();
    if dropped > 1 {
        eprintln!("db: skipped {dropped} malformed dialog records in {db_path}");
    }
    result.truncate(limit);
    Ok(result)
}

pub fn update_dialog_reward(
    db_path: &str,
    dialog_id: &str,
    reward: f32,
) -> Result<()> {
    // serde_json encodes a non-finite float as null, and the loader then drops the
    // whole record, so the dialog would disappear from the history.
    if !reward.is_finite() {
        anyhow::bail!("refusing to store non-finite reward ({reward}) for dialog {dialog_id}");
    }

    let content = fs::read_to_string(db_path)
        .with_context(|| format!("cannot read dialog db {db_path}"))?;
    let mut dialogs: Vec<serde_json::Value> = serde_json::from_str(&content)
        .with_context(|| format!("dialog db {db_path} is not valid JSON"))?;
    
    let mut found = false;
    for dialog in &mut dialogs {
        if dialog["id"].as_str() == Some(dialog_id) {
            dialog["reward"] = json!(reward);
            found = true;
            break;
        }
    }
    if !found {
        eprintln!("db: no dialog with id {dialog_id} in {db_path}; reward not stored");
    }
    
    fs::write(db_path, serde_json::to_string_pretty(&dialogs)?)
        .with_context(|| format!("cannot write dialog db {db_path}"))?;
    Ok(())
}
