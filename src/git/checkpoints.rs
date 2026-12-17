use std::fs;
use std::path::Path;

use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::error::{Result, SynCodeError};
use crate::provider::cache::short_sha256;
use crate::tools::fs::resolve_workspace_path;

/// Per-turn automatic file checkpointing and 1-click rewind (inspired by T3 Code).
/// Captures pre-edit snapshots in `.syncode/checkpoints/` so operators can inspect
/// per-turn diffs and rewind any turn without touching Git history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileSnapshot {
    pub rel_path: String,
    pub existed_before: bool,
    pub before_content: Option<String>,
    pub after_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnCheckpoint {
    pub id: String,
    pub label: String,
    pub created_at: i64,
    pub files: Vec<FileSnapshot>,
}

pub fn checkpoints_dir(workspace: &Path) -> std::path::PathBuf {
    workspace.join(".syncode").join("checkpoints")
}

/// Captures pre-edit bytes for the given workspace-relative paths before a mutating tool runs.
pub fn capture_pre_edit(workspace: &Path, paths: &[String]) -> Vec<FileSnapshot> {
    let mut snaps = Vec::new();
    for rel in paths {
        let Ok(resolved) = resolve_workspace_path(workspace, rel) else {
            continue;
        };
        if resolved.is_file() {
            let content = fs::read_to_string(&resolved).ok();
            snaps.push(FileSnapshot {
                rel_path: rel.clone(),
                existed_before: true,
                before_content: content,
                after_content: None,
            });
        } else {
            snaps.push(FileSnapshot {
                rel_path: rel.clone(),
                existed_before: false,
                before_content: None,
                after_content: None,
            });
        }
    }
    snaps
}

/// Finalizes a checkpoint after the mutating tool finishes and persists it to disk.
pub fn commit_checkpoint(
    workspace: &Path,
    label: &str,
    mut snaps: Vec<FileSnapshot>,
) -> Result<Option<TurnCheckpoint>> {
    if snaps.is_empty() {
        return Ok(None);
    }
    for snap in &mut snaps {
        if let Ok(resolved) = resolve_workspace_path(workspace, &snap.rel_path) {
            snap.after_content = if resolved.is_file() {
                fs::read_to_string(&resolved).ok()
            } else {
                None
            };
        }
    }

    let ts = Utc::now().timestamp_millis();
    let id = format!(
        "chk_{}_{}",
        ts,
        &short_sha256(format!("{ts}:{label}").as_bytes())[..6]
    );
    let cp = TurnCheckpoint {
        id: id.clone(),
        label: label.chars().take(120).collect(),
        created_at: ts,
        files: snaps,
    };

    let dir = checkpoints_dir(workspace);
    fs::create_dir_all(&dir)?;
    fs::write(dir.join(format!("{id}.json")), serde_json::to_string_pretty(&cp)?)?;
    Ok(Some(cp))
}

pub fn list_checkpoints(workspace: &Path, limit: usize) -> Vec<TurnCheckpoint> {
    let dir = checkpoints_dir(workspace);
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    // Filenames contain millisecond timestamps (`chk_<ts>_...json`), so sorting paths
    // descending first avoids parsing old checkpoint payloads during `/api/state`.
    let mut paths: Vec<std::path::PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
        .collect();
    paths.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
    paths.truncate(limit);

    let mut list = Vec::with_capacity(paths.len());
    for p in paths {
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(mut cp) = serde_json::from_str::<TurnCheckpoint>(&raw)
        {
            // Strip bulky file bodies from list responses; View Diff & Rewind reload on demand.
            for f in &mut cp.files {
                f.before_content = None;
                f.after_content = None;
            }
            list.push(cp);
        }
    }
    list.sort_by_key(|a| std::cmp::Reverse(a.created_at));
    list
}

pub fn load_checkpoint(workspace: &Path, id: &str) -> Result<TurnCheckpoint> {
    let clean: String = id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let path = checkpoints_dir(workspace).join(format!("{clean}.json"));
    let raw = fs::read_to_string(&path).map_err(|_| {
        SynCodeError::Config(format!("checkpoint '{id}' not found"))
    })?;
    Ok(serde_json::from_str(&raw)?)
}

/// Renders a concise line-by-line per-turn diff for a checkpoint.
pub fn render_checkpoint_diff(cp: &TurnCheckpoint) -> String {
    let mut out = format!("# Checkpoint {} — {}\n", cp.id, cp.label);
    for f in &cp.files {
        out.push_str(&format!("\n--- a/{}\n+++ b/{}\n", f.rel_path, f.rel_path));
        let before = f.before_content.as_deref().unwrap_or("");
        let after = f.after_content.as_deref().unwrap_or("");
        let b_lines: Vec<&str> = before.lines().collect();
        let a_lines: Vec<&str> = after.lines().collect();
        let max_len = b_lines.len().max(a_lines.len()).min(200);
        for i in 0..max_len {
            match (b_lines.get(i), a_lines.get(i)) {
                (Some(bl), Some(al)) if bl == al => {}
                (Some(bl), Some(al)) => {
                    out.push_str(&format!("-{bl}\n+{al}\n"));
                }
                (Some(bl), None) => out.push_str(&format!("-{bl}\n")),
                (None, Some(al)) => out.push_str(&format!("+{al}\n")),
                (None, None) => {}
            }
        }
    }
    out
}

/// 1-click rewinds workspace files back to their exact pre-turn state.
pub fn rewind_checkpoint(workspace: &Path, id: &str) -> Result<Vec<String>> {
    let cp = load_checkpoint(workspace, id)?;
    let mut restored = Vec::new();
    for f in &cp.files {
        let resolved = resolve_workspace_path(workspace, &f.rel_path)?;
        if f.existed_before {
            if let Some(content) = &f.before_content {
                if let Some(parent) = resolved.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&resolved, content)?;
            }
        } else if resolved.exists() {
            let _ = fs::remove_file(&resolved);
        }
        restored.push(f.rel_path.clone());
    }
    Ok(restored)
}
