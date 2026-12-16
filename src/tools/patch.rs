use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::{Value, json};

use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};
use crate::tools::fs::resolve_workspace_path;
use crate::tools::{Tool, ToolContext};

/// Codex-style multi-file structured patch operation (`*** Begin Patch` ... `*** End Patch`).
#[derive(Debug, Clone)]
enum FileOp {
    Add { path: String, content: String },
    Delete { path: String },
    Update { path: String, hunks: Vec<PatchHunk> },
}

#[derive(Debug, Clone)]
struct PatchHunk {
    old_lines: Vec<String>,
    new_lines: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PatchSummary {
    pub added: Vec<String>,
    pub updated: Vec<String>,
    pub deleted: Vec<String>,
}

impl PatchSummary {
    pub fn touched_paths(&self) -> Vec<String> {
        let mut all = Vec::new();
        all.extend(self.added.iter().cloned());
        all.extend(self.updated.iter().cloned());
        all.extend(self.deleted.iter().cloned());
        all
    }
}

/// Parses and atomically applies a Codex-compatible multi-file patch.
/// All workspace paths and hunk matches are validated in-memory BEFORE any file is written.
pub fn apply_codex_patch(workspace: &Path, raw_patch: &str) -> Result<PatchSummary> {
    let ops = parse_codex_patch(raw_patch)?;
    if ops.is_empty() {
        return Err(SynCodeError::Tool {
            tool: "apply_patch".into(),
            message: "patch contained no file operations".into(),
        });
    }

    // Preflight: validate every path and compute final contents in memory first.
    let mut staged_writes: BTreeMap<String, (std::path::PathBuf, Option<String>)> = BTreeMap::new();
    let mut summary = PatchSummary {
        added: Vec::new(),
        updated: Vec::new(),
        deleted: Vec::new(),
    };

    for op in ops {
        match op {
            FileOp::Add { path, content } => {
                let resolved = resolve_workspace_path(workspace, &path)?;
                staged_writes.insert(path.clone(), (resolved, Some(content)));
                summary.added.push(path);
            }
            FileOp::Delete { path } => {
                let resolved = resolve_workspace_path(workspace, &path)?;
                if !resolved.exists() {
                    return Err(SynCodeError::Tool {
                        tool: "apply_patch".into(),
                        message: format!("cannot delete '{path}': file does not exist"),
                    });
                }
                staged_writes.insert(path.clone(), (resolved, None));
                summary.deleted.push(path);
            }
            FileOp::Update { path, hunks } => {
                let resolved = resolve_workspace_path(workspace, &path)?;
                let original = if let Some((_, Some(prev))) = staged_writes.get(&path) {
                    prev.clone()
                } else {
                    fs::read_to_string(&resolved).map_err(|e| SynCodeError::Tool {
                        tool: "apply_patch".into(),
                        message: format!("cannot read '{path}': {e}"),
                    })?
                };
                let patched = apply_hunks(&path, &original, &hunks)?;
                staged_writes.insert(path.clone(), (resolved, Some(patched)));
                summary.updated.push(path);
            }
        }
    }

    // Commit staged writes/deletes after 100% preflight validation succeeded.
    for (_, (resolved, maybe_content)) in staged_writes {
        match maybe_content {
            Some(content) => {
                if let Some(parent) = resolved.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&resolved, content)?;
            }
            None => {
                if resolved.exists() {
                    fs::remove_file(&resolved)?;
                }
            }
        }
    }

    Ok(summary)
}

fn parse_codex_patch(raw: &str) -> Result<Vec<FileOp>> {
    let lines: Vec<&str> = raw.lines().collect();
    let mut i = 0usize;
    let mut ops = Vec::new();

    // Advance past optional prose or `*** Begin Patch`
    while i < lines.len() && lines[i].trim() != "*** Begin Patch" {
        if lines[i].starts_with("*** Add File:")
            || lines[i].starts_with("*** Update File:")
            || lines[i].starts_with("*** Delete File:")
        {
            break;
        }
        i += 1;
    }
    if i < lines.len() && lines[i].trim() == "*** Begin Patch" {
        i += 1;
    }

    while i < lines.len() {
        let line = lines[i].trim_end_matches('\r');
        if line.trim() == "*** End Patch" {
            break;
        }
        if let Some(path) = line.strip_prefix("*** Add File:") {
            let path = path.trim().to_string();
            i += 1;
            let mut body = Vec::new();
            while i < lines.len() && !lines[i].starts_with("*** ") {
                let l = lines[i].trim_end_matches('\r');
                let stripped = l.strip_prefix('+').unwrap_or(l);
                body.push(stripped.to_string());
                i += 1;
            }
            let mut content = body.join("\n");
            if !content.is_empty() {
                content.push('\n');
            }
            ops.push(FileOp::Add { path, content });
        } else if let Some(path) = line.strip_prefix("*** Delete File:") {
            ops.push(FileOp::Delete {
                path: path.trim().to_string(),
            });
            i += 1;
        } else if let Some(path) = line.strip_prefix("*** Update File:") {
            let path = path.trim().to_string();
            i += 1;
            let mut hunks = Vec::new();
            let mut cur_old = Vec::new();
            let mut cur_new = Vec::new();
            let mut in_hunk = false;

            while i < lines.len() && !lines[i].starts_with("*** ") {
                let l = lines[i].trim_end_matches('\r');
                if l.starts_with("@@") {
                    if in_hunk && (!cur_old.is_empty() || !cur_new.is_empty()) {
                        hunks.push(PatchHunk {
                            old_lines: std::mem::take(&mut cur_old),
                            new_lines: std::mem::take(&mut cur_new),
                        });
                    }
                    in_hunk = true;
                } else if let Some(rest) = l.strip_prefix(' ') {
                    in_hunk = true;
                    cur_old.push(rest.to_string());
                    cur_new.push(rest.to_string());
                } else if let Some(rest) = l.strip_prefix('-') {
                    in_hunk = true;
                    cur_old.push(rest.to_string());
                } else if let Some(rest) = l.strip_prefix('+') {
                    in_hunk = true;
                    cur_new.push(rest.to_string());
                }
                i += 1;
            }
            if in_hunk && (!cur_old.is_empty() || !cur_new.is_empty()) {
                hunks.push(PatchHunk {
                    old_lines: cur_old,
                    new_lines: cur_new,
                });
            }
            if hunks.is_empty() {
                return Err(SynCodeError::Tool {
                    tool: "apply_patch".into(),
                    message: format!("Update File '{path}' has no diff hunks"),
                });
            }
            ops.push(FileOp::Update { path, hunks });
        } else {
            i += 1;
        }
    }

    Ok(ops)
}

fn apply_hunks(path: &str, original: &str, hunks: &[PatchHunk]) -> Result<String> {
    let had_trailing_nl = original.ends_with('\n');
    let mut lines: Vec<String> = original.lines().map(ToString::to_string).collect();
    let mut search_from = 0usize;

    for (h_idx, hunk) in hunks.iter().enumerate() {
        if hunk.old_lines.is_empty() {
            lines.extend(hunk.new_lines.iter().cloned());
            continue;
        }
        let pos = find_subslice(&lines, &hunk.old_lines, search_from)
            .or_else(|| find_subslice(&lines, &hunk.old_lines, 0))
            .ok_or_else(|| SynCodeError::Tool {
                tool: "apply_patch".into(),
                message: format!(
                    "hunk #{} failed to match in '{}' (first line: {:?})",
                    h_idx + 1,
                    path,
                    hunk.old_lines.first().map(String::as_str).unwrap_or("")
                ),
            })?;
        let end = pos + hunk.old_lines.len();
        lines.splice(pos..end, hunk.new_lines.iter().cloned());
        search_from = pos + hunk.new_lines.len();
    }

    let mut joined = lines.join("\n");
    if had_trailing_nl || !joined.is_empty() {
        joined.push('\n');
    }
    Ok(joined)
}

fn find_subslice(haystack: &[String], needle: &[String], start: usize) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() || start > haystack.len() {
        return None;
    }
    for i in start..=haystack.len() - needle.len() {
        if haystack[i..i + needle.len()] == *needle {
            return Some(i);
        }
    }
    None
}

/// Multi-file atomic patch tool inspired by OpenAI Codex CLI (`codex-apply-patch`).
pub struct ApplyPatchTool;

impl Tool for ApplyPatchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "apply_patch".into(),
            description: "Atomically add, update, or delete multiple workspace files in one turn using Codex patch syntax (`*** Begin Patch`, `*** Update File: path`, `@@`, ` ` context, `-` remove, `+` add, `*** End Patch`). All hunks validate in memory before any write.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "string",
                        "description": "Structured patch wrapped in *** Begin Patch / *** End Patch"
                    }
                },
                "required": ["patch"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let patch = args["patch"].as_str().unwrap_or("");
            let summary = apply_codex_patch(&ctx.workspace, patch)?;
            Ok(format!(
                "Applied patch atomically (added: {}, updated: {}, deleted: {}). Files: {}",
                summary.added.len(),
                summary.updated.len(),
                summary.deleted.len(),
                summary.touched_paths().join(", ")
            ))
        })
    }
}
