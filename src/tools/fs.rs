use std::fs;
use std::path::{Component, Path, PathBuf};

use regex::Regex;
use serde_json::{Value, json};
use walkdir::WalkDir;

use crate::error::{Result, SynCodeError};
use crate::provider::cache::short_sha256;
use crate::provider::{BoxFuture, ToolSpec};
use crate::tools::{Tool, ToolContext};

/// Strictly resolves `rel` inside `workspace`, rejecting absolute paths,
/// parent traversal (`..`), and symlinks pointing outside the workspace root.
pub fn resolve_workspace_path(workspace: &Path, rel: &str) -> Result<PathBuf> {
    let candidate = Path::new(rel);
    if candidate.is_absolute() {
        return Err(SynCodeError::PathViolation(format!(
            "absolute path '{rel}' is forbidden; use workspace-relative paths"
        )));
    }

    let mut clean = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(SynCodeError::PathViolation(format!(
                    "path '{rel}' escapes workspace boundary"
                )));
            }
        }
    }

    let root = fs::canonicalize(workspace)?;
    let full = root.join(&clean);
    if full.exists() {
        let resolved = fs::canonicalize(&full)?;
        if !resolved.starts_with(&root) {
            return Err(SynCodeError::PathViolation(format!(
                "symlink '{rel}' resolves outside workspace"
            )));
        }
        Ok(resolved)
    } else {
        // Walk up to the nearest existing ancestor and verify it stays inside root.
        let mut cursor = full.parent();
        while let Some(dir) = cursor {
            if dir.exists() {
                let resolved_dir = fs::canonicalize(dir)?;
                if !resolved_dir.starts_with(&root) {
                    return Err(SynCodeError::PathViolation(format!(
                        "target directory for '{rel}' resolves outside workspace"
                    )));
                }
                break;
            }
            cursor = dir.parent();
        }
        Ok(full)
    }
}

fn is_ignored_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "node_modules" | "target" | ".next" | "dist" | "build" | "__pycache__" | ".venv"
    )
}

pub fn build_repo_map(workspace: &Path, max_entries: usize) -> String {
    let mut lines = Vec::new();
    for entry in WalkDir::new(workspace)
        .max_depth(5)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !(e.depth() > 0 && e.file_type().is_dir() && is_ignored_dir(&name))
        })
        .flatten()
    {
        if entry.depth() == 0 {
            continue;
        }
        if let Ok(rel) = entry.path().strip_prefix(workspace) {
            let suffix = if entry.file_type().is_dir() { "/" } else { "" };
            lines.push(format!("{}{}", rel.to_string_lossy().replace('\\', "/"), suffix));
            if lines.len() >= max_entries {
                lines.push(format!("... (capped at {max_entries} entries)"));
                break;
            }
        }
    }
    lines.join("\n")
}

pub struct RepoMapTool;
impl Tool for RepoMapTool {
    fn read_only(&self) -> bool {
        true
    }
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "repo_map".into(),
            description: "List workspace directory tree (ignoring .git, target, node_modules).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "max_entries": { "type": "integer", "default": 200 }
                }
            }),
        }
    }
    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let max = args["max_entries"].as_u64().unwrap_or(200).min(1000) as usize;
            Ok(build_repo_map(&ctx.workspace, max))
        })
    }
}

pub struct GlobFilesTool;
impl Tool for GlobFilesTool {
    fn read_only(&self) -> bool {
        true
    }
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "glob_files".into(),
            description: "Find workspace files whose path matches a regex or substring.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Regex pattern matched against relative paths" },
                    "limit": { "type": "integer", "default": 100 }
                },
                "required": ["pattern"]
            }),
        }
    }
    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let pat = args["pattern"].as_str().unwrap_or("");
            let re = Regex::new(pat).map_err(|e| SynCodeError::Tool {
                tool: "glob_files".into(),
                message: format!("invalid regex: {e}"),
            })?;
            let limit = args["limit"].as_u64().unwrap_or(100).min(500) as usize;
            let mut hits = Vec::new();
            for entry in WalkDir::new(&ctx.workspace)
                .sort_by_file_name()
                .into_iter()
                .filter_entry(|e| {
                    let name = e.file_name().to_string_lossy();
                    !(e.depth() > 0 && e.file_type().is_dir() && is_ignored_dir(&name))
                })
                .flatten()
            {
                if !entry.file_type().is_file() {
                    continue;
                }
                if let Ok(rel) = entry.path().strip_prefix(&ctx.workspace) {
                    let norm = rel.to_string_lossy().replace('\\', "/");
                    if re.is_match(&norm) {
                        hits.push(norm);
                        if hits.len() >= limit {
                            break;
                        }
                    }
                }
            }
            if hits.is_empty() {
                Ok("No files matched.".into())
            } else {
                Ok(hits.join("\n"))
            }
        })
    }
}

pub struct GrepSearchTool;
impl Tool for GrepSearchTool {
    fn read_only(&self) -> bool {
        true
    }
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "grep_search".into(),
            description: "Search workspace source files with regex and return exact file:line matches.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string" },
                    "path": { "type": "string", "description": "Optional relative subdirectory or file" },
                    "max_matches": { "type": "integer", "default": 80 }
                },
                "required": ["pattern"]
            }),
        }
    }
    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let pat = args["pattern"].as_str().unwrap_or("");
            let re = Regex::new(pat).map_err(|e| SynCodeError::Tool {
                tool: "grep_search".into(),
                message: format!("invalid regex: {e}"),
            })?;
            let max_matches = args["max_matches"].as_u64().unwrap_or(80).min(300) as usize;
            let search_root = match args["path"].as_str().filter(|s| !s.trim().is_empty()) {
                Some(rel) => resolve_workspace_path(&ctx.workspace, rel)?,
                None => ctx.workspace.clone(),
            };

            let mut out = Vec::new();
            for entry in WalkDir::new(&search_root)
                .sort_by_file_name()
                .into_iter()
                .filter_entry(|e| {
                    let name = e.file_name().to_string_lossy();
                    !(e.depth() > 0 && e.file_type().is_dir() && is_ignored_dir(&name))
                })
                .flatten()
            {
                if !entry.file_type().is_file() {
                    continue;
                }
                if entry.metadata().map(|m| m.len() > 2_000_000).unwrap_or(true) {
                    continue;
                }
                let Ok(bytes) = fs::read(entry.path()) else {
                    continue;
                };
                if bytes.contains(&0) {
                    continue;
                }
                let Ok(text) = std::str::from_utf8(&bytes) else {
                    continue;
                };
                let rel = entry
                    .path()
                    .strip_prefix(&ctx.workspace)
                    .unwrap_or(entry.path())
                    .to_string_lossy()
                    .replace('\\', "/");

                for (idx, line) in text.lines().enumerate() {
                    if re.is_match(line) {
                        let clipped: String = line.chars().take(200).collect();
                        out.push(format!("{}:{}: {}", rel, idx + 1, clipped));
                        if out.len() >= max_matches {
                            out.push(format!("... (capped at {max_matches} matches)"));
                            return Ok(out.join("\n"));
                        }
                    }
                }
            }
            if out.is_empty() {
                Ok("No matches found.".into())
            } else {
                Ok(out.join("\n"))
            }
        })
    }
}

/// Extracts declaration-shaped lines with real 1-based line numbers, sampled evenly
/// across the whole file (adopted from SWIFT V1 `reads.js` to stop blind re-read loops).
pub fn build_symbol_outline(text: &str, max_items: usize) -> Vec<(usize, String)> {
    let re = Regex::new(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:fn|struct|enum|impl|trait|mod|function|class|interface|type|def|func)\s+[A-Za-z_][A-Za-z0-9_<>:]*",
    )
    .expect("outline regex");

    let mut all = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim_end();
        if !trimmed.trim().is_empty() && re.is_match(trimmed) {
            let clipped: String = trimmed.chars().take(100).collect();
            all.push((idx + 1, clipped));
        }
    }

    if all.len() <= max_items || max_items <= 1 {
        return all;
    }

    let mut sampled = Vec::with_capacity(max_items);
    let step = (all.len() - 1) as f64 / (max_items - 1) as f64;
    let mut last_idx = usize::MAX;
    for i in 0..max_items {
        let pick = ((i as f64) * step).round() as usize;
        let pick = pick.min(all.len() - 1);
        if pick != last_idx {
            sampled.push(all[pick].clone());
            last_idx = pick;
        }
    }
    sampled
}

pub struct ReadFileRangeTool;
impl Tool for ReadFileRangeTool {
    fn read_only(&self) -> bool {
        true
    }
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read_file_range".into(),
            description: "Read an exact 1-based line range from a workspace file (including .syncode/artifacts/*). For large files, appends an evenly sampled symbol outline with line numbers and a content digest.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "start_line": { "type": "integer", "default": 1 },
                    "end_line": { "type": "integer", "default": 200 }
                },
                "required": ["path"]
            }),
        }
    }
    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let rel = args["path"].as_str().unwrap_or("");
            let path = resolve_workspace_path(&ctx.workspace, rel)?;
            let text = fs::read_to_string(&path)?;
            let digest = short_sha256(text.as_bytes());
            let lines: Vec<&str> = text.lines().collect();
            let total = lines.len();
            let start = args["start_line"].as_u64().unwrap_or(1).max(1) as usize;
            let end = args["end_line"].as_u64().unwrap_or((start + 199) as u64) as usize;
            let end = end.min(total).min(start + 399);
            if start > total {
                return Ok(format!(
                    "File {rel} has {total} lines [sha256:{digest}] (requested start_line={start})."
                ));
            }
            let mut out = format!("# {rel} (lines {start}-{end} of {total} · sha256:{digest})\n");
            for i in start..=end {
                out.push_str(&format!("{i:>5} | {}\n", lines[i - 1]));
            }
            // For large files not read in full, attach an evenly sampled whole-file symbol map.
            if (text.len() > 4000 || total > 160) && (start > 1 || end < total) {
                let outline = build_symbol_outline(&text, 24);
                if !outline.is_empty() {
                    out.push_str("\n## Symbol Outline (jump directly with read_file_range)\n");
                    for (ln, sig) in outline {
                        out.push_str(&format!("  L{ln:<5} {sig}\n"));
                    }
                }
            }
            Ok(out)
        })
    }
}

pub struct EditFileTool;
impl Tool for EditFileTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit_file".into(),
            description: "Apply an exact search-and-replace edit to a workspace file.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "target": { "type": "string" },
                    "replacement": { "type": "string" }
                },
                "required": ["path", "target", "replacement"]
            }),
        }
    }
    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let rel = args["path"].as_str().unwrap_or("");
            let target = args["target"].as_str().unwrap_or("");
            let replacement = args["replacement"].as_str().unwrap_or("");
            if target.is_empty() {
                return Err(SynCodeError::Tool {
                    tool: "edit_file".into(),
                    message: "target string cannot be empty".into(),
                });
            }
            let path = resolve_workspace_path(&ctx.workspace, rel)?;
            let current = fs::read_to_string(&path)?;
            let matches = current.matches(target).count();
            if matches == 0 {
                return Err(SynCodeError::Tool {
                    tool: "edit_file".into(),
                    message: format!("target snippet not found in '{rel}'"),
                });
            }
            if matches > 1 {
                return Err(SynCodeError::Tool {
                    tool: "edit_file".into(),
                    message: format!(
                        "target snippet matched {matches} times in '{rel}'; provide more surrounding context"
                    ),
                });
            }
            let updated = current.replacen(target, replacement, 1);
            fs::write(&path, updated)?;
            Ok(format!("Edited {rel} cleanly (1 replacement)."))
        })
    }
}

pub struct WriteFileTool;
impl Tool for WriteFileTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write_file".into(),
            description: "Create or overwrite a file inside the workspace.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"]
            }),
        }
    }
    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let rel = args["path"].as_str().unwrap_or("");
            let content = args["content"].as_str().unwrap_or("");
            let path = resolve_workspace_path(&ctx.workspace, rel)?;
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&path, content)?;
            Ok(format!("Wrote {} bytes to {rel}.", content.len()))
        })
    }
}
