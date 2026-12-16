use std::fs;
use std::path::Path;
use std::process::Command;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::Result;

/// Deterministic lifecycle hooks inspired by Claude Code & Artex `guard.go`.
/// Stored in `.syncode/hooks.json` so operators enforce rules without relying on LLM memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookRule {
    pub name: String,
    /// `"pre_tool"` or `"post_tool"`
    pub event: String,
    /// Regex matched against tool name (e.g. `^run_command$`, `edit_file|apply_patch`)
    pub tool_pattern: String,
    /// Optional regex matched against canonicalized JSON tool arguments
    #[serde(default)]
    pub arg_pattern: Option<String>,
    /// `"allow"`, `"deny"`, `"ask"`, or `"run_command"` (post_tool only)
    pub action: String,
    /// Optional command to run on post_tool (e.g. `cargo fmt --check`)
    #[serde(default)]
    pub command: Option<String>,
    /// Human-readable reason shown on deny/ask
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookDecision {
    Allow,
    Ask { rule: String, message: String },
    Deny { rule: String, message: String },
}

pub fn builtin_guard_rules() -> Vec<HookRule> {
    vec![
        HookRule {
            name: "block-catastrophic-rm".into(),
            event: "pre_tool".into(),
            tool_pattern: "^run_command$".into(),
            arg_pattern: Some(r#"(?i)\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(?:/|~|\*)(?:\s|"|'|$)|\bformat\s+[a-z]:"#.into()),
            action: "deny".into(),
            command: None,
            message: Some("Blocked destructive filesystem wipe command by built-in safety hook.".into()),
            enabled: true,
        },
        HookRule {
            name: "ask-force-git-push".into(),
            event: "pre_tool".into(),
            tool_pattern: "^run_command$".into(),
            arg_pattern: Some(r"(?i)\bgit\s+push\b.*--force|\bgit\s+reset\s+--hard\b".into()),
            action: "ask".into(),
            command: None,
            message: Some("Destructive Git history command escalated for operator review.".into()),
            enabled: true,
        },
    ]
}

pub fn load_hook_rules(path: &Path) -> Vec<HookRule> {
    let mut rules = builtin_guard_rules();
    if let Ok(raw) = fs::read_to_string(path)
        && let Ok(user_rules) = serde_json::from_str::<Vec<HookRule>>(&raw)
    {
        rules.extend(user_rules);
    }
    rules
}

pub fn save_user_hook_rules(path: &Path, rules: &[HookRule]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, serde_json::to_string_pretty(rules)?)?;
    Ok(())
}

pub fn evaluate_pre_tool_hooks(rules: &[HookRule], tool_name: &str, args: &Value) -> HookDecision {
    let args_str = serde_json::to_string(args).unwrap_or_default();
    for rule in rules {
        if !rule.enabled || rule.event != "pre_tool" {
            continue;
        }
        let Ok(tool_re) = Regex::new(&rule.tool_pattern) else {
            continue;
        };
        if !tool_re.is_match(tool_name) {
            continue;
        }
        if let Some(pat) = &rule.arg_pattern {
            let Ok(arg_re) = Regex::new(pat) else {
                continue;
            };
            if !arg_re.is_match(&args_str) {
                continue;
            }
        }
        let msg = rule
            .message
            .clone()
            .unwrap_or_else(|| format!("Matched hook rule '{}'", rule.name));
        match rule.action.as_str() {
            "deny" => {
                return HookDecision::Deny {
                    rule: rule.name.clone(),
                    message: msg,
                };
            }
            "ask" => {
                return HookDecision::Ask {
                    rule: rule.name.clone(),
                    message: msg,
                };
            }
            "allow" => return HookDecision::Allow,
            _ => {}
        }
    }
    HookDecision::Allow
}

/// Runs matching deterministic `post_tool` command hooks (e.g. auto-format/lint after file edits)
/// and returns compact notes to append to the tool result.
pub fn run_post_tool_hooks(
    rules: &[HookRule],
    workspace: &Path,
    tool_name: &str,
    args: &Value,
) -> Option<String> {
    let args_str = serde_json::to_string(args).unwrap_or_default();
    let mut notes = Vec::new();
    for rule in rules {
        if !rule.enabled || rule.event != "post_tool" || rule.action != "run_command" {
            continue;
        }
        let Some(cmd) = rule.command.as_deref().filter(|c| !c.trim().is_empty()) else {
            continue;
        };
        let Ok(tool_re) = Regex::new(&rule.tool_pattern) else {
            continue;
        };
        if !tool_re.is_match(tool_name) {
            continue;
        }
        if let Some(pat) = &rule.arg_pattern {
            let Ok(arg_re) = Regex::new(pat) else {
                continue;
            };
            if !arg_re.is_match(&args_str) {
                continue;
            }
        }

        let out = if cfg!(windows) {
            Command::new("powershell")
                .args(["-NoProfile", "-Command", cmd])
                .current_dir(workspace)
                .output()
        } else {
            Command::new("sh")
                .args(["-c", cmd])
                .current_dir(workspace)
                .output()
        };

        if let Ok(o) = out {
            let status = if o.status.success() { "ok" } else { "failed" };
            let snippet = String::from_utf8_lossy(&o.stdout)
                .chars()
                .take(240)
                .collect::<String>();
            notes.push(format!("[post-hook:{} -> {status}] {}", rule.name, snippet.trim()));
        }
    }
    if notes.is_empty() {
        None
    } else {
        Some(notes.join("\n"))
    }
}
