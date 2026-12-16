use std::fs;
use std::path::Path;

use serde_json::{Value, json};

use crate::error::Result;
use crate::provider::cache::{CHARS_PER_TOKEN, short_sha256};
use crate::provider::{ChatMessage, Role, ToolCall};

/// Summary of bytes/tokens saved by SynCode's MiniMax-inspired context diet.
#[derive(Debug, Clone, Default)]
pub struct TokenDietStats {
    pub original_chars: usize,
    pub projected_chars: usize,
    pub pruned_tool_args: usize,
    pub trimmed_tool_outputs: usize,
    pub omitted_old_turns: usize,
}

impl TokenDietStats {
    pub fn estimated_tokens_saved(&self) -> usize {
        self.original_chars.saturating_sub(self.projected_chars) / CHARS_PER_TOKEN
    }
}

/// Strips bulky tool-call input arguments right when committing an assistant
/// tool-call turn into the model's context memory so ONLY compact tool outputs
/// occupy context budget while keeping the prefix strictly append-only (byte-identical cache!).
pub fn diet_tool_calls_for_context(calls: &[ToolCall]) -> (Vec<ToolCall>, usize) {
    let mut saved_chars = 0usize;
    let slim: Vec<ToolCall> = calls
        .iter()
        .map(|tc| {
            let raw = serde_json::to_string(&tc.arguments).unwrap_or_default();
            if raw.len() <= 96 {
                tc.clone()
            } else {
                let compact_args = summarize_args_compact(&tc.arguments, raw.len());
                let new_len = serde_json::to_string(&compact_args)
                    .map(|s| s.len())
                    .unwrap_or(16);
                saved_chars += raw.len().saturating_sub(new_len);
                ToolCall {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    arguments: compact_args,
                }
            }
        })
        .collect();
    (slim, saved_chars)
}

fn summarize_args_compact(args: &Value, raw_len: usize) -> Value {
    if let Some(obj) = args.as_object() {
        // Preserve tiny locator hint (path/url/finding_id/pattern) when short, drop large payloads.
        for key in ["path", "url", "finding_id", "pattern", "title"] {
            if let Some(val) = obj.get(key).and_then(Value::as_str) {
                let clipped: String = val.chars().take(48).collect();
                return json!({ key: clipped, "_omitted_bytes": raw_len });
            }
        }
    }
    json!({ "_omitted_bytes": raw_len })
}

/// Projects a full conversation transcript into a token-efficient model context:
/// 1. Keeps at most `max_window_messages` recent messages (never dumping full chat history into model context).
/// 2. Outside the recent `hot_tail` messages, strips verbose tool arguments and compresses
///    aged tool outputs to compact head+artifact summaries while preserving valid tool_call/tool pairing.
pub fn project_model_context(
    full_history: &[ChatMessage],
    max_window_messages: usize,
    hot_tail: usize,
) -> (Vec<ChatMessage>, TokenDietStats) {
    let mut stats = TokenDietStats {
        original_chars: full_history.iter().map(ChatMessage::estimated_chars).sum(),
        ..Default::default()
    };

    // Determine safe start index within rolling window that never starts on Role::Tool.
    let mut start = full_history.len().saturating_sub(max_window_messages);
    while start < full_history.len() && full_history[start].role == Role::Tool {
        start += 1;
    }
    stats.omitted_old_turns = start;

    let slice = &full_history[start..];
    let hot_boundary = slice.len().saturating_sub(hot_tail);
    let mut projected = Vec::with_capacity(slice.len());

    for (idx, msg) in slice.iter().enumerate() {
        if idx >= hot_boundary {
            projected.push(msg.clone());
            continue;
        }
        match msg.role {
            Role::Assistant if !msg.tool_calls.is_empty() => {
                let (slim_calls, saved) = diet_tool_calls_for_context(&msg.tool_calls);
                if saved > 0 {
                    stats.pruned_tool_args += slim_calls.len();
                }
                let brief_text: String = msg.content.chars().take(160).collect();
                projected.push(ChatMessage::assistant(brief_text, slim_calls));
            }
            Role::Tool if msg.content.len() > 420 => {
                stats.trimmed_tool_outputs += 1;
                let head: String = msg.content.chars().take(240).collect();
                let tail: String = msg
                    .content
                    .chars()
                    .rev()
                    .take(100)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                let compact = format!(
                    "{head}\n... [aged tool output trimmed from {} bytes] ...\n{tail}",
                    msg.content.len()
                );
                projected.push(ChatMessage::tool_result(
                    msg.tool_call_id.clone().unwrap_or_default(),
                    msg.name.clone().unwrap_or_default(),
                    compact,
                ));
            }
            _ => projected.push(msg.clone()),
        }
    }

    stats.projected_chars = projected.iter().map(ChatMessage::estimated_chars).sum();
    (projected, stats)
}

/// Spills oversized tool outputs to `.syncode/artifacts/<hash>.txt` and returns
/// a compact head+tail excerpt with exact line count so long sessions never
/// blow out their prompt budget.
pub fn spill_if_large(
    artifacts_dir: &Path,
    tool_name: &str,
    raw: &str,
    threshold_bytes: usize,
) -> Result<(String, Option<String>)> {
    if raw.len() <= threshold_bytes {
        return Ok((raw.to_string(), None));
    }

    fs::create_dir_all(artifacts_dir)?;
    let digest = short_sha256(raw.as_bytes());
    let safe_tool: String = tool_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let filename = format!("{safe_tool}-{digest}.txt");
    let full_path = artifacts_dir.join(&filename);
    fs::write(&full_path, raw)?;

    let lines: Vec<&str> = raw.lines().collect();
    let total_lines = lines.len();
    let head_count = 32.min(total_lines);
    let tail_count = 16.min(total_lines.saturating_sub(head_count));

    let mut preview = String::with_capacity(2048);
    for line in &lines[..head_count] {
        preview.push_str(line);
        preview.push('\n');
    }
    if total_lines > head_count + tail_count {
        preview.push_str(&format!(
            "\n... [{} omitted lines — full output ({} bytes, {} lines) saved to .syncode/artifacts/{}. Use read_file_range to inspect specific lines.] ...\n\n",
            total_lines - head_count - tail_count,
            raw.len(),
            total_lines,
            filename
        ));
    }
    if tail_count > 0 {
        for line in &lines[total_lines - tail_count..] {
            preview.push_str(line);
            preview.push('\n');
        }
    }

    Ok((preview, Some(format!(".syncode/artifacts/{filename}"))))
}

/// Compacts the oldest half of conversation history into a concise factual
/// carry-over summary while strictly preserving `assistant(tool_calls)` + `tool`
/// message pairings.
pub fn compact_history(history: &mut Vec<ChatMessage>) -> Option<String> {
    if history.len() < 8 {
        return None;
    }

    // Find a safe split point roughly halfway through history that never splits
    // a tool-call group or leaves an orphaned Role::Tool message at index 0.
    let target = history.len() / 2;
    let mut split = target;
    while split < history.len() && history[split].role == Role::Tool {
        split += 1;
    }
    if split >= history.len().saturating_sub(2) {
        return None;
    }

    let dropped: Vec<ChatMessage> = history.drain(..split).collect();
    let mut summary = String::from("Compacted earlier turns (automatic runtime carry-over):\n");
    for msg in &dropped {
        let prefix = match msg.role {
            Role::User => "USER",
            Role::Assistant => "ASSISTANT",
            Role::Tool => "TOOL",
        };
        let snippet: String = msg
            .content
            .lines()
            .next()
            .unwrap_or("")
            .chars()
            .take(140)
            .collect();
        if !snippet.is_empty() {
            summary.push_str(&format!("- [{prefix}] {snippet}\n"));
        } else if !msg.tool_calls.is_empty() {
            let names: Vec<&str> = msg.tool_calls.iter().map(|c| c.name.as_str()).collect();
            summary.push_str(&format!("- [ASSISTANT] called: {}\n", names.join(", ")));
        }
    }

    // Also trim aged verbose tool outputs remaining before the last 4 messages
    let (dieted, _) = project_model_context(history, 24, 4);
    *history = dieted;

    Some(summary)
}
