use serde_json::{Value, json};

use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};
use crate::tools::{Tool, ToolContext};

/// A single parsed JavaScript-style tool invocation (MiniMax-Code parallel batch pattern).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedJsCall {
    pub name: String,
    pub arguments: Value,
}

/// Tool schema exposed to the model when `parallel_js_tools` is enabled.
/// Execution is intercepted by `AgentSession` so calls fan out concurrently via
/// `tokio::task::JoinSet` with full dedup-cache and spill-to-file support.
pub struct ParallelJsExecTool;

impl Tool for ParallelJsExecTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "parallel_js_exec".into(),
            description: "Execute multiple independent read-only tool calls concurrently using concise JavaScript syntax, e.g. `await Promise.all([read_file_range({path: \"src/auth.rs\", start_line: 1, end_line: 80}), grep_search({pattern: \"verify\"})])`. Saves tokens and round-trips.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "script": {
                        "type": "string",
                        "description": "JavaScript Promise.all([...]) or semicolon-separated read-only tool calls"
                    }
                },
                "required": ["script"]
            }),
        }
    }

    fn execute<'a>(&'a self, _args: Value, _ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            Err(SynCodeError::Tool {
                tool: "parallel_js_exec".into(),
                message: "parallel_js_exec must be dispatched through AgentSession".into(),
            })
        })
    }
}

/// Extracts optional fenced `syncode-js` / `js-tools` blocks from assistant text
/// when a model prefers emitting raw JS parallel call blocks directly.
pub fn extract_fenced_js_batch(content: &str) -> Option<String> {
    for tag in ["```syncode-js", "```js-tools"] {
        if let Some(start) = content.find(tag) {
            let after_tag = &content[start + tag.len()..];
            let body_start = after_tag.find('\n').map(|i| i + 1).unwrap_or(0);
            let body = &after_tag[body_start..];
            if let Some(end) = body.find("```") {
                let script = body[..end].trim();
                if !script.is_empty() {
                    return Some(script.to_string());
                }
            }
        }
    }
    None
}

/// Parses JavaScript-style tool call batches:
/// - `await Promise.all([tool_a({ path: "x" }), tool_b({ pattern: "y" })])`
/// - `tool_a({ path: "x" }); tool_b({ pattern: "y" });`
pub fn parse_js_tool_calls(script: &str) -> Result<Vec<ParsedJsCall>> {
    let cleaned = strip_js_comments(script);
    let inner = unwrap_promise_all(cleaned.trim());
    let chars: Vec<char> = inner.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut calls = Vec::new();

    while i < len {
        // Skip whitespace, separators, and optional `await` / `return` keywords
        while i < len && (chars[i].is_whitespace() || matches!(chars[i], ',' | ';' | '[' | ']')) {
            i += 1;
        }
        if i >= len {
            break;
        }

        let ident_start = i;
        while i < len && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.') {
            i += 1;
        }
        let ident: String = chars[ident_start..i].iter().collect();
        if ident.is_empty() {
            return Err(SynCodeError::Tool {
                tool: "parallel_js_exec".into(),
                message: format!("unexpected token '{}' near offset {i}", chars[i]),
            });
        }
        if matches!(ident.as_str(), "await" | "return" | "const" | "let" | "var") {
            continue;
        }

        // Skip optional `tools.` namespace prefix if emitted
        let tool_name = ident
            .strip_prefix("tools.")
            .or_else(|| ident.strip_prefix("syncode."))
            .unwrap_or(&ident)
            .to_string();

        while i < len && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= len || chars[i] != '(' {
            return Err(SynCodeError::Tool {
                tool: "parallel_js_exec".into(),
                message: format!("expected '(' after tool name '{tool_name}'"),
            });
        }

        // Scan matching balanced parentheses respecting JS strings
        let arg_start = i + 1;
        let close_idx = find_matching_delim(&chars, i, '(', ')').ok_or_else(|| {
            SynCodeError::Tool {
                tool: "parallel_js_exec".into(),
                message: format!("unclosed '(' in call to '{tool_name}'"),
            }
        })?;
        let raw_arg: String = chars[arg_start..close_idx].iter().collect();
        let trimmed_arg = raw_arg.trim();
        let arguments = if trimmed_arg.is_empty() {
            json!({})
        } else {
            let strict_json = js_object_to_json(trimmed_arg)?;
            serde_json::from_str::<Value>(&strict_json).map_err(|e| SynCodeError::Tool {
                tool: "parallel_js_exec".into(),
                message: format!("invalid arguments for '{tool_name}': {e}"),
            })?
        };

        calls.push(ParsedJsCall {
            name: tool_name,
            arguments,
        });
        i = close_idx + 1;
    }

    if calls.is_empty() {
        return Err(SynCodeError::Tool {
            tool: "parallel_js_exec".into(),
            message: "no tool calls parsed from script".into(),
        });
    }
    Ok(calls)
}

fn unwrap_promise_all(src: &str) -> &str {
    let s = src.trim().trim_end_matches(';').trim();
    let s = s.strip_prefix("await").map(str::trim).unwrap_or(s);
    if let Some(rest) = s.strip_prefix("Promise.all") {
        let rest = rest.trim();
        if let Some(after_open) = rest.strip_prefix('(')
            && let Some(inner) = after_open.strip_suffix(')')
        {
            let inner = inner.trim();
            if let Some(arr_open) = inner.strip_prefix('[')
                && let Some(arr_inner) = arr_open.strip_suffix(']')
            {
                return arr_inner.trim();
            }
            return inner;
        }
    }
    s
}

fn strip_js_comments(src: &str) -> String {
    let chars: Vec<char> = src.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut quote: Option<char> = None;

    while i < len {
        let c = chars[i];
        if let Some(q) = quote {
            out.push(c);
            if c == '\\' && i + 1 < len {
                i += 1;
                out.push(chars[i]);
            } else if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if matches!(c, '"' | '\'' | '`') {
            quote = Some(c);
            out.push(c);
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < len && chars[i + 1] == '/' {
            while i < len && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < len && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < len && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

fn find_matching_delim(chars: &[char], open_idx: usize, open: char, close: char) -> Option<usize> {
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut i = open_idx;
    while i < chars.len() {
        let c = chars[i];
        if let Some(q) = quote {
            if c == '\\' && i + 1 < chars.len() {
                i += 2;
                continue;
            }
            if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if matches!(c, '"' | '\'' | '`') {
            quote = Some(c);
        } else if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Converts a relaxed JS object/array literal (unquoted keys, single-quoted or backtick strings,
/// trailing commas) into strict RFC 8259 JSON.
pub fn js_object_to_json(input: &str) -> Result<String> {
    let chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(input.len() + 32);
    let mut i = 0usize;

    while i < len {
        let c = chars[i];
        if c == '"' {
            out.push('"');
            i += 1;
            while i < len {
                let sc = chars[i];
                out.push(sc);
                if sc == '\\' && i + 1 < len {
                    i += 1;
                    out.push(chars[i]);
                } else if sc == '"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if c == '\'' || c == '`' {
            let delim = c;
            out.push('"');
            i += 1;
            while i < len {
                let sc = chars[i];
                if sc == '\\' && i + 1 < len {
                    let next = chars[i + 1];
                    if next == '\'' || next == '`' {
                        out.push(next);
                    } else {
                        out.push('\\');
                        out.push(next);
                    }
                    i += 2;
                    continue;
                }
                if sc == delim {
                    i += 1;
                    break;
                }
                match sc {
                    '"' => out.push_str("\\\""),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    _ => out.push(sc),
                }
                i += 1;
            }
            out.push('"');
            continue;
        }

        // Remove trailing comma before `}` or `]`
        if c == ',' {
            let mut look = i + 1;
            while look < len && chars[look].is_whitespace() {
                look += 1;
            }
            if look < len && (chars[look] == '}' || chars[look] == ']') {
                i += 1;
                continue;
            }
            out.push(',');
            i += 1;
            continue;
        }

        // Quote bare JS object keys like `start_line: 1`
        if c.is_ascii_alphabetic() || c == '_' || c == '$' {
            let start = i;
            while i < len
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '$')
            {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            let mut look = i;
            while look < len && chars[look].is_whitespace() {
                look += 1;
            }
            if look < len && chars[look] == ':' {
                out.push('"');
                out.push_str(&ident);
                out.push('"');
            } else {
                out.push_str(&ident);
            }
            continue;
        }

        out.push(c);
        i += 1;
    }

    Ok(out)
}
