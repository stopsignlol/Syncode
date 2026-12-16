use std::time::Duration;

use serde_json::{Value, json};
use tokio::process::Command;

use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};
use crate::tools::{Tool, ToolContext};

pub struct RunCommandTool;

impl Tool for RunCommandTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "run_command".into(),
            description: "Run a non-interactive shell command inside the workspace with a strict timeout (use for cargo test, npm test, pytest, go test, etc.).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "timeout_secs": { "type": "integer", "default": 60 }
                },
                "required": ["command"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let command = args["command"].as_str().unwrap_or("").trim().to_string();
            if command.is_empty() {
                return Err(SynCodeError::Tool {
                    tool: "run_command".into(),
                    message: "command cannot be empty".into(),
                });
            }
            let timeout = Duration::from_secs(args["timeout_secs"].as_u64().unwrap_or(60).clamp(5, 300));

            #[cfg(windows)]
            let mut cmd = {
                let mut c = Command::new("powershell");
                c.args(["-NoProfile", "-NonInteractive", "-Command", &command]);
                c
            };
            #[cfg(not(windows))]
            let mut cmd = {
                let mut c = Command::new("sh");
                c.args(["-c", &command]);
                c
            };

            cmd.current_dir(&ctx.workspace)
                .env("GIT_TERMINAL_PROMPT", "0")
                .env("CI", "1");

            let output = tokio::time::timeout(timeout, cmd.output())
                .await
                .map_err(|_| SynCodeError::Tool {
                    tool: "run_command".into(),
                    message: format!("command timed out after {}s", timeout.as_secs()),
                })??;

            let code = output.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let mut merged = format!("exit_code: {code}\n");
            if !stdout.is_empty() {
                merged.push_str("--- stdout ---\n");
                merged.push_str(&stdout);
                if !stdout.ends_with('\n') {
                    merged.push('\n');
                }
            }
            if !stderr.is_empty() {
                merged.push_str("--- stderr ---\n");
                merged.push_str(&stderr);
            }
            Ok(merged)
        })
    }
}
