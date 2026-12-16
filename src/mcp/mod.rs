use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::time::timeout;

use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};
use crate::tools::{Tool, ToolContext, ToolRegistry};

/// Configuration for a single external MCP (Model Context Protocol) stdio plugin server.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

fn default_enabled() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpLoadReport {
    pub server: String,
    pub loaded_tools: Vec<String>,
    pub error: Option<String>,
}

pub fn load_plugin_configs(path: &Path) -> Result<Vec<McpServerConfig>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(path)?;
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let list: Vec<McpServerConfig> = serde_json::from_str(&raw)?;
    Ok(list)
}

pub fn save_plugin_configs(path: &Path, configs: &[McpServerConfig]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let body = serde_json::to_string_pretty(configs)?;
    fs::write(path, body)?;
    Ok(())
}

pub fn upsert_plugin_config(path: &Path, cfg: McpServerConfig) -> Result<Vec<McpServerConfig>> {
    let mut list = load_plugin_configs(path)?;
    if let Some(existing) = list
        .iter_mut()
        .find(|item| item.name.eq_ignore_ascii_case(&cfg.name))
    {
        *existing = cfg;
    } else {
        list.push(cfg);
    }
    list.sort_by(|a, b| a.name.cmp(&b.name));
    save_plugin_configs(path, &list)?;
    Ok(list)
}

pub fn remove_plugin_config(path: &Path, name: &str) -> Result<bool> {
    let mut list = load_plugin_configs(path)?;
    let before = list.len();
    list.retain(|item| !item.name.eq_ignore_ascii_case(name));
    if list.len() != before {
        save_plugin_configs(path, &list)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

fn sanitize_ident(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "tool".into()
    } else {
        trimmed.into()
    }
}

/// Runs a short-lived MCP stdio JSON-RPC 2.0 session:
/// `initialize` -> `notifications/initialized` -> `method(params)`.
async fn mcp_stdio_rpc(
    cfg: &McpServerConfig,
    method: &str,
    params: Value,
    timeout_secs: u64,
) -> Result<Value> {
    let mut cmd = Command::new(&cfg.command);
    cmd.args(&cfg.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    for (k, v) in &cfg.env {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn().map_err(|e| SynCodeError::Tool {
        tool: format!("mcp:{}", cfg.name),
        message: format!("failed to launch '{}': {e}", cfg.command),
    })?;

    let mut stdin = child.stdin.take().ok_or_else(|| SynCodeError::Tool {
        tool: format!("mcp:{}", cfg.name),
        message: "failed to capture plugin stdin".into(),
    })?;
    let stdout = child.stdout.take().ok_or_else(|| SynCodeError::Tool {
        tool: format!("mcp:{}", cfg.name),
        message: "failed to capture plugin stdout".into(),
    })?;
    let mut reader = BufReader::new(stdout).lines();

    let fut = async {
        // 1. initialize
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "SynCode",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        });
        write_json_line(&mut stdin, &init_req).await?;
        let _init_resp = read_response_for_id(&mut reader, 1).await?;

        // 2. notifications/initialized
        let notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        });
        write_json_line(&mut stdin, &notif).await?;

        // 3. target request
        let call_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": method,
            "params": params
        });
        write_json_line(&mut stdin, &call_req).await?;
        let resp = read_response_for_id(&mut reader, 2).await?;
        Ok::<Value, SynCodeError>(resp)
    };

    let result = match timeout(Duration::from_secs(timeout_secs), fut).await {
        Ok(res) => res,
        Err(_) => Err(SynCodeError::Tool {
            tool: format!("mcp:{}", cfg.name),
            message: format!("MCP server '{}' timed out after {timeout_secs}s", cfg.name),
        }),
    };

    let _ = child.kill().await;
    result
}

async fn write_json_line(stdin: &mut tokio::process::ChildStdin, val: &Value) -> Result<()> {
    let mut line = serde_json::to_string(val)?;
    line.push('\n');
    stdin.write_all(line.as_bytes()).await?;
    stdin.flush().await?;
    Ok(())
}

async fn read_response_for_id(
    reader: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    expected_id: i64,
) -> Result<Value> {
    while let Some(line) = reader.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if val.get("id").and_then(Value::as_i64) == Some(expected_id) {
            if let Some(err) = val.get("error") {
                return Err(SynCodeError::Tool {
                    tool: "mcp".into(),
                    message: err["message"]
                        .as_str()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| err.to_string()),
                });
            }
            return Ok(val.get("result").cloned().unwrap_or(Value::Null));
        }
    }
    Err(SynCodeError::Tool {
        tool: "mcp".into(),
        message: "MCP server closed stdout before returning JSON-RPC response".into(),
    })
}

/// Wraps a discovered MCP tool so it integrates natively into SynCode's `ToolRegistry`.
pub struct McpToolAdapter {
    server: Arc<McpServerConfig>,
    remote_name: String,
    qualified_name: String,
    description: String,
    parameters: Value,
}

impl Tool for McpToolAdapter {
    fn read_only(&self) -> bool {
        false
    }

    fn requires_approval(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.qualified_name.clone(),
            description: format!("[MCP:{}] {}", self.server.name, self.description),
            parameters: self.parameters.clone(),
        }
    }

    fn execute<'a>(&'a self, args: Value, _ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let result = mcp_stdio_rpc(
                &self.server,
                "tools/call",
                json!({
                    "name": self.remote_name,
                    "arguments": args
                }),
                30,
            )
            .await?;

            if let Some(items) = result["content"].as_array() {
                let mut parts = Vec::new();
                for item in items {
                    if let Some(txt) = item["text"].as_str() {
                        parts.push(txt.to_string());
                    } else {
                        parts.push(item.to_string());
                    }
                }
                return Ok(parts.join("\n"));
            }
            Ok(serde_json::to_string_pretty(&result).unwrap_or_else(|_| result.to_string()))
        })
    }
}

/// Discovers tools from all enabled MCP servers in `.syncode/plugins.json` and
/// registers them under `mcp__<server>__<tool>` without failing workspace boot if one server errors.
pub async fn register_mcp_plugins(
    plugins_path: &Path,
    registry: &mut ToolRegistry,
) -> Vec<McpLoadReport> {
    let configs = match load_plugin_configs(plugins_path) {
        Ok(c) => c,
        Err(e) => {
            return vec![McpLoadReport {
                server: "plugins.json".into(),
                loaded_tools: Vec::new(),
                error: Some(e.to_string()),
            }];
        }
    };

    let mut reports = Vec::new();
    for cfg in configs.into_iter().filter(|c| c.enabled) {
        let server_arc = Arc::new(cfg.clone());
        match mcp_stdio_rpc(&cfg, "tools/list", json!({}), 12).await {
            Ok(res) => {
                let mut loaded = Vec::new();
                if let Some(tools) = res["tools"].as_array() {
                    for t in tools {
                        let remote_name = t["name"].as_str().unwrap_or("").to_string();
                        if remote_name.is_empty() {
                            continue;
                        }
                        let qualified = format!(
                            "mcp__{}__{}",
                            sanitize_ident(&cfg.name),
                            sanitize_ident(&remote_name)
                        );
                        let desc = t["description"]
                            .as_str()
                            .unwrap_or("External MCP plugin tool")
                            .to_string();
                        let schema = t
                            .get("inputSchema")
                            .cloned()
                            .filter(Value::is_object)
                            .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                        loaded.push(qualified.clone());
                        registry.register(McpToolAdapter {
                            server: Arc::clone(&server_arc),
                            remote_name,
                            qualified_name: qualified,
                            description: desc,
                            parameters: schema,
                        });
                    }
                }
                reports.push(McpLoadReport {
                    server: cfg.name,
                    loaded_tools: loaded,
                    error: None,
                });
            }
            Err(err) => {
                reports.push(McpLoadReport {
                    server: cfg.name,
                    loaded_tools: Vec::new(),
                    error: Some(err.to_string()),
                });
            }
        }
    }
    reports
}
