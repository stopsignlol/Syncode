use std::time::{Duration, Instant};

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Method, redirect::Policy};
use serde_json::{Value, json};

use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};
use crate::tools::{Tool, ToolContext};

/// Strictly verifies a URL's hostname against the pinned authorized scope list.
/// Supports exact matches (`api.example.com`) and wildcard subdomains (`*.example.com`).
pub fn host_in_scope(host: &str, allowed_hosts: &[String]) -> bool {
    let target = host.trim().to_ascii_lowercase();
    if target.is_empty() || allowed_hosts.is_empty() {
        return false;
    }
    allowed_hosts.iter().any(|rule| {
        let pattern = rule.trim().to_ascii_lowercase();
        if let Some(suffix) = pattern.strip_prefix("*.") {
            target == suffix || target.ends_with(&format!(".{suffix}"))
        } else {
            target == pattern
        }
    })
}

pub struct HttpRequestTool;

impl Tool for HttpRequestTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "http_request".into(),
            description: "Send a strictly scope-gated HTTP/1.1 or HTTP/2 request to an authorized target (no automatic out-of-scope redirects).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "url": { "type": "string" },
                    "method": { "type": "string", "default": "GET" },
                    "headers": { "type": "object" },
                    "body": { "type": "string" }
                },
                "required": ["url"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let raw_url = args["url"].as_str().unwrap_or("").trim();
            let parsed = reqwest::Url::parse(raw_url).map_err(|e| SynCodeError::Tool {
                tool: "http_request".into(),
                message: format!("invalid URL: {e}"),
            })?;
            let host = parsed.host_str().unwrap_or("");
            if !host_in_scope(host, &ctx.allowed_hosts) {
                return Err(SynCodeError::ScopeViolation(format!(
                    "host '{host}' is not in pinned authorized scope ({:?}); refusing request",
                    ctx.allowed_hosts
                )));
            }

            let method_str = args["method"].as_str().unwrap_or("GET").to_ascii_uppercase();
            let method = Method::from_bytes(method_str.as_bytes()).map_err(|_| SynCodeError::Tool {
                tool: "http_request".into(),
                message: format!("invalid HTTP method '{method_str}'"),
            })?;

            let mut headers = HeaderMap::new();
            if let Some(obj) = args["headers"].as_object() {
                for (k, v) in obj {
                    if let (Ok(name), Some(val_str)) = (HeaderName::from_bytes(k.as_bytes()), v.as_str())
                        && let Ok(val) = HeaderValue::from_str(val_str)
                    {
                        headers.insert(name, val);
                    }
                }
            }

            let client = Client::builder()
                .redirect(Policy::none())
                .timeout(Duration::from_secs(20))
                .user_agent(concat!("SynCode/", env!("CARGO_PKG_VERSION")))
                .build()?;

            let mut req = client.request(method, parsed).headers(headers);
            if let Some(body) = args["body"].as_str() {
                req = req.body(body.to_string());
            }

            let started = Instant::now();
            let resp = req.send().await?;
            let elapsed_ms = started.elapsed().as_millis();
            let status = resp.status();
            let version = format!("{:?}", resp.version());

            let mut header_lines = String::new();
            for (k, v) in resp.headers() {
                header_lines.push_str(&format!("{k}: {}\n", v.to_str().unwrap_or("<binary>")));
            }
            let body_bytes = resp.bytes().await?;
            let body_preview = String::from_utf8_lossy(&body_bytes[..body_bytes.len().min(32_768)]);

            Ok(format!(
                "{version} {status} ({elapsed_ms}ms, {} bytes)\n{header_lines}\n{body_preview}",
                body_bytes.len()
            ))
        })
    }
}
