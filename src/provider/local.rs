use reqwest::Client;
use serde_json::{Value, json};

use crate::error::{Result, SynCodeError};
use crate::provider::{
    BoxFuture, CompletionRequest, CompletionResponse, LlmProvider, TokenUsage, ToolCall,
};

/// OpenAI-compatible local loopback provider for SynCode-managed GGUF models
/// (`llama-server` / `ollama` bound strictly to `127.0.0.1` / `localhost`).
/// Refuses non-loopback hosts so cloud traffic remains exclusively routed through Syntax.rip.
pub struct LocalOpenAiProvider {
    client: Client,
    endpoint: String,
    served_model: String,
}

impl LocalOpenAiProvider {
    pub fn new(endpoint: impl Into<String>, served_model: impl Into<String>) -> Result<Self> {
        let ep = endpoint.into();
        let parsed = reqwest::Url::parse(&ep).map_err(|e| {
            SynCodeError::Config(format!("invalid local model endpoint '{ep}': {e}"))
        })?;
        let host = parsed.host_str().unwrap_or("");
        if host != "127.0.0.1" && host != "localhost" && host != "::1" {
            return Err(SynCodeError::ScopeViolation(format!(
                "LocalOpenAiProvider only permits loopback hosts (127.0.0.1/localhost), refused '{host}'"
            )));
        }
        let client = Client::builder()
            .user_agent(concat!("SynCode-Local/", env!("CARGO_PKG_VERSION")))
            .timeout(std::time::Duration::from_secs(300))
            .build()?;
        Ok(Self {
            client,
            endpoint: ep,
            served_model: served_model.into(),
        })
    }
}

impl LlmProvider for LocalOpenAiProvider {
    fn complete<'a>(
        &'a self,
        request: CompletionRequest,
    ) -> BoxFuture<'a, Result<CompletionResponse>> {
        Box::pin(async move {
            let mut body = json!({
                "model": self.served_model,
                "messages": request.messages,
                "stream": false,
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
                "cache_prompt": true,
            });
            if !request.tools.is_empty() {
                body["tools"] = Value::Array(request.tools);
            }

            let resp = self.client.post(&self.endpoint).json(&body).send().await?;
            let status = resp.status();
            let raw = resp.text().await?;
            if !status.is_success() {
                return Err(SynCodeError::ProviderHttp {
                    status: status.as_u16(),
                    message: raw.chars().take(280).collect(),
                });
            }

            let parsed: Value = serde_json::from_str(&raw)?;
            let choice = parsed["choices"]
                .as_array()
                .and_then(|a| a.first())
                .ok_or_else(|| {
                    SynCodeError::Provider("empty choices array from local model server".into())
                })?;
            let msg = &choice["message"];
            let content = msg["content"].as_str().unwrap_or_default().to_string();

            let mut tool_calls = Vec::new();
            if let Some(arr) = msg["tool_calls"].as_array() {
                for (idx, item) in arr.iter().enumerate() {
                    let id = item["id"]
                        .as_str()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("local_call_{idx}"));
                    let name = item["function"]["name"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    if name.is_empty() {
                        continue;
                    }
                    let arguments = match &item["function"]["arguments"] {
                        Value::String(s) => {
                            serde_json::from_str(s).unwrap_or_else(|_| json!({ "_raw": s }))
                        }
                        Value::Object(_) => item["function"]["arguments"].clone(),
                        _ => json!({}),
                    };
                    tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
            }

            let usage_obj = &parsed["usage"];
            let prompt_tokens = usage_obj["prompt_tokens"].as_u64().unwrap_or(0);
            let cached_tokens = usage_obj["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .or_else(|| parsed["timings"]["cache_n"].as_u64())
                .unwrap_or(0);
            let completion_tokens = usage_obj["completion_tokens"].as_u64().unwrap_or(0);

            Ok(CompletionResponse {
                content,
                tool_calls,
                usage: TokenUsage {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    charged_micro_usd: 0,
                },
            })
        })
    }
}
