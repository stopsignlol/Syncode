use reqwest::Client;
use serde_json::{Value, json};

use crate::config::{ByokProvider, SynCodeConfig};
use crate::error::{Result, SynCodeError};
use crate::provider::{
    BoxFuture, CompletionRequest, CompletionResponse, LlmProvider, TokenUsage, ToolCall,
};

/// Managed Syntax.rip API provider.
///
/// Routes all model families (Claude, DeepSeek, GLM, MiniMax, Qwen) through
/// `https://syntax.rip/v1/chat/completions` while preserving byte-identical
/// prefix caching and reporting exact server-measured cache hits.
pub struct SyntaxProvider {
    client: Client,
    endpoint: String,
    api_key: String,
    byok_provider: Option<ByokProvider>,
}

impl SyntaxProvider {
    pub fn from_config(config: &SynCodeConfig) -> Result<Self> {
        let api_key = config.api_key.clone().ok_or_else(|| {
            SynCodeError::Config(
                "missing SYNTAX_API_KEY (create a key at https://syntax.rip/dashboard/?tab=keys)"
                    .into(),
            )
        })?;
        let client = Client::builder()
            .user_agent(concat!("SynCode/", env!("CARGO_PKG_VERSION")))
            .timeout(std::time::Duration::from_secs(180))
            .build()?;
        Ok(Self {
            client,
            endpoint: config.completions_endpoint(),
            api_key,
            byok_provider: config.byok_provider,
        })
    }
}

impl LlmProvider for SyntaxProvider {
    fn complete<'a>(
        &'a self,
        request: CompletionRequest,
    ) -> BoxFuture<'a, Result<CompletionResponse>> {
        Box::pin(async move {
            let mut body = json!({
                "model": request.model,
                "messages": request.messages,
                "stream": false,
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
            });
            if !request.tools.is_empty() {
                body["tools"] = Value::Array(request.tools);
            }
            if let Some(effort) = request.reasoning_effort {
                body["reasoning_effort"] = Value::String(effort);
            }
            if let Some(byok) = self.byok_provider {
                body["byok_provider"] = Value::String(byok.as_str().to_string());
            }

            let resp = self
                .client
                .post(&self.endpoint)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await?;

            let status = resp.status();
            let raw = resp.text().await?;
            if !status.is_success() {
                let message = serde_json::from_str::<Value>(&raw)
                    .ok()
                    .and_then(|v| v["error"]["message"].as_str().map(ToString::to_string))
                    .unwrap_or_else(|| raw.chars().take(280).collect());
                return Err(SynCodeError::ProviderHttp {
                    status: status.as_u16(),
                    message,
                });
            }

            let parsed: Value = serde_json::from_str(&raw)?;
            let choice = parsed["choices"]
                .as_array()
                .and_then(|a| a.first())
                .ok_or_else(|| SynCodeError::Provider("empty choices array from Syntax API".into()))?;
            let msg = &choice["message"];
            let content = msg["content"].as_str().unwrap_or_default().to_string();

            let mut tool_calls = Vec::new();
            if let Some(arr) = msg["tool_calls"].as_array() {
                for (idx, item) in arr.iter().enumerate() {
                    let id = item["id"]
                        .as_str()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("call_{idx}"));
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
                .or_else(|| usage_obj["cache_read_input_tokens"].as_u64())
                .or_else(|| parsed["syntax_billing"]["cached_input_tokens"].as_u64())
                .unwrap_or(0);
            let completion_tokens = usage_obj["completion_tokens"].as_u64().unwrap_or(0);
            let charged_micro_usd = parsed["syntax_billing"]["charged_micro_usd"]
                .as_u64()
                .unwrap_or(0);

            Ok(CompletionResponse {
                content,
                tool_calls,
                usage: TokenUsage {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    charged_micro_usd,
                },
            })
        })
    }
}
