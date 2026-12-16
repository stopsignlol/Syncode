use reqwest::Client;
use serde_json::{Value, json};

use crate::error::{Result, SynCodeError};
use crate::provider::{
    BoxFuture, CompletionRequest, CompletionResponse, LlmProvider, TokenUsage, ToolCall,
};

pub const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";

/// OpenAI-compatible HTTP provider supporting OpenRouter API and any user-configured
/// custom OpenAI-compatible endpoint (Together, Fireworks, Groq, vLLM, LM Studio, etc.).
pub struct OpenAiCompatProvider {
    client: Client,
    endpoint: String,
    api_key: Option<String>,
    is_openrouter: bool,
}

impl OpenAiCompatProvider {
    pub fn openrouter(api_key: String) -> Result<Self> {
        if api_key.trim().is_empty() {
            return Err(SynCodeError::Config(
                "missing OpenRouter API key (set OPENROUTER_API_KEY or save it in Settings)"
                    .into(),
            ));
        }
        Self::new(OPENROUTER_BASE_URL, Some(api_key), true)
    }

    pub fn custom(base_url: &str, api_key: Option<String>) -> Result<Self> {
        Self::new(base_url, api_key, false)
    }

    fn new(base_url: &str, api_key: Option<String>, is_openrouter: bool) -> Result<Self> {
        let trimmed = base_url.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return Err(SynCodeError::Config(
                "custom OpenAI-compatible provider requires a non-empty base_url".into(),
            ));
        }
        let endpoint = if trimmed.ends_with("/chat/completions") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/chat/completions")
        };
        let _ = reqwest::Url::parse(&endpoint).map_err(|e| {
            SynCodeError::Config(format!("invalid provider URL '{endpoint}': {e}"))
        })?;

        let client = Client::builder()
            .user_agent(concat!("SynCode/", env!("CARGO_PKG_VERSION")))
            .timeout(std::time::Duration::from_secs(180))
            .build()?;

        Ok(Self {
            client,
            endpoint,
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            is_openrouter,
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
}

impl LlmProvider for OpenAiCompatProvider {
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

            let mut req = self.client.post(&self.endpoint).json(&body);
            if let Some(key) = &self.api_key {
                req = req.bearer_auth(key);
            }
            if self.is_openrouter {
                req = req
                    .header("HTTP-Referer", "https://syntax.rip")
                    .header("X-Title", "SynCode");
            }

            let resp = req.send().await?;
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
                .ok_or_else(|| {
                    SynCodeError::Provider("empty choices array from OpenAI-compatible API".into())
                })?;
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
