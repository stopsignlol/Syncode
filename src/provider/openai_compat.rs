use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{Result, SynCodeError};
use crate::provider::{
    BoxFuture, CompletionRequest, CompletionResponse, LlmProvider, TokenUsage, ToolCall,
};

pub const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenRouterModelInfo {
    pub id: String,
    pub name: String,
    pub context_length: u64,
    pub is_free: bool,
}

/// Normalizes a model slug (for example, turning pasted web URLs like
/// `https://openrouter.ai/~z-ai/glm-latest:free` into `~z-ai/glm-latest:free`).
pub fn normalize_model_slug(raw: &str) -> String {
    let trimmed = raw.trim();
    for prefix in [
        "https://openrouter.ai/models/",
        "http://openrouter.ai/models/",
        "https://openrouter.ai/",
        "http://openrouter.ai/",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return rest.trim_matches('/').to_string();
        }
    }
    trimmed.to_string()
}

/// Maps SynCode's 6 effort tiers cleanly onto provider-accepted `reasoning_effort` strings.
/// In particular, Z.ai GLM models on OpenRouter accept `low`, `high`, `max` (not `medium` or `xhigh`).
fn map_reasoning_effort(raw: &str, model: &str) -> String {
    let lower_model = model.to_ascii_lowercase();
    if lower_model.contains("glm") {
        return match raw {
            "low" => "low".into(),
            "medium" | "high" | "xhigh" => "high".into(),
            "max" => "max".into(),
            _ => "high".into(),
        };
    }
    raw.to_string()
}

/// Queries OpenRouter's public `/api/v1/models` catalog for live UI discovery.
pub async fn search_openrouter_models(query: &str, limit: usize) -> Result<Vec<OpenRouterModelInfo>> {
    let client = Client::builder()
        .user_agent(concat!("SynCode/", env!("CARGO_PKG_VERSION")))
        .timeout(std::time::Duration::from_secs(12))
        .build()?;
    let val: Value = client
        .get("https://openrouter.ai/api/v1/models")
        .send()
        .await?
        .json()
        .await?;
    let q = query.trim().to_ascii_lowercase();
    let arr = val["data"].as_array().cloned().unwrap_or_default();
    let mut out = Vec::new();
    for item in arr {
        let id = item["id"].as_str().unwrap_or("").to_string();
        let name = item["name"].as_str().unwrap_or(&id).to_string();
        if id.is_empty() {
            continue;
        }
        if !q.is_empty()
            && !id.to_ascii_lowercase().contains(&q)
            && !name.to_ascii_lowercase().contains(&q)
        {
            continue;
        }
        let prompt_price = item["pricing"]["prompt"].as_str().unwrap_or("1");
        let is_free = prompt_price == "0" || id.ends_with(":free");
        let context_length = item["context_length"].as_u64().unwrap_or(0);
        out.push(OpenRouterModelInfo {
            id,
            name,
            context_length,
            is_free,
        });
        if out.len() >= limit {
            break;
        }
    }
    // Sort free/newest-matching items cleanly first
    out.sort_by_key(|m| (!m.is_free, m.id.clone()));
    Ok(out)
}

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
                "missing OpenRouter API key (open Settings -> Providers & API to paste sk-or-..., or set OPENROUTER_API_KEY)"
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

    async fn send_once(&self, body: &Value) -> Result<(u16, String)> {
        let mut req = self.client.post(&self.endpoint).json(body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        if self.is_openrouter {
            req = req
                .header("HTTP-Referer", "https://syntax.rip")
                .header("X-Title", "SynCode");
        }
        let resp = req.send().await?;
        let status = resp.status().as_u16();
        let raw = resp.text().await?;
        Ok((status, raw))
    }
}

impl LlmProvider for OpenAiCompatProvider {
    fn complete<'a>(
        &'a self,
        request: CompletionRequest,
    ) -> BoxFuture<'a, Result<CompletionResponse>> {
        Box::pin(async move {
            let model = normalize_model_slug(&request.model);
            let mut body = json!({
                "model": model,
                "messages": request.messages,
                "stream": false,
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
            });
            if !request.tools.is_empty() {
                body["tools"] = Value::Array(request.tools);
            }
            if let Some(effort) = &request.reasoning_effort {
                body["reasoning_effort"] = Value::String(map_reasoning_effort(effort, &model));
            }

            let (mut status, mut raw) = self.send_once(&body).await?;

            // If an OpenRouter or custom upstream rejects `reasoning_effort`, retry once cleanly without it.
            if status == 400
                && body.get("reasoning_effort").is_some()
                && raw.to_ascii_lowercase().contains("reasoning")
                && let Some(obj) = body.as_object_mut()
            {
                obj.remove("reasoning_effort");
                (status, raw) = self.send_once(&body).await?;
            }

            if !(200..300).contains(&status) {
                let message = serde_json::from_str::<Value>(&raw)
                    .ok()
                    .and_then(|v| {
                        v["error"]["metadata"]["raw"]
                            .as_str()
                            .or_else(|| v["error"]["message"].as_str())
                            .map(ToString::to_string)
                    })
                    .unwrap_or_else(|| raw.chars().take(280).collect());
                return Err(SynCodeError::ProviderHttp { status, message });
            }

            let parsed: Value = serde_json::from_str(&raw)?;
            if let Some(error) = parsed.get("error").filter(|v| !v.is_null()) {
                let message = error["message"].as_str().unwrap_or("Provider returned an error object");
                return Err(SynCodeError::Provider(message.to_string()));
            }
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

            if content.trim().is_empty() && tool_calls.is_empty() {
                let reason = choice["finish_reason"].as_str().unwrap_or("unknown");
                return Err(SynCodeError::Provider(format!(
                    "Model returned no answer or tool calls (finish_reason: {reason}). Check the model, upstream limits, and output budget."
                )));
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
