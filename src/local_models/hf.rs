use std::collections::HashSet;
use std::time::Duration;

use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, SynCodeError};
use crate::local_models::hardware::{
    CompatibilityAssessment, HardwareProfile, assess_gguf_compatibility,
};

const HF_API_BASE: &str = "https://huggingface.co";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelCandidate {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: String,
    pub tags: Vec<String>,
    pub has_gguf_tag: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfGgufFile {
    pub repo_id: String,
    pub filename: String,
    pub quant: String,
    pub size_bytes: u64,
    pub download_url: String,
    pub compatibility: CompatibilityAssessment,
    pub recommended: bool,
}

fn hf_client() -> Result<Client> {
    let mut builder = Client::builder()
        .user_agent(concat!("SynCode-LocalModels/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(20));
    if let Ok(tok) = std::env::var("HF_TOKEN")
        && !tok.trim().is_empty()
    {
        let mut headers = reqwest::header::HeaderMap::new();
        if let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", tok.trim())) {
            headers.insert(reqwest::header::AUTHORIZATION, val);
            builder = builder.default_headers(headers);
        }
    }
    Ok(builder.build()?)
}

/// Extracts standard GGUF quantization tags (e.g. `Q4_K_M`, `IQ4_XS`, `Q8_0`, `BF16`).
pub fn extract_quant_tag(filename: &str) -> String {
    let re = Regex::new(
        r"(?i)(IQ[1-4]_[A-Z0-9]+|Q[2-8]_[01K](?:_[SML]|_XL)?|BF16|F16|F32|MXFP4)",
    )
    .expect("quant regex");
    re.find(filename)
        .map(|m| m.as_str().to_ascii_uppercase())
        .unwrap_or_else(|| "GGUF".into())
}

/// Searches Hugging Face for GGUF-ready models (falling back to unfiltered search so
/// newly uploaded or niche models like `spark 2.6 4b heretic` resolve cleanly).
pub async fn search_hf_models(query: &str, limit: usize) -> Result<Vec<HfModelCandidate>> {
    let q = query.trim();
    if q.is_empty() {
        return Ok(Vec::new());
    }
    let client = hf_client()?;
    let mut results = Vec::new();
    let mut seen = HashSet::new();

    // If the user entered a direct `owner/repo` slug, surface it first.
    if q.contains('/') && !q.contains(' ') {
        let direct_url = format!("{HF_API_BASE}/api/models/{q}");
        if let Ok(resp) = client.get(&direct_url).send().await
            && resp.status().is_success()
            && let Ok(val) = resp.json::<Value>().await
            && let Some(cand) = parse_model_item(&val)
        {
            seen.insert(cand.repo_id.clone());
            results.push(cand);
        }
    }

    // 1. GGUF-filtered search sorted by downloads
    let gguf_url = format!("{HF_API_BASE}/api/models");
    if let Ok(resp) = client
        .get(&gguf_url)
        .query(&[
            ("search", q),
            ("filter", "gguf"),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("limit", &limit.to_string()),
        ])
        .send()
        .await
        && resp.status().is_success()
        && let Ok(Value::Array(arr)) = resp.json::<Value>().await
    {
        for item in arr {
            if let Some(cand) = parse_model_item(&item)
                && seen.insert(cand.repo_id.clone())
            {
                results.push(cand);
            }
        }
    }

    // 2. Fallback unfiltered search when niche queries return few tagged results
    if results.len() < 5
        && let Ok(resp) = client
            .get(&gguf_url)
            .query(&[
                ("search", q),
                ("sort", "downloads"),
                ("direction", "-1"),
                ("limit", &limit.to_string()),
            ])
            .send()
            .await
        && resp.status().is_success()
        && let Ok(Value::Array(arr)) = resp.json::<Value>().await
    {
        for item in arr {
            if let Some(cand) = parse_model_item(&item)
                && seen.insert(cand.repo_id.clone())
            {
                results.push(cand);
                if results.len() >= limit {
                    break;
                }
            }
        }
    }

    Ok(results)
}

fn parse_model_item(v: &Value) -> Option<HfModelCandidate> {
    let repo_id = v["id"].as_str().or_else(|| v["modelId"].as_str())?.to_string();
    let downloads = v["downloads"].as_u64().unwrap_or(0);
    let likes = v["likes"].as_u64().unwrap_or(0);
    let last_modified = v["lastModified"].as_str().unwrap_or("").to_string();
    let tags: Vec<String> = v["tags"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|t| t.as_str().map(ToString::to_string))
                .take(12)
                .collect()
        })
        .unwrap_or_default();
    let has_gguf_tag = tags.iter().any(|t| t.eq_ignore_ascii_case("gguf"))
        || repo_id.to_ascii_lowercase().contains("gguf");
    Some(HfModelCandidate {
        repo_id,
        downloads,
        likes,
        last_modified,
        tags,
        has_gguf_tag,
    })
}

/// Lists all `.gguf` files in a Hugging Face repo with exact LFS sizes and hardware
/// compatibility ratings, marking the optimal quantization as `recommended`.
pub async fn list_hf_gguf_files(
    repo_id: &str,
    hw: &HardwareProfile,
    context_tokens: usize,
) -> Result<Vec<HfGgufFile>> {
    let clean_repo = repo_id.trim().trim_matches('/');
    if !clean_repo.contains('/') {
        return Err(SynCodeError::Config(format!(
            "invalid Hugging Face repo_id '{repo_id}' (expected owner/model)"
        )));
    }

    let client = hf_client()?;
    let url = format!("{HF_API_BASE}/api/models/{clean_repo}/tree/main");
    let resp = client.get(&url).query(&[("recursive", "1")]).send().await?;
    let status = resp.status();
    if !status.is_success() {
        return Err(SynCodeError::ProviderHttp {
            status: status.as_u16(),
            message: format!("Hugging Face tree lookup failed for '{clean_repo}'"),
        });
    }

    let entries: Value = resp.json().await?;
    let mut files = parse_gguf_tree_entries(clean_repo, &entries, hw, context_tokens);
    mark_best_recommended(&mut files);
    Ok(files)
}

/// Pure parser exposed for deterministic offline unit testing.
pub fn parse_gguf_tree_entries(
    repo_id: &str,
    entries: &Value,
    hw: &HardwareProfile,
    context_tokens: usize,
) -> Vec<HfGgufFile> {
    let Some(arr) = entries.as_array() else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for item in arr {
        let Some(path) = item["path"].as_str() else {
            continue;
        };
        let lower = path.to_ascii_lowercase();
        if !lower.ends_with(".gguf") || lower.contains("mmproj") {
            continue;
        }
        // Skip split shards other than `-00001-of-` or handle cleanly
        let size_bytes = item["lfs"]["size"]
            .as_u64()
            .or_else(|| item["size"].as_u64())
            .unwrap_or(0);
        let quant = extract_quant_tag(path);
        let compatibility = assess_gguf_compatibility(hw, size_bytes, context_tokens);
        let download_url = format!("{HF_API_BASE}/{repo_id}/resolve/main/{path}");
        files.push(HfGgufFile {
            repo_id: repo_id.to_string(),
            filename: path.to_string(),
            quant,
            size_bytes,
            download_url,
            compatibility,
            recommended: false,
        });
    }
    files.sort_by_key(|f| f.size_bytes);
    files
}

fn mark_best_recommended(files: &mut [HfGgufFile]) {
    if files.is_empty() {
        return;
    }
    let tier_rank = |t: &str| match t {
        "gpu_optimal" => 3,
        "hybrid_gpu_ram" => 2,
        "cpu_ram_only" => 1,
        _ => 0,
    };
    let quant_rank = |q: &str| match q {
        "Q4_K_M" => 10,
        "Q5_K_M" => 9,
        "IQ4_XS" => 8,
        "Q6_K" => 7,
        "Q8_0" => 6,
        "Q4_K_S" => 5,
        "Q5_K_S" => 4,
        _ => 2,
    };

    let best_idx = files
        .iter()
        .enumerate()
        .filter(|(_, f)| f.compatibility.tier != "too_large")
        .max_by_key(|(_, f)| (tier_rank(&f.compatibility.tier), quant_rank(&f.quant)))
        .map(|(i, _)| i);

    if let Some(i) = best_idx {
        files[i].recommended = true;
    }
}
