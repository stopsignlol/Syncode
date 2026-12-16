use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::provider::{ChatMessage, Role, ToolSpec};

/// Conservative chars-per-token estimator used strictly for proactive compaction
/// triggers; actual billing and cache ratios always use provider-reported counters.
pub const CHARS_PER_TOKEN: usize = 4;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CacheTelemetry {
    pub epoch: u32,
    pub prefix_hash: String,
    pub turns: u32,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub cache_resets: u32,
}

impl CacheTelemetry {
    pub fn record(&mut self, prompt: u64, cached: u64, completion: u64) {
        self.turns += 1;
        self.prompt_tokens += prompt;
        self.cached_tokens += cached.min(prompt);
        self.completion_tokens += completion;
    }

    pub fn hit_ratio(&self) -> f64 {
        if self.prompt_tokens == 0 {
            0.0
        } else {
            (self.cached_tokens as f64) / (self.prompt_tokens as f64)
        }
    }
}

/// Deterministic inputs sealed once per epoch into the byte-identical prompt prefix.
pub struct PrefixInputs<'a> {
    pub mode_prompt: &'a str,
    pub project_instructions: Option<&'a str>,
    pub custom_startup_prompt: Option<&'a str>,
    pub active_skills_md: Option<&'a str>,
    pub memory_digest: Option<&'a str>,
    pub parallel_js_enabled: bool,
    pub pinned_scope: Option<&'a str>,
    pub pinned_repo_map: Option<&'a str>,
    pub tools: &'a [ToolSpec],
    pub supports_cache_control: bool,
}

/// Deterministic, byte-identical prefix builder.
///
/// Layout invariant:
///   `[ SEALED SYSTEM PREFIX ] [ APPEND-ONLY WORKING CONTEXT ] [ NEW TURN ]`
///
/// The sealed prefix never contains volatile timestamps or mutable worklog counters.
/// It only rebuilds on an explicit compaction epoch boundary.
#[derive(Debug, Clone)]
pub struct PrefixBuilder {
    sealed_system: String,
    prefix_hash: String,
    supports_cache_control: bool,
    epoch: u32,
}

impl PrefixBuilder {
    pub fn seal(inputs: PrefixInputs<'_>) -> Self {
        let mut sorted_tools: Vec<&ToolSpec> = inputs.tools.iter().collect();
        sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));

        let mut buf = String::with_capacity(6144);
        buf.push_str(inputs.mode_prompt.trim());

        if let Some(proj) = inputs
            .project_instructions
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            buf.push_str("\n\n<project_instructions>\n");
            buf.push_str(proj);
            buf.push_str("\n</project_instructions>");
        }

        if let Some(custom) = inputs
            .custom_startup_prompt
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            buf.push_str("\n\n<custom_startup_prompt>\n");
            buf.push_str(custom);
            buf.push_str("\n</custom_startup_prompt>");
        }

        if let Some(skills) = inputs
            .active_skills_md
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            buf.push_str("\n\n<active_skills>\n");
            buf.push_str(skills);
            buf.push_str("\n</active_skills>");
        }

        if let Some(mem) = inputs
            .memory_digest
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            buf.push_str("\n\n<workspace_memory>\n");
            buf.push_str(mem);
            buf.push_str("\n</workspace_memory>");
        }

        if inputs.parallel_js_enabled {
            buf.push_str("\n\n<parallel_js_batching>\n");
            buf.push_str(
                "To minimize tokens and round-trips, batch independent read-only inspections in one `parallel_js_exec` call using JavaScript syntax:\n",
            );
            buf.push_str(
                "await Promise.all([read_file_range({path: \"src/a.rs\", start_line: 1, end_line: 80}), grep_search({pattern: \"auth\"})])\n",
            );
            buf.push_str(
                "Tool arguments are stripped after execution so only compact outputs stay in context memory.\n",
            );
            buf.push_str("</parallel_js_batching>");
        }

        if let Some(scope) = inputs
            .pinned_scope
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            buf.push_str("\n\n<pinned_scope>\n");
            buf.push_str(scope);
            buf.push_str("\n</pinned_scope>");
        }

        if let Some(map) = inputs
            .pinned_repo_map
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            buf.push_str("\n\n<pinned_workspace_map>\n");
            buf.push_str(map);
            buf.push_str("\n</pinned_workspace_map>");
        }

        if !sorted_tools.is_empty() {
            let (core_tools, mcp_tools): (Vec<&ToolSpec>, Vec<&ToolSpec>) = sorted_tools
                .into_iter()
                .partition(|t| !t.name.starts_with("mcp__"));
            buf.push_str("\n\n<tool_contract>\n");
            for tool in core_tools {
                buf.push_str("- ");
                buf.push_str(&tool.name);
                buf.push_str(": ");
                buf.push_str(tool.description.trim());
                buf.push('\n');
            }
            buf.push_str("</tool_contract>");
            // Artex deferred-tools pattern: summarize MCP add-ons in a compact index
            // at the end of the sealed prefix to keep base tokens low.
            if !mcp_tools.is_empty() {
                buf.push_str("\n\n<available_deferred_tools>\n");
                buf.push_str("Prefer core tools first; external MCP add-ons available on demand:\n");
                for tool in mcp_tools {
                    buf.push_str("- ");
                    buf.push_str(&tool.name);
                    buf.push('\n');
                }
                buf.push_str("</available_deferred_tools>");
            }
        }

        let hash = short_sha256(buf.as_bytes());
        Self {
            sealed_system: buf,
            prefix_hash: hash,
            supports_cache_control: inputs.supports_cache_control,
            epoch: 1,
        }
    }

    pub fn prefix_hash(&self) -> &str {
        &self.prefix_hash
    }

    pub fn sealed_system(&self) -> &str {
        &self.sealed_system
    }

    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Re-seals the prefix on a compaction boundary with a concise carry-over summary.
    pub fn advance_epoch(&mut self, carry_summary: &str) {
        self.epoch += 1;
        if let Some((base, _)) = self.sealed_system.split_once("\n\n<epoch_carry>") {
            self.sealed_system = base.to_string();
        }
        if !carry_summary.trim().is_empty() {
            self.sealed_system.push_str("\n\n<epoch_carry>\n");
            self.sealed_system.push_str(carry_summary.trim());
            self.sealed_system.push_str("\n</epoch_carry>");
        }
        self.prefix_hash = short_sha256(self.sealed_system.as_bytes());
    }

    /// Serializes messages into OpenAI-compatible wire JSON while preserving
    /// byte-identical prefixes and attaching `cache_control` breakpoints where supported.
    pub fn build_wire_messages(&self, history: &[ChatMessage]) -> Vec<Value> {
        let mut out = Vec::with_capacity(history.len() + 1);

        let sys = if self.supports_cache_control {
            json!({
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": self.sealed_system,
                    "cache_control": { "type": "ephemeral" }
                }]
            })
        } else {
            json!({
                "role": "system",
                "content": self.sealed_system
            })
        };
        out.push(sys);

        let breakpoint_idx = if self.supports_cache_control && history.len() >= 4 {
            Some(history.len() - 2)
        } else {
            None
        };

        for (idx, msg) in history.iter().enumerate() {
            let mark = breakpoint_idx == Some(idx) && msg.role != Role::Tool;
            out.push(msg.to_wire_json(mark));
        }

        out
    }

    pub fn estimate_tokens(&self, history: &[ChatMessage]) -> usize {
        let mut chars = self.sealed_system.len();
        for msg in history {
            chars += msg.estimated_chars();
        }
        chars / CHARS_PER_TOKEN
    }
}

pub fn model_supports_cache_control(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("claude") || lower.contains("anthropic") || lower.contains("minimax")
}

pub fn short_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(&digest[..8])
}
