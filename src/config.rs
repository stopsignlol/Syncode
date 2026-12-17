use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Result, SynCodeError};

pub const DEFAULT_SYNTAX_BASE_URL: &str = "https://syntax.rip";
pub const DEFAULT_MODEL: &str = "anthropic/claude-sonnet-4.6";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    General,
    Bugs,
    Security,
    Reverse,
    Malware,
}

impl AgentMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "general" | "code" | "math" => Ok(Self::General),
            "bugs" | "bug" | "fix" => Ok(Self::Bugs),
            "security" | "hackerone" | "h1" | "vuln" => Ok(Self::Security),
            "reverse" | "re" | "reverse_engineering" => Ok(Self::Reverse),
            "malware" | "malware_analysis" => Ok(Self::Malware),
            other => Err(SynCodeError::Config(format!(
                "unknown mode '{other}' (expected general, bugs, security, reverse, malware)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Bugs => "bugs",
            Self::Security => "security",
            Self::Reverse => "reverse",
            Self::Malware => "malware",
        }
    }
}

/// Reasoning depth & autonomy budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffortLevel {
    Light,
    Medium,
    High,
    ExtraHigh,
    Ultra,
    Persistent,
}

impl EffortLevel {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
            "light" | "low" => Ok(Self::Light),
            "medium" | "med" | "normal" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "extra_high" | "xhigh" | "extrahigh" => Ok(Self::ExtraHigh),
            "ultra" | "max" => Ok(Self::Ultra),
            "persistent" | "24_7" | "autonomous" => Ok(Self::Persistent),
            other => Err(SynCodeError::Config(format!(
                "unknown effort '{other}' (expected light, medium, high, extra_high, ultra, persistent)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Medium => "medium",
            Self::High => "high",
            Self::ExtraHigh => "extra_high",
            Self::Ultra => "ultra",
            Self::Persistent => "persistent",
        }
    }

    pub fn max_rounds_per_epoch(self) -> usize {
        match self {
            Self::Light => 8,
            Self::Medium => 18,
            Self::High => 32,
            Self::ExtraHigh => 52,
            Self::Ultra => 80,
            Self::Persistent => 32,
        }
    }

    pub fn max_epochs(self) -> usize {
        match self {
            Self::Persistent => 24,
            _ => 1,
        }
    }

    pub fn max_output_tokens(self) -> u32 {
        match self {
            Self::Light => 2048,
            Self::Medium => 4096,
            Self::High => 8192,
            Self::ExtraHigh => 12288,
            Self::Ultra | Self::Persistent => 16384,
        }
    }

    pub fn reasoning_hint(self) -> &'static str {
        match self {
            Self::Light => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::ExtraHigh => "xhigh",
            Self::Ultra | Self::Persistent => "max",
        }
    }
}

/// Controls whether mutating / execution / network tools require human approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionMode {
    /// Pause and request operator approval before mutating/shell/network tools.
    Ask,
    /// Execute allowlisted tools immediately without asking for confirmation.
    Turbo,
}

impl PermissionMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ask" | "review" | "safe" => Ok(Self::Ask),
            "turbo" | "auto" | "autonomous" => Ok(Self::Turbo),
            other => Err(SynCodeError::Config(format!(
                "unknown permission mode '{other}' (expected ask or turbo)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Turbo => "turbo",
        }
    }
}

/// Optional user-owned pass-through provider routed through Syntax.rip
/// (only used if the operator already pays for official DeepSeek or GLM keys).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ByokProvider {
    Deepseek,
    Glm,
}

impl ByokProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deepseek => "deepseek",
            Self::Glm => "glm",
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_provider() -> String {
    "syntax".into()
}

/// User-defined OpenAI-compatible provider add-on (e.g. Together, Groq, vLLM, LM Studio, self-hosted).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CustomProviderConfig {
    pub id: String,
    pub name: String,
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub default_model: String,
}

/// Persisted workspace-level preferences editable in the Web UI Settings modal or CLI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceSettings {
    /// Active provider: `"syntax"` (default), `"openrouter"`, or `"custom:<id>"`.
    #[serde(default = "default_provider")]
    pub active_provider: String,
    /// Optional saved OpenRouter API key (falls back to `OPENROUTER_API_KEY` env var).
    #[serde(default)]
    pub openrouter_api_key: String,
    /// Saved custom OpenAI-compatible API providers.
    #[serde(default)]
    pub custom_providers: Vec<CustomProviderConfig>,
    pub model: String,
    pub effort: EffortLevel,
    pub permission_mode: PermissionMode,
    pub max_context_tokens: usize,
    pub custom_startup_prompt: String,
    pub memory_enabled: bool,
    pub parallel_js_tools: bool,
    #[serde(default = "default_true")]
    pub subagents_enabled: bool,
    pub active_skills: Vec<String>,
}

impl Default for WorkspaceSettings {
    fn default() -> Self {
        Self {
            active_provider: default_provider(),
            openrouter_api_key: String::new(),
            custom_providers: Vec::new(),
            model: DEFAULT_MODEL.to_string(),
            effort: EffortLevel::Medium,
            permission_mode: PermissionMode::Turbo,
            max_context_tokens: 128_000,
            custom_startup_prompt: String::new(),
            memory_enabled: true,
            parallel_js_tools: true,
            subagents_enabled: true,
            active_skills: vec![
                "token-efficiency".into(),
                "verified-findings".into(),
            ],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynCodeConfig {
    /// Active provider selector (`"syntax"`, `"openrouter"`, or `"custom:<id>"`).
    pub active_provider: String,
    /// Optional OpenRouter API key (`OPENROUTER_API_KEY` env var or saved in Settings).
    pub openrouter_api_key: Option<String>,
    /// Saved custom OpenAI-compatible API providers.
    pub custom_providers: Vec<CustomProviderConfig>,
    /// Control-plane base URL for Syntax.rip.
    pub syntax_url: String,
    /// Syntax API key (`sk-syn_...`).
    pub api_key: Option<String>,
    /// Model slug routed by Syntax.rip (Claude, DeepSeek, GLM, MiniMax, Qwen).
    pub model: String,
    /// Optional pass-through selector for users who saved official DeepSeek/GLM keys on Syntax.rip.
    pub byok_provider: Option<ByokProvider>,
    /// Workspace root; file tools strictly refuse escaping this directory.
    pub workspace: PathBuf,
    /// Effort level controlling rounds, reasoning depth, and 24/7 persistent epochs.
    pub effort: EffortLevel,
    /// Ask/Review vs. Turbo tool execution policy.
    pub permission_mode: PermissionMode,
    /// Optional custom startup instructions sealed into the byte-identical prefix.
    pub custom_startup_prompt: String,
    /// Max tool rounds per epoch before compacting or yielding.
    pub max_rounds: usize,
    /// Context window token budget for proactive epoch compaction (80% trigger).
    pub context_window_tokens: usize,
    /// Spill tool outputs larger than this byte cap to `.syncode/artifacts/`.
    pub spill_threshold_bytes: usize,
    /// Enable claude-mem-style automatic workspace observation memory.
    pub memory_enabled: bool,
    /// Enable JavaScript-syntax parallel tool batching (`Promise.all([...])`).
    pub parallel_js_tools: bool,
    /// Enable isolated subagent delegation (`spawn_subagent` / `retest_finding`).
    pub subagents_enabled: bool,
    /// Enabled skill names loaded from built-ins or `.syncode/skills/*.md`.
    pub active_skills: Vec<String>,
    /// Optional pinned authorized hosts for HTTP inspection tools.
    pub allowed_hosts: Vec<String>,
}

impl SynCodeConfig {
    pub fn for_workspace(workspace: impl AsRef<Path>) -> Self {
        let effort = EffortLevel::Medium;
        Self {
            active_provider: std::env::var("SYNCODE_PROVIDER")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(default_provider),
            openrouter_api_key: std::env::var("OPENROUTER_API_KEY")
                .ok()
                .filter(|v| !v.trim().is_empty()),
            custom_providers: Vec::new(),
            syntax_url: std::env::var("SYNTAX_BASE_URL")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_SYNTAX_BASE_URL.to_string()),
            api_key: std::env::var("SYNTAX_API_KEY")
                .ok()
                .filter(|v| !v.trim().is_empty()),
            model: std::env::var("SYNTAX_MODEL")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_MODEL.to_string()),
            byok_provider: None,
            workspace: workspace.as_ref().to_path_buf(),
            effort,
            permission_mode: PermissionMode::Turbo,
            custom_startup_prompt: String::new(),
            max_rounds: effort.max_rounds_per_epoch(),
            context_window_tokens: 128_000,
            spill_threshold_bytes: 4_096,
            memory_enabled: true,
            parallel_js_tools: true,
            subagents_enabled: true,
            active_skills: vec!["token-efficiency".into(), "verified-findings".into()],
            allowed_hosts: Vec::new(),
        }
    }

    pub fn apply_settings(&mut self, s: &WorkspaceSettings) {
        self.active_provider = if s.active_provider.trim().is_empty() {
            default_provider()
        } else {
            s.active_provider.clone()
        };
        if !s.openrouter_api_key.trim().is_empty() {
            self.openrouter_api_key = Some(s.openrouter_api_key.clone());
        }
        self.custom_providers = s.custom_providers.clone();
        self.model = crate::provider::openai_compat::normalize_model_slug(&s.model);
        self.effort = s.effort;
        self.permission_mode = s.permission_mode;
        self.max_rounds = s.effort.max_rounds_per_epoch();
        self.context_window_tokens = s.max_context_tokens.clamp(16_000, 1_000_000);
        self.custom_startup_prompt = s.custom_startup_prompt.clone();
        self.memory_enabled = s.memory_enabled;
        self.parallel_js_tools = s.parallel_js_tools;
        self.subagents_enabled = s.subagents_enabled;
        self.active_skills = s.active_skills.clone();
    }

    pub fn state_dir(&self) -> PathBuf {
        self.workspace.join(".syncode")
    }

    pub fn artifacts_dir(&self) -> PathBuf {
        self.state_dir().join("artifacts")
    }

    pub fn skills_dir(&self) -> PathBuf {
        self.state_dir().join("skills")
    }

    pub fn plugins_path(&self) -> PathBuf {
        self.state_dir().join("plugins.json")
    }

    pub fn hooks_path(&self) -> PathBuf {
        self.state_dir().join("hooks.json")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.state_dir().join("models")
    }

    pub fn local_models_path(&self) -> PathBuf {
        self.state_dir().join("local_models.json")
    }

    pub fn bin_dir(&self) -> PathBuf {
        self.state_dir().join("bin")
    }

    pub fn db_path(&self) -> PathBuf {
        self.state_dir().join("syncode.sqlite")
    }

    pub fn completions_endpoint(&self) -> String {
        format!(
            "{}/v1/chat/completions",
            self.syntax_url.trim_end_matches('/')
        )
    }
}
