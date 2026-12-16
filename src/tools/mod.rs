pub mod binary;
pub mod findings;
pub mod fs;
pub mod http;
pub mod orchestration;
pub mod patch;
pub mod security;
pub mod shell;

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::Value;

use crate::engine::memory::MemoryStore;
use crate::engine::parallel_js::ParallelJsExecTool;
use crate::engine::worklog::WorklogStore;
use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};

pub struct ToolContext {
    pub workspace: PathBuf,
    pub artifacts_dir: PathBuf,
    pub allowed_hosts: Vec<String>,
    pub worklog: Arc<WorklogStore>,
    pub memory: Arc<MemoryStore>,
}

pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;
    fn read_only(&self) -> bool {
        false
    }
    /// Controls whether `PermissionMode::Ask` pauses for human review before running this tool.
    fn requires_approval(&self) -> bool {
        !self.read_only()
    }
    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>>;
}

pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self {
            tools: BTreeMap::new(),
        }
    }

    pub fn register(&mut self, tool: impl Tool + 'static) {
        let name = tool.spec().name;
        self.tools.insert(name, Arc::new(tool));
    }

    pub fn specs_for(&self, allowlist: &HashSet<String>, include_mcp: bool) -> Vec<ToolSpec> {
        self.tools
            .iter()
            .filter(|(name, _)| {
                allowlist.contains(*name) || (include_mcp && name.starts_with("mcp__"))
            })
            .map(|(_, tool)| tool.spec())
            .collect()
    }

    pub fn all_specs(&self) -> Vec<ToolSpec> {
        self.tools.values().map(|t| t.spec()).collect()
    }

    pub fn is_read_only(&self, name: &str) -> bool {
        self.tools.get(name).map(|t| t.read_only()).unwrap_or(false)
    }

    pub fn requires_approval(&self, name: &str) -> bool {
        self.tools
            .get(name)
            .map(|t| t.requires_approval())
            .unwrap_or(true)
    }

    pub fn has_tool(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    pub async fn execute(&self, name: &str, args: Value, ctx: &ToolContext) -> Result<String> {
        let tool = self.tools.get(name).ok_or_else(|| SynCodeError::Tool {
            tool: name.to_string(),
            message: "tool not registered".into(),
        })?;
        tool.execute(args, ctx).await
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        default_registry()
    }
}

pub fn default_registry() -> ToolRegistry {
    let mut reg = ToolRegistry::new();
    // Filesystem & code intelligence
    reg.register(fs::RepoMapTool);
    reg.register(fs::GlobFilesTool);
    reg.register(fs::GrepSearchTool);
    reg.register(fs::ReadFileRangeTool);
    reg.register(fs::EditFileTool);
    reg.register(fs::WriteFileTool);
    reg.register(patch::ApplyPatchTool);
    // Shell & scope-gated HTTP
    reg.register(shell::RunCommandTool);
    reg.register(http::HttpRequestTool);
    // Binary & reverse engineering
    reg.register(binary::BinaryInspectTool);
    reg.register(binary::BinaryDisasmTool);
    // Dedicated authorized AppSec & auditing suite
    reg.register(security::ScopeCheckTool);
    reg.register(security::HttpSecurityHeadersTool);
    reg.register(security::JwtInspectTool);
    reg.register(security::SecretScanTool);
    reg.register(security::RouteAuditTool);
    reg.register(security::JsBundleInspectTool);
    reg.register(security::OsvAuditTool);
    reg.register(security::CveCweLookupTool);
    reg.register(security::MemorySearchTool);
    reg.register(crate::reports::cvss::CvssScoreTool);
    // Findings, automatic report drafting & separate-branch Git fix queue
    reg.register(findings::RecordFindingTool);
    reg.register(findings::DraftFindingReportTool);
    reg.register(findings::QueueGitFixTool);
    // Orchestration: isolated subagents, finding retester, skill crystallization, OPPLAN
    reg.register(orchestration::SpawnSubagentTool);
    reg.register(orchestration::RetestFindingTool);
    reg.register(orchestration::CrystallizeSkillTool);
    reg.register(orchestration::UpdatePlanTool);
    // MiniMax-style JavaScript parallel read-only tool batcher
    reg.register(ParallelJsExecTool);
    reg
}
