use serde_json::{Value, json};

use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};
use crate::skills::save_custom_skill;
use crate::tools::{Tool, ToolContext};

/// Claude Code + MiniMax Bunny-inspired isolated subagent worker.
/// Intercepted and executed by `AgentSession` in a fresh, bounded context window so
/// deep codebase searches or hypothesis checks never bloat the coordinator's prompt.
pub struct SpawnSubagentTool;

impl Tool for SpawnSubagentTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "spawn_subagent".into(),
            description: "Delegate a focused read-only investigation (code search, trace, architecture check, or triage) to an isolated subagent with its own clean context window. Returns only the concise verified summary so the main context stays lean.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "role": { "type": "string", "description": "Short specialist role, e.g. 'Auth Boundary Researcher' or 'Race Condition Auditor'" },
                    "task": { "type": "string", "description": "Clear, self-contained task description and exact questions to answer" },
                    "max_rounds": { "type": "integer", "default": 8 }
                },
                "required": ["role", "task"]
            }),
        }
    }

    fn execute<'a>(&'a self, _args: Value, _ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            Err(SynCodeError::Tool {
                tool: "spawn_subagent".into(),
                message: "spawn_subagent must be dispatched through AgentSession".into(),
            })
        })
    }
}

/// Artex (`retester.go`) + SWIFT-inspired independent finding verification pass.
/// Intercepted by `AgentSession` to spin up an isolated verification run that outputs
/// a strict 3-way verdict: `reproduced`, `fixed`, or `inconclusive`.
pub struct RetestFindingTool;

impl Tool for RetestFindingTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "retest_finding".into(),
            description: "Launch an independent, isolated verification pass against a recorded finding ID. Produces a strict verdict (`reproduced`, `fixed`, or `inconclusive`) and updates finding disposition when verified fixed.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "finding_id": { "type": "string", "description": "Finding ID (e.g. fnd_...) to retest" },
                    "notes": { "type": "string", "description": "Optional supplementary verification context or target details" }
                },
                "required": ["finding_id"]
            }),
        }
    }

    fn execute<'a>(&'a self, _args: Value, _ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            Err(SynCodeError::Tool {
                tool: "retest_finding".into(),
                message: "retest_finding must be dispatched through AgentSession".into(),
            })
        })
    }
}

/// Hermes Agent + Google Harness² procedural skill crystallization tool.
/// Distills a proven multi-step debugging/audit playbook into `.syncode/skills/<name>.md`.
pub struct CrystallizeSkillTool;

impl Tool for CrystallizeSkillTool {
    fn read_only(&self) -> bool {
        false
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "crystallize_skill".into(),
            description: "Save a verified, reusable multi-step audit or debugging procedure as a workspace skill (.syncode/skills/<name>.md) so future sessions benefit automatically.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Kebab-case skill name, e.g. 'axum-auth-checklist'" },
                    "body": { "type": "string", "description": "Concise Markdown procedure playbook" }
                },
                "required": ["name", "body"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let name = args["name"].as_str().unwrap_or("").trim();
            let body = args["body"].as_str().unwrap_or("").trim();
            if name.len() < 3 || body.len() < 20 {
                return Err(SynCodeError::Tool {
                    tool: "crystallize_skill".into(),
                    message: "provide a skill name (>=3 chars) and concise Markdown playbook (>=20 chars)".into(),
                });
            }
            let skills_dir = ctx.workspace.join(".syncode").join("skills");
            let saved = save_custom_skill(&skills_dir, name, body)?;
            let _ = ctx.memory.observe(
                "skill",
                &format!("Crystallized skill: {}", saved.name),
                &saved.description,
                &["skill", &saved.name],
            );
            Ok(format!(
                "Crystallized reusable skill '{}' into .syncode/skills/{}.md.",
                saved.name, saved.name
            ))
        })
    }
}

/// Optional Decepticon-inspired lightweight OPPLAN checklist updater (never forced every turn).
pub struct UpdatePlanTool;

impl Tool for UpdatePlanTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "update_plan".into(),
            description: "Optionally record or update a high-level OPPLAN objective/phase in the workspace live checklist (use sparingly at major milestones, not every turn).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Short stable step ID (e.g. 'auth-routes')" },
                    "phase": { "type": "string", "description": "Phase label (e.g. 'recon', 'audit', 'verify', 'patch')" },
                    "title": { "type": "string" },
                    "status": { "type": "string", "enum": ["pending", "in_progress", "done", "blocked"] },
                    "evidence": { "type": "string", "default": "" }
                },
                "required": ["id", "phase", "title", "status"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let id = args["id"].as_str().unwrap_or("").trim();
            let phase = args["phase"].as_str().unwrap_or("audit").trim();
            let title = args["title"].as_str().unwrap_or("").trim();
            let status = args["status"].as_str().unwrap_or("in_progress").trim();
            let evidence = args["evidence"].as_str().unwrap_or("").trim();
            if id.is_empty() || title.is_empty() {
                return Err(SynCodeError::Tool {
                    tool: "update_plan".into(),
                    message: "id and title are required".into(),
                });
            }
            ctx.worklog
                .upsert_plan_step(id, phase, title, status, evidence)?;
            Ok(format!("OPPLAN updated: [{status}] ({phase}) {title}"))
        })
    }
}
