use std::fs;

use chrono::Utc;
use serde_json::{Value, json};

use crate::engine::worklog::Finding;
use crate::error::{Result, SynCodeError};
use crate::git::{QueueFixInput, queue_isolated_fix};
use crate::provider::cache::short_sha256;
use crate::provider::{BoxFuture, ToolSpec};
use crate::reports::render_finding_report;
use crate::tools::{Tool, ToolContext};

/// Evidence-gated findings recorder (SWIFT v2 verification discipline).
/// Refuses speculative findings that lack a concrete location and proof.
pub struct RecordFindingTool;

impl Tool for RecordFindingTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "record_finding".into(),
            description: "Record a verified bug or security vulnerability into the SynCode findings ledger. Rejects speculative claims without concrete location and reproducible proof.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["bug", "vulnerability"] },
                    "severity": { "type": "string", "enum": ["critical", "high", "medium", "low"] },
                    "title": { "type": "string" },
                    "location": { "type": "string", "description": "Exact file:line, endpoint, or binary offset" },
                    "summary": { "type": "string" },
                    "proof": { "type": "string", "description": "Verbatim reproduction output, failing test, or request/response proof" },
                    "status": {
                        "type": "string",
                        "enum": ["pending_verification", "verified", "fixed", "reported", "deployed", "dismissed"],
                        "default": "verified"
                    }
                },
                "required": ["kind", "severity", "title", "location", "summary", "proof"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let kind = args["kind"].as_str().unwrap_or("");
            let severity = args["severity"].as_str().unwrap_or("");
            let title = args["title"].as_str().unwrap_or("").trim();
            let location = args["location"].as_str().unwrap_or("").trim();
            let summary = args["summary"].as_str().unwrap_or("").trim();
            let proof = args["proof"].as_str().unwrap_or("").trim();

            if !matches!(kind, "bug" | "vulnerability") {
                return Err(SynCodeError::Tool {
                    tool: "record_finding".into(),
                    message: "kind must be 'bug' or 'vulnerability'".into(),
                });
            }
            if !matches!(severity, "critical" | "high" | "medium" | "low") {
                return Err(SynCodeError::Tool {
                    tool: "record_finding".into(),
                    message: "severity must be critical, high, medium, or low".into(),
                });
            }
            if title.len() < 6 || location.len() < 3 || proof.len() < 16 {
                return Err(SynCodeError::Tool {
                    tool: "record_finding".into(),
                    message: "evidence gate rejected finding: provide concrete location and at least 16 chars of reproducible proof".into(),
                });
            }

            let ts = Utc::now().timestamp_millis();
            let evidence_hash = short_sha256(format!("{location}\n{proof}").as_bytes());
            let id = format!("fnd_{}", short_sha256(format!("{ts}:{title}").as_bytes()));
            let status_raw = args["status"].as_str().unwrap_or("verified").trim();
            let status = if matches!(
                status_raw,
                "pending_verification" | "verified" | "fixed" | "reported" | "deployed" | "dismissed"
            ) {
                status_raw.to_string()
            } else {
                "verified".to_string()
            };
            let finding = Finding {
                id: id.clone(),
                kind: kind.to_string(),
                severity: severity.to_string(),
                title: title.to_string(),
                location: location.to_string(),
                summary: summary.to_string(),
                proof: proof.to_string(),
                evidence_hash: evidence_hash.clone(),
                branch_name: None,
                status,
                created_at: ts,
            };

            ctx.worklog.insert_finding(&finding)?;
            // Passive claude-mem observation capture (zero LLM bookkeeping turns)
            let _ = ctx.memory.observe(
                "finding",
                title,
                &format!("{severity} {kind} at {location}: {summary}"),
                &[kind, severity, location],
            );

            Ok(format!(
                "Recorded verified finding {id} ({severity} {kind}) at {location} [evidence:{evidence_hash}]. Use `draft_finding_report` with finding_id='{id}' to generate a submission-ready Markdown writeup."
            ))
        })
    }
}

/// Automatically drafts a structured Markdown triage/remediation report for a verified finding.
pub struct DraftFindingReportTool;

impl Tool for DraftFindingReportTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "draft_finding_report".into(),
            description: "Generate a submission-ready Markdown report (summary, root cause, verified reproduction, and remediation diff/branch) for a recorded finding ID.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "finding_id": { "type": "string", "description": "Finding ID returned by record_finding (e.g. fnd_...)" },
                    "save_artifact": { "type": "boolean", "default": true }
                },
                "required": ["finding_id"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let finding_id = args["finding_id"].as_str().unwrap_or("").trim();
            let save = args["save_artifact"].as_bool().unwrap_or(true);

            let finding = ctx
                .worklog
                .get_finding(finding_id)?
                .ok_or_else(|| SynCodeError::Tool {
                    tool: "draft_finding_report".into(),
                    message: format!("finding '{finding_id}' not found"),
                })?;

            let linked_fix = ctx.worklog.find_fix_for_finding(finding_id)?;
            let report = render_finding_report(&finding, linked_fix.as_ref());

            if save {
                let _ = fs::create_dir_all(&ctx.artifacts_dir);
                let out_path = ctx.artifacts_dir.join(format!("report-{}.md", finding.id));
                let _ = fs::write(&out_path, &report);
            }

            Ok(report)
        })
    }
}

pub struct QueueGitFixTool;

impl Tool for QueueGitFixTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "queue_git_fix".into(),
            description: "Commit current verified workspace edits onto an isolated syntax-rip/fix-* branch, switch cleanly back to the base branch, and queue it for independent merge or 1-click undo.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "finding_id": { "type": "string" },
                    "kind": { "type": "string", "enum": ["bug", "vulnerability"] },
                    "severity": { "type": "string", "enum": ["critical", "high", "medium", "low"] },
                    "title": { "type": "string" },
                    "summary": { "type": "string" },
                    "verification_log": { "type": "string", "description": "Test or build output proving the fix works" },
                    "paths": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["kind", "severity", "title", "summary", "verification_log"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let kind = args["kind"].as_str().unwrap_or("bug");
            let severity = args["severity"].as_str().unwrap_or("medium");
            let title = args["title"].as_str().unwrap_or("").trim();
            let summary = args["summary"].as_str().unwrap_or("").trim();
            let verification_log = args["verification_log"].as_str().unwrap_or("").trim();
            let finding_id = args["finding_id"].as_str();
            let paths: Vec<String> = args["paths"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default();

            if title.len() < 4 || verification_log.is_empty() {
                return Err(SynCodeError::Tool {
                    tool: "queue_git_fix".into(),
                    message: "title and non-empty verification_log are required before queuing a fix branch".into(),
                });
            }

            let record = queue_isolated_fix(
                &ctx.workspace,
                &ctx.worklog,
                QueueFixInput {
                    finding_id,
                    kind,
                    severity,
                    title,
                    summary,
                    verification_log,
                    paths: &paths,
                },
            )?;

            // Passive claude-mem observation capture
            let _ = ctx.memory.observe(
                "fix",
                title,
                &format!(
                    "Queued isolated branch '{}' ({}): {}",
                    record.branch_name, record.commit_sha, summary
                ),
                &[kind, severity, &record.branch_name],
            );

            Ok(format!(
                "Queued isolated fix {} on branch '{}' (commit {}) -> base '{}'. Merge or undo anytime via `syncode fixes` or syntax.rip Dashboard.",
                record.id, record.branch_name, record.commit_sha, record.base_branch
            ))
        })
    }
}
