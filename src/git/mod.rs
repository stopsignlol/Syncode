pub mod checkpoints;

use std::path::Path;
use std::process::Command;

use chrono::Utc;

use crate::engine::worklog::{QueuedFixRecord, WorklogStore};
use crate::error::{Result, SynCodeError};
use crate::provider::cache::short_sha256;

fn run_git(workspace: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(workspace)
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    if !out.status.success() {
        return Err(SynCodeError::Git(format!(
            "git {} failed: {}",
            args.join(" "),
            stderr.trim()
        )));
    }
    Ok(stdout)
}

fn slugify(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 32 {
            break;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "patch".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn current_branch(workspace: &Path) -> Result<String> {
    let name = run_git(workspace, &["rev-parse", "--abbrev-ref", "HEAD"])?;
    Ok(name.trim().to_string())
}

pub struct QueueFixInput<'a> {
    pub finding_id: Option<&'a str>,
    pub kind: &'a str,
    pub severity: &'a str,
    pub title: &'a str,
    pub summary: &'a str,
    pub verification_log: &'a str,
    pub paths: &'a [String],
}

/// Isolates the current working-tree modifications onto a dedicated
/// `syntax-rip/fix-*` (or `syntax-rip/sec-*`) branch, commits them there,
/// captures the unified diff, switches back to the base branch cleanly, and
/// stores the queued fix record in the worklog so the user can merge or undo
/// each fix independently.
pub fn queue_isolated_fix(
    workspace: &Path,
    worklog: &WorklogStore,
    input: QueueFixInput<'_>,
) -> Result<QueuedFixRecord> {
    let base_branch = current_branch(workspace)?;
    if base_branch == "HEAD" || base_branch.is_empty() {
        return Err(SynCodeError::Git(
            "cannot queue isolated fix from detached HEAD; checkout a base branch first".into(),
        ));
    }

    let status = run_git(workspace, &["status", "--porcelain"])?;
    if status.trim().is_empty() {
        return Err(SynCodeError::Git(
            "no modified or untracked files to commit on fix branch".into(),
        ));
    }

    let now_ms = Utc::now().timestamp_millis();
    let id_hash = short_sha256(format!("{now_ms}:{}", input.title).as_bytes());
    let fix_id = format!("fix_{}", &id_hash[..8]);
    let prefix = if input.kind == "vulnerability" { "sec" } else { "fix" };
    let branch_name = format!(
        "syntax-rip/{prefix}-{}-{}",
        &id_hash[..6],
        slugify(input.title)
    );

    run_git(workspace, &["checkout", "-b", &branch_name])?;

    let commit_result: Result<(String, String)> = (|| {
        if input.paths.is_empty() {
            run_git(workspace, &["add", "-A", "--", ".", ":!.syncode"])?;
        } else {
            let mut add_args = vec!["add", "--"];
            for p in input.paths {
                add_args.push(p.as_str());
            }
            run_git(workspace, &add_args)?;
        }

        let commit_msg = format!(
            "[syntax.rip] {}: {}\n\n{}",
            input.kind, input.title, input.summary
        );
        run_git(workspace, &["commit", "-m", &commit_msg])?;
        let sha = run_git(workspace, &["rev-parse", "--short", "HEAD"])?
            .trim()
            .to_string();
        let diff = run_git(
            workspace,
            &["diff", &format!("{base_branch}..{branch_name}")],
        )?;
        Ok((sha, diff))
    })();

    // Always return cleanly to the base branch so subsequent fixes stay isolated.
    let _ = run_git(workspace, &["checkout", &base_branch]);

    let (commit_sha, diff_full) = commit_result?;
    let diff_preview: String = diff_full.chars().take(12_000).collect();

    let record = QueuedFixRecord {
        id: fix_id,
        finding_id: input.finding_id.map(ToString::to_string),
        kind: input.kind.to_string(),
        severity: input.severity.to_string(),
        title: input.title.to_string(),
        summary: input.summary.to_string(),
        branch_name,
        base_branch,
        commit_sha,
        diff_preview,
        verification_log: input.verification_log.chars().take(4_000).collect(),
        status: "queued".to_string(),
        created_at: now_ms,
    };

    worklog.insert_queued_fix(&record)?;
    Ok(record)
}

pub fn merge_queued_fix(workspace: &Path, worklog: &WorklogStore, fix_id: &str) -> Result<QueuedFixRecord> {
    let mut fix = worklog
        .get_fix(fix_id)?
        .ok_or_else(|| SynCodeError::Git(format!("queued fix '{fix_id}' not found")))?;
    if fix.status != "queued" {
        return Err(SynCodeError::Git(format!(
            "fix '{fix_id}' has status '{}' and cannot be merged",
            fix.status
        )));
    }
    run_git(workspace, &["checkout", &fix.base_branch])?;
    run_git(
        workspace,
        &[
            "merge",
            "--no-ff",
            &fix.branch_name,
            "-m",
            &format!("Merge {} ({})", fix.branch_name, fix.title),
        ],
    )?;
    let merge_sha = run_git(workspace, &["rev-parse", "--short", "HEAD"])?
        .trim()
        .to_string();
    fix.commit_sha = merge_sha;
    fix.status = "merged".to_string();
    worklog.update_fix_status(fix_id, "merged")?;
    Ok(fix)
}

pub fn drop_queued_fix(workspace: &Path, worklog: &WorklogStore, fix_id: &str) -> Result<QueuedFixRecord> {
    let mut fix = worklog
        .get_fix(fix_id)?
        .ok_or_else(|| SynCodeError::Git(format!("queued fix '{fix_id}' not found")))?;
    let _ = run_git(workspace, &["checkout", &fix.base_branch]);
    let _ = run_git(workspace, &["branch", "-D", &fix.branch_name]);
    fix.status = "dropped".to_string();
    worklog.update_fix_status(fix_id, "dropped")?;
    Ok(fix)
}

pub fn revert_merged_fix(workspace: &Path, worklog: &WorklogStore, fix_id: &str) -> Result<QueuedFixRecord> {
    let mut fix = worklog
        .get_fix(fix_id)?
        .ok_or_else(|| SynCodeError::Git(format!("queued fix '{fix_id}' not found")))?;
    if fix.status != "merged" {
        return Err(SynCodeError::Git(format!(
            "fix '{fix_id}' is '{}' (only merged fixes can be reverted)",
            fix.status
        )));
    }
    run_git(workspace, &["checkout", &fix.base_branch])?;
    run_git(workspace, &["revert", "--no-edit", "-m", "1", "HEAD"])?;
    fix.status = "reverted".to_string();
    worklog.update_fix_status(fix_id, "reverted")?;
    Ok(fix)
}
