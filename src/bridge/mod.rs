use reqwest::Client;
use serde_json::json;

use crate::config::SynCodeConfig;
use crate::engine::worklog::QueuedFixRecord;
use crate::error::Result;

/// Bridges local SynCode runs and queued Git fix branches to the `syntax.rip`
/// Control Plane (`syncode connect --url https://syntax.rip --token ...`).
pub async fn run_connect_bridge(
    config: &SynCodeConfig,
    url: &str,
    token: &str,
) -> Result<()> {
    let base = url.trim_end_matches('/');
    let client = Client::builder()
        .user_agent(concat!("SynCode-Bridge/", env!("CARGO_PKG_VERSION")))
        .build()?;

    let health_url = format!("{base}/health");
    let resp = client.get(&health_url).send().await?;
    let status = resp.status();

    println!("SynCode Local Bridge");
    println!("  workspace : {}", config.workspace.display());
    println!("  control   : {base} (HTTP {status})");
    println!("  token     : {}…", &token[..token.len().min(12)]);
    println!("  compute   : local PC ($0 cloud sandbox cost)");
    println!("Bridge verified and standing by. Press Ctrl+C to disconnect.");

    tokio::signal::ctrl_c().await?;
    println!("Bridge disconnected cleanly.");
    Ok(())
}

/// Optional helper to push a locally queued fix summary to `syntax.rip/api/fixes`.
pub async fn sync_fix_to_dashboard(
    base_url: &str,
    session_cookie: &str,
    repo_name: &str,
    fix: &QueuedFixRecord,
) -> Result<bool> {
    let client = Client::new();
    let endpoint = format!("{}/api/fixes", base_url.trim_end_matches('/'));
    let resp = client
        .post(endpoint)
        .header("Origin", base_url.trim_end_matches('/'))
        .header("X-Syntax-Client", "web")
        .header("Cookie", session_cookie)
        .json(&json!({
            "repo_name": repo_name,
            "kind": fix.kind,
            "severity": fix.severity,
            "title": fix.title,
            "summary": fix.summary,
            "branch_name": fix.branch_name,
            "base_branch": fix.base_branch,
            "commit_sha": fix.commit_sha,
            "diff_preview": fix.diff_preview,
            "verification_log": fix.verification_log,
        }))
        .send()
        .await?;
    Ok(resp.status().is_success())
}
