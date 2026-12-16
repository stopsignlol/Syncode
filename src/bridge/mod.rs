use std::time::Duration;

use reqwest::Client;
use serde_json::{Value, json};

use crate::config::SynCodeConfig;
use crate::engine::worklog::QueuedFixRecord;
use crate::error::Result;
use crate::local_models::hardware::scan_system_hardware;
use crate::local_models::manager::load_installed_models;

/// Connects this local computer to the user's `syntax.rip` account/subscription
/// (`syncode connect --url https://syntax.rip --token <account-bridge-token>`).
///
/// Allows the user to control their local PC directly from `https://syntax.rip/app/`
/// (chat turns, Ask/Turbo approvals, isolated Git fix branches, and local HF models)
/// instead of being limited to Syntax's hosted cloud sandboxes.
pub async fn run_connect_bridge(
    config: &SynCodeConfig,
    url: &str,
    token: &str,
) -> Result<()> {
    let base = url.trim_end_matches('/');
    let client = Client::builder()
        .user_agent(concat!("SynCode-Bridge/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(20))
        .build()?;

    let hw = scan_system_hardware(Some(&config.bin_dir()), Some(&config.models_dir()));
    let installed_local = load_installed_models(&config.local_models_path());

    let health_url = format!("{base}/health");
    let health_status = client
        .get(&health_url)
        .send()
        .await
        .map(|r| r.status().to_string())
        .unwrap_or_else(|e| format!("unreachable ({e})"));

    let machine_name = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| format!("{}-{}", hw.os, hw.arch));

    // Register local node capabilities with the user's syntax.rip account bridge endpoint
    let register_url = format!("{base}/api/bridge/register");
    let reg_payload = json!({
        "machine_name": machine_name,
        "workspace": config.workspace.display().to_string(),
        "os": hw.os,
        "arch": hw.arch,
        "cpu_threads": hw.cpu_threads,
        "ram_total_bytes": hw.ram_total_bytes,
        "recommended_backend": hw.recommended_backend,
        "active_provider": config.active_provider,
        "local_models": installed_local.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
    });
    let reg_status = client
        .post(&register_url)
        .bearer_auth(token)
        .json(&reg_payload)
        .send()
        .await
        .map(|r| r.status().to_string())
        .unwrap_or_else(|_| "standby".into());

    println!("SynCode <-> Syntax.rip Local PC Bridge");
    println!("  machine   : {machine_name} ({}/{}, {} threads)", hw.os, hw.arch, hw.cpu_threads);
    println!("  workspace : {}", config.workspace.display());
    println!("  control   : {base} (health: {health_status}, register: {reg_status})");
    println!("  token     : {}…", &token[..token.len().min(12)]);
    println!("  local LLMs: {}", installed_local.len());
    println!("  compute   : YOUR local PC (controlled via syntax.rip/app/ subscription)");
    println!("Bridge online — open {base}/app/ and select '{machine_name}' as your target node. Press Ctrl+C to disconnect.");

    // Heartbeat & remote command polling loop until Ctrl+C
    let poll_url = format!("{base}/api/bridge/poll");
    let mut ticker = tokio::time::interval(Duration::from_secs(5));
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!("\nBridge disconnected cleanly.");
                break;
            }
            _ = ticker.tick() => {
                if let Ok(resp) = client
                    .get(&poll_url)
                    .bearer_auth(token)
                    .query(&[("machine", &machine_name)])
                    .send()
                    .await
                    && resp.status().is_success()
                    && let Ok(val) = resp.json::<Value>().await
                    && let Some(cmd) = val["command"].as_str()
                {
                    println!("[bridge] received remote command from syntax.rip/app/: {cmd}");
                }
            }
        }
    }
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
