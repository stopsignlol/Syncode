use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use tempfile::tempdir;

use syncode::config::{AgentMode, EffortLevel, PermissionMode, SynCodeConfig, WorkspaceSettings};
use syncode::engine::AgentSession;
use syncode::engine::compaction::{
    diet_tool_calls_for_context, project_model_context, spill_if_large,
};
use syncode::engine::memory::MemoryStore;
use syncode::engine::parallel_js::{extract_fenced_js_batch, parse_js_tool_calls};
use syncode::engine::worklog::WorklogStore;
use syncode::error::Result;
use syncode::git::{merge_queued_fix, revert_merged_fix};
use syncode::mcp::{
    McpServerConfig, load_plugin_configs, remove_plugin_config, upsert_plugin_config,
};
use syncode::provider::cache::{PrefixBuilder, PrefixInputs, model_supports_cache_control};
use syncode::provider::{
    BoxFuture, ChatMessage, CompletionRequest, CompletionResponse, LlmProvider, TokenUsage,
    ToolCall,
};
use syncode::reports::render_finding_report;
use syncode::skills::{load_all_skills, render_active_skills, save_custom_skill};
use syncode::tools::binary::{inspect_binary_bytes, shannon_entropy};
use syncode::tools::default_registry;
use syncode::tools::fs::resolve_workspace_path;
use syncode::tools::http::host_in_scope;
use syncode::tools::security::{
    audit_workspace_routes, inspect_js_source, inspect_jwt_token, parse_workspace_lockfiles,
    scan_workspace_secrets,
};

struct ScriptedProvider {
    turns: Vec<CompletionResponse>,
    idx: AtomicUsize,
}

impl LlmProvider for ScriptedProvider {
    fn complete<'a>(
        &'a self,
        _request: CompletionRequest,
    ) -> BoxFuture<'a, Result<CompletionResponse>> {
        Box::pin(async move {
            let i = self.idx.fetch_add(1, Ordering::SeqCst);
            Ok(self
                .turns
                .get(i)
                .cloned()
                .unwrap_or(CompletionResponse {
                    content: "done".into(),
                    tool_calls: Vec::new(),
                    usage: TokenUsage::default(),
                }))
        })
    }
}

#[test]
fn byte_identical_prefix_seals_startup_prompt_skills_and_memory() {
    let tools = default_registry().all_specs();
    let mut prefix = PrefixBuilder::seal(PrefixInputs {
        mode_prompt: "Static prompt",
        project_instructions: Some("### AGENTS.md\nAlways run cargo test."),
        custom_startup_prompt: Some("Always prove bugs with minimal repros."),
        active_skills_md: Some("### Skill: api-auth-audit\nVerify guards first."),
        memory_digest: Some("- [finding] Auth check missing"),
        parallel_js_enabled: true,
        pinned_scope: Some("scope: *.example.test"),
        pinned_repo_map: Some("src/main.rs"),
        tools: &tools,
        supports_cache_control: model_supports_cache_control("anthropic/claude-sonnet-4.6"),
    });

    assert!(prefix.sealed_system().contains("<project_instructions>"));

    assert!(prefix.sealed_system().contains("<custom_startup_prompt>"));
    assert!(prefix.sealed_system().contains("<active_skills>"));
    assert!(prefix.sealed_system().contains("<workspace_memory>"));
    assert!(prefix.sealed_system().contains("<parallel_js_batching>"));

    let wire1 = prefix.build_wire_messages(&[ChatMessage::user("turn 1")]);
    let wire2 = prefix.build_wire_messages(&[
        ChatMessage::user("turn 1"),
        ChatMessage::assistant("reply 1", Vec::new()),
        ChatMessage::user("turn 2"),
    ]);

    assert_eq!(wire1[0], wire2[0], "system prefix JSON must be byte-identical");
    let hash_before = prefix.prefix_hash().to_string();
    prefix.advance_epoch("Compacted summary");
    assert_ne!(hash_before, prefix.prefix_hash());
    assert_eq!(prefix.epoch(), 2);
}

#[test]
fn spill_to_file_compacts_large_tool_outputs() {
    let dir = tempdir().unwrap();
    let big: String = (1..=300)
        .map(|i| format!("line {i}: payload_data_0123456789_abcdef\n"))
        .collect();
    let (preview, artifact) = spill_if_large(dir.path(), "grep_search", &big, 1024).unwrap();
    assert!(artifact.is_some());
    assert!(preview.len() < big.len());
    assert!(preview.contains("omitted lines"));
    assert!(preview.contains("line 1:"));
    assert!(preview.contains("line 300:"));
}

#[test]
fn minimax_token_diet_strips_bulky_args_and_bounds_chat_history() {
    let huge_body = "x".repeat(2500);
    let call = ToolCall {
        id: "t1".into(),
        name: "write_file".into(),
        arguments: json!({ "path": "src/big.rs", "content": huge_body }),
    };
    let (slim, saved) = diet_tool_calls_for_context(std::slice::from_ref(&call));
    assert!(saved > 2000);
    assert_eq!(slim[0].arguments["path"], "src/big.rs");
    assert!(slim[0].arguments.get("content").is_none());

    let mut full = Vec::new();
    for i in 0..10 {
        full.push(ChatMessage::user(format!("turn {i}")));
        full.push(ChatMessage::assistant("checking", vec![call.clone()]));
        full.push(ChatMessage::tool_result(
            "t1",
            "write_file",
            "output_line_".repeat(80),
        ));
    }
    let (projected, stats) = project_model_context(&full, 12, 3);
    assert!(projected.len() <= 12);
    assert!(stats.omitted_old_turns > 0);
    assert!(stats.trimmed_tool_outputs > 0);
    assert!(stats.estimated_tokens_saved() > 200);
}

#[test]
fn parallel_js_parser_handles_promise_all_and_relaxed_objects() {
    let script = r#"
        // Batch independent workspace inspections
        await Promise.all([
            read_file_range({ path: 'src/auth.rs', start_line: 1, end_line: 40, }),
            grep_search({ pattern: "verify_token", max_matches: 20 }),
            repo_map(),
        ]);
    "#;
    let calls = parse_js_tool_calls(script).unwrap();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0].name, "read_file_range");
    assert_eq!(calls[0].arguments["path"], "src/auth.rs");
    assert_eq!(calls[0].arguments["start_line"], 1);
    assert_eq!(calls[1].name, "grep_search");
    assert_eq!(calls[1].arguments["pattern"], "verify_token");
    assert_eq!(calls[2].name, "repo_map");

    let fenced = "Let me check in parallel:\n```syncode-js\nawait Promise.all([repo_map()])\n```\n";
    assert!(extract_fenced_js_batch(fenced).is_some());
}

#[test]
fn workspace_path_guard_blocks_traversal_and_absolute_paths() {
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("ok.txt"), "hello").unwrap();
    assert!(resolve_workspace_path(dir.path(), "ok.txt").is_ok());
    assert!(resolve_workspace_path(dir.path(), "../escape.txt").is_err());
    assert!(resolve_workspace_path(dir.path(), "/etc/passwd").is_err());
}

#[test]
fn http_scope_gate_enforces_exact_and_wildcard_hosts() {
    let scope = vec!["api.acme.test".to_string(), "*.staging.acme.test".to_string()];
    assert!(host_in_scope("api.acme.test", &scope));
    assert!(host_in_scope("pay.staging.acme.test", &scope));
    assert!(!host_in_scope("evil.com", &scope));
    assert!(!host_in_scope("api.acme.test.evil.com", &scope));
    assert!(!host_in_scope("api.acme.test", &[]));
}

#[test]
fn security_audit_tools_inspect_jwt_secrets_routes_js_and_lockfiles() {
    // 1. Offline JWT hygiene check (`{"alg":"none","typ":"JWT"}.{"sub":"u1","password":"leak"}.`)
    let tok = "eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0.eyJzdWIiOiJ1MSIsInBhc3N3b3JkIjoibGVhayJ9.";
    let jwt_out = inspect_jwt_token(tok).unwrap();
    assert!(jwt_out.contains("alg='none'"));
    assert!(jwt_out.contains("Missing 'exp'"));
    assert!(jwt_out.contains("password"));

    // 2. Local workspace scanners: secrets, routes, JS bundle, lockfiles
    let dir = tempdir().unwrap();
    let ws = dir.path();
    fs::write(
        ws.join("config.ts"),
        "export const aws = 'AKIA1234567890ABCDEF';\nconst url = '/api/v1/admin/export';\nconst pub = process.env.NEXT_PUBLIC_API_HOST;\n//# sourceMappingURL=app.js.map\n",
    )
    .unwrap();
    fs::write(
        ws.join("server.ts"),
        "app.post('/api/billing/refund', async (req, res) => { return res.json({ ok: true }); });\napp.get('/api/me', requireAuth, async (req, res) => res.json({}));\n",
    )
    .unwrap();
    fs::write(
        ws.join("requirements.txt"),
        "flask==2.3.2\nrequests==2.31.0\n",
    )
    .unwrap();

    let secrets = scan_workspace_secrets(ws, 20);
    assert_eq!(secrets.len(), 1);
    assert!(secrets[0].contains("AWS Access Key ID"));
    assert!(
        !secrets[0].contains("AKIA1234567890ABCDEF"),
        "raw secret must be redacted"
    );

    let routes = audit_workspace_routes(ws, 20);
    assert_eq!(routes.len(), 2);
    assert!(routes.iter().any(|r| r.contains("/api/billing/refund") && r.contains("NOT_DETECTED")));
    assert!(routes.iter().any(|r| r.contains("/api/me") && r.contains("auth-guard:present")));

    let js_report = inspect_js_source("config.ts", &fs::read_to_string(ws.join("config.ts")).unwrap());
    assert!(js_report.contains("/api/v1/admin/export"));
    assert!(js_report.contains("NEXT_PUBLIC_API_HOST"));
    assert!(js_report.contains("app.js.map"));

    let locked = parse_workspace_lockfiles(ws);
    assert_eq!(locked.len(), 2);
    assert!(locked.iter().any(|p| p.ecosystem == "PyPI" && p.name == "flask"));
}

#[test]
fn claude_mem_skills_settings_and_mcp_configs_round_trip() {
    let dir = tempdir().unwrap();
    let cfg = SynCodeConfig::for_workspace(dir.path());

    // Memory dedup + search + prefix digest
    let mem = MemoryStore::open(&cfg.db_path()).unwrap();
    mem.observe("finding", "IDOR on /api/orders", "Missing owner check", &["auth", "idor"])
        .unwrap();
    mem.observe("finding", "IDOR on /api/orders", "Updated detail", &["auth"])
        .unwrap();
    let hits = mem.search("orders", 10).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].relevance_hits, 2);
    assert!(mem.build_prefix_digest(5, 500).contains("IDOR on /api/orders"));

    // Custom skills
    save_custom_skill(&cfg.skills_dir(), "rust-unsafe", "# Rust Unsafe Audit\nCheck invariants.")
        .unwrap();
    let all = load_all_skills(&cfg.skills_dir());
    assert!(all.iter().any(|s| s.name == "rust-unsafe" && !s.builtin));
    let rendered = render_active_skills(&cfg.skills_dir(), &["rust-unsafe".into()]);
    assert!(rendered.contains("Check invariants."));

    // Settings persistence
    let store = WorklogStore::open(&cfg.db_path()).unwrap();
    let settings = WorkspaceSettings {
        effort: EffortLevel::Persistent,
        permission_mode: PermissionMode::Ask,
        max_context_tokens: 200_000,
        custom_startup_prompt: "Cite file:line always.".into(),
        ..WorkspaceSettings::default()
    };
    store.save_settings(&settings).unwrap();
    let loaded = store.load_settings().unwrap();
    assert_eq!(loaded.effort, EffortLevel::Persistent);
    assert_eq!(loaded.permission_mode, PermissionMode::Ask);
    assert_eq!(loaded.max_context_tokens, 200_000);

    // MCP plugin config round-trip
    upsert_plugin_config(
        &cfg.plugins_path(),
        McpServerConfig {
            name: "ghidra".into(),
            command: "python".into(),
            args: vec!["ghidra_mcp.py".into()],
            env: BTreeMap::new(),
            enabled: true,
        },
    )
    .unwrap();
    let plugs = load_plugin_configs(&cfg.plugins_path()).unwrap();
    assert_eq!(plugs.len(), 1);
    assert_eq!(plugs[0].name, "ghidra");
    assert!(remove_plugin_config(&cfg.plugins_path(), "ghidra").unwrap());
    assert!(load_plugin_configs(&cfg.plugins_path()).unwrap().is_empty());
}

#[test]
fn binary_inspector_detects_elf_entropy_and_indicators() {
    let mut blob = vec![0u8; 128];
    blob[0..4].copy_from_slice(b"\x7fELF");
    blob[4] = 2; // 64-bit
    blob[5] = 1; // little endian
    blob[18] = 0x3e; // x86_64
    blob.extend_from_slice(b"VirtualAllocEx\0https://c2.example.invalid/beacon\0");
    let report = inspect_binary_bytes("sample.bin", &blob);
    assert_eq!(report.format, "ELF");
    assert_eq!(report.arch, "x86_64");
    assert!(report.overall_entropy > 0.0);
    assert!(
        report
            .suspicious_indicators
            .iter()
            .any(|s| s.contains("VirtualAllocEx"))
    );
    assert!(shannon_entropy(&[0u8; 64]) == 0.0);
}

#[tokio::test]
async fn ask_mode_pauses_for_human_approval_and_resumes_cleanly() {
    let dir = tempdir().unwrap();
    let ws = dir.path();
    fs::write(ws.join("note.txt"), "before\n").unwrap();

    let provider = Arc::new(ScriptedProvider {
        idx: AtomicUsize::new(0),
        turns: vec![
            // Turn 1: model requests a write_file (mutating tool -> must pause in Ask mode!)
            CompletionResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "w1".into(),
                    name: "write_file".into(),
                    arguments: json!({ "path": "note.txt", "content": "after_approved\n" }),
                }],
                usage: TokenUsage::default(),
            },
            // Turn 2: final answer after approval
            CompletionResponse {
                content: "Updated note.txt after approval.".into(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ],
    });

    let mut cfg = SynCodeConfig::for_workspace(ws);
    cfg.permission_mode = PermissionMode::Ask;
    let worklog = Arc::new(WorklogStore::open(&cfg.db_path()).unwrap());
    let memory = Arc::new(MemoryStore::open(&cfg.db_path()).unwrap());

    let mut session = AgentSession::new(
        cfg,
        AgentMode::General,
        provider,
        Arc::new(default_registry()),
        worklog,
        memory,
        None,
        None,
    );

    let paused = session.run_turn("Update note.txt").await.unwrap();
    let pending = paused.pending_approval.expect("Ask mode must pause before write_file");
    assert_eq!(pending.tool_name, "write_file");
    // File MUST remain untouched until approved
    assert_eq!(fs::read_to_string(ws.join("note.txt")).unwrap(), "before\n");

    let resumed = session.resolve_approval(true).await.unwrap();
    assert!(resumed.pending_approval.is_none());
    assert!(resumed.final_answer.contains("after approval"));
    assert_eq!(
        fs::read_to_string(ws.join("note.txt")).unwrap(),
        "after_approved\n"
    );
}

#[tokio::test]
async fn persistent_mode_and_parallel_js_batch_work_end_to_end() {
    let dir = tempdir().unwrap();
    let ws = dir.path();
    fs::write(ws.join("a.rs"), "fn alpha() -> i32 { 1 }\n").unwrap();
    fs::write(ws.join("b.rs"), "fn beta() -> i32 { 2 }\n").unwrap();

    // Configure max_rounds = 1 in Persistent mode so epoch 1 rolls cleanly into epoch 2!
    let provider = Arc::new(ScriptedProvider {
        idx: AtomicUsize::new(0),
        turns: vec![
            // Epoch 1, Round 1: JS parallel read of both files in one call
            CompletionResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "js1".into(),
                    name: "parallel_js_exec".into(),
                    arguments: json!({
                        "script": "await Promise.all([read_file_range({path: 'a.rs', start_line: 1, end_line: 10}), read_file_range({path: 'b.rs', start_line: 1, end_line: 10})])"
                    }),
                }],
                usage: TokenUsage::default(),
            },
            // Epoch 2, Round 1: completes autonomously
            CompletionResponse {
                content: "Both alpha() and beta() verified across persistent epochs.".into(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ],
    });

    let mut cfg = SynCodeConfig::for_workspace(ws);
    cfg.effort = EffortLevel::Persistent;
    cfg.max_rounds = 1;
    let worklog = Arc::new(WorklogStore::open(&cfg.db_path()).unwrap());
    let memory = Arc::new(MemoryStore::open(&cfg.db_path()).unwrap());

    let mut session = AgentSession::new(
        cfg,
        AgentMode::General,
        provider,
        Arc::new(default_registry()),
        worklog,
        Arc::clone(&memory),
        None,
        None,
    );

    let out = session.run_turn("Inspect a.rs and b.rs persistently").await.unwrap();
    assert_eq!(out.effort, EffortLevel::Persistent);
    assert_eq!(out.epochs_executed, 2);
    assert_eq!(out.parallel_js_batches, 1);
    assert_eq!(out.tool_calls_executed, 2);
    assert!(out.final_answer.contains("persistent epochs"));
    // Passive claude-mem captured the session outcome automatically
    assert!(!memory.search("persistent", 5).unwrap().is_empty());
}

#[tokio::test]
async fn full_agent_loop_deduplicates_calls_verifies_findings_drafts_report_and_queues_git_fix() {
    let dir = tempdir().unwrap();
    let ws = dir.path();

    let git = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(ws)
            .output()
            .expect("git installed");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    git(&["init", "-b", "main"]);
    git(&["config", "user.email", "test@syntax.rip"]);
    git(&["config", "user.name", "SynCode Test"]);
    fs::write(ws.join("auth.js"), "function check(u) { return true; }\n").unwrap();
    git(&["add", "auth.js"]);
    git(&["commit", "-m", "initial"]);

    let provider = Arc::new(ScriptedProvider {
        idx: AtomicUsize::new(0),
        turns: vec![
            // Round 1: read auth.js TWICE with identical args -> 2nd call hits dedup cache
            CompletionResponse {
                content: String::new(),
                tool_calls: vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "read_file_range".into(),
                        arguments: json!({ "path": "auth.js", "start_line": 1, "end_line": 20 }),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "read_file_range".into(),
                        arguments: json!({ "path": "auth.js", "start_line": 1, "end_line": 20 }),
                    },
                ],
                usage: TokenUsage {
                    prompt_tokens: 1000,
                    cached_tokens: 0,
                    completion_tokens: 80,
                    charged_micro_usd: 1500,
                },
            },
            // Round 2: record verified finding, patch auth.js, and queue isolated Git fix branch
            CompletionResponse {
                content: String::new(),
                tool_calls: vec![
                    ToolCall {
                        id: "c3".into(),
                        name: "record_finding".into(),
                        arguments: json!({
                            "kind": "vulnerability",
                            "severity": "critical",
                            "title": "Auth check unconditionally returns true",
                            "location": "auth.js:1",
                            "summary": "check(u) ignores user session validity.",
                            "proof": "check(null) === true in auth.js:1 allowing unauthenticated access"
                        }),
                    },
                    ToolCall {
                        id: "c4".into(),
                        name: "edit_file".into(),
                        arguments: json!({
                            "path": "auth.js",
                            "target": "return true;",
                            "replacement": "return Boolean(u && u.verified);"
                        }),
                    },
                    ToolCall {
                        id: "c5".into(),
                        name: "queue_git_fix".into(),
                        arguments: json!({
                            "kind": "vulnerability",
                            "severity": "critical",
                            "title": "Require verified user in check()",
                            "summary": "Prevents unauthenticated auth bypass in auth.js.",
                            "verification_log": "node -e assert(!check(null) && check({verified:true})) -> PASS",
                            "paths": ["auth.js"]
                        }),
                    },
                ],
                usage: TokenUsage {
                    prompt_tokens: 1400,
                    cached_tokens: 1000,
                    completion_tokens: 120,
                    charged_micro_usd: 900,
                },
            },
            // Round 3: final answer
            CompletionResponse {
                content: "Verified auth bypass and queued isolated fix branch.".into(),
                tool_calls: Vec::new(),
                usage: TokenUsage {
                    prompt_tokens: 1600,
                    cached_tokens: 1400,
                    completion_tokens: 40,
                    charged_micro_usd: 500,
                },
            },
        ],
    });

    let cfg = SynCodeConfig::for_workspace(ws);
    let worklog = Arc::new(WorklogStore::open(&cfg.db_path()).unwrap());
    let memory = Arc::new(MemoryStore::open(&cfg.db_path()).unwrap());
    let mut session = AgentSession::new(
        cfg,
        AgentMode::Bugs,
        provider,
        Arc::new(default_registry()),
        Arc::clone(&worklog),
        Arc::clone(&memory),
        None,
        Some("auth.js"),
    );

    let outcome = session.run_turn("Audit auth.js and queue a fix").await.unwrap();
    assert_eq!(outcome.rounds_executed, 3);
    assert_eq!(outcome.deduplicated_calls, 1);
    assert!(outcome.telemetry.hit_ratio() > 0.5);

    // Base branch `main` stays untouched until the operator explicitly merges!
    let main_text = fs::read_to_string(ws.join("auth.js")).unwrap();
    assert!(main_text.contains("return true;"));

    let findings = worklog.list_findings().unwrap();
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].severity, "critical");

    let fixes = worklog.list_queued_fixes().unwrap();
    assert_eq!(fixes.len(), 1);
    assert_eq!(fixes[0].status, "queued");
    assert!(fixes[0].branch_name.starts_with("syntax-rip/sec-"));

    // Automatic Markdown PoC + remediation report draft
    let md = render_finding_report(&findings[0], Some(&fixes[0]));
    assert!(md.contains("[CRITICAL] Auth check unconditionally returns true"));
    assert!(md.contains("Verified Proof of Concept / Reproduction"));
    assert!(md.contains(&fixes[0].branch_name));

    // Passive memory captured both finding and queued fix
    assert!(!memory.search("auth", 10).unwrap().is_empty());

    // Operator merges the isolated branch -> fix lands on main
    let merged = merge_queued_fix(ws, &worklog, &fixes[0].id).unwrap();
    assert_eq!(merged.status, "merged");
    assert!(fs::read_to_string(ws.join("auth.js")).unwrap().contains("u.verified"));

    // Operator 1-click reverts -> main returns cleanly to pre-merge state
    let reverted = revert_merged_fix(ws, &worklog, &fixes[0].id).unwrap();
    assert_eq!(reverted.status, "reverted");
    assert!(fs::read_to_string(ws.join("auth.js")).unwrap().contains("return true;"));
}

#[test]
fn codex_apply_patch_swift_cvss_outlines_hooks_and_checkpoints_work() {
    use syncode::engine::hooks::{HookDecision, builtin_guard_rules, evaluate_pre_tool_hooks};
    use syncode::engine::instructions::discover_project_instructions;
    use syncode::git::checkpoints::{
        capture_pre_edit, commit_checkpoint, render_checkpoint_diff, rewind_checkpoint,
    };
    use syncode::reports::cvss::evaluate_cvss_vector;
    use syncode::tools::fs::build_symbol_outline;
    use syncode::tools::patch::apply_codex_patch;

    let dir = tempdir().unwrap();
    let ws = dir.path();
    fs::write(ws.join("AGENTS.md"), "Run tests before finishing.\n").unwrap();
    fs::write(ws.join("app.rs"), "fn old_fn() -> i32 {\n    1\n}\n").unwrap();
    fs::write(ws.join("obsolete.txt"), "delete me\n").unwrap();

    // 1. Hierarchical AGENTS.md discovery
    let proj = discover_project_instructions(ws).unwrap();
    assert!(proj.contains("Run tests before finishing."));

    // 2. Per-turn checkpoint capture -> Codex multi-file apply_patch -> diff -> 1-click rewind
    let pre = capture_pre_edit(ws, &["app.rs".into(), "new.rs".into(), "obsolete.txt".into()]);
    let patch = concat!(
        "*** Begin Patch\n",
        "*** Update File: app.rs\n",
        "@@\n",
        " fn old_fn() -> i32 {\n",
        "-    1\n",
        "+    42\n",
        " }\n",
        "*** Add File: new.rs\n",
        "+pub fn added() {}\n",
        "*** Delete File: obsolete.txt\n",
        "*** End Patch\n"
    );
    let summary = apply_codex_patch(ws, patch).unwrap();
    assert_eq!(summary.updated, vec!["app.rs"]);
    assert_eq!(summary.added, vec!["new.rs"]);
    assert_eq!(summary.deleted, vec!["obsolete.txt"]);
    assert!(fs::read_to_string(ws.join("app.rs")).unwrap().contains("42"));
    assert!(ws.join("new.rs").exists());
    assert!(!ws.join("obsolete.txt").exists());

    let cp = commit_checkpoint(ws, "apply_patch test", pre)
        .unwrap()
        .unwrap();
    let diff = render_checkpoint_diff(&cp);
    assert!(diff.contains("-    1"));
    assert!(diff.contains("+    42"));

    rewind_checkpoint(ws, &cp.id).unwrap();
    assert!(fs::read_to_string(ws.join("app.rs")).unwrap().contains("1"));
    assert!(!ws.join("new.rs").exists());
    assert!(ws.join("obsolete.txt").exists());

    // 3. SWIFT V1 evenly sampled declaration outline
    let big_rs: String = (1..=60)
        .map(|i| format!("pub fn handler_{i}() {{}}\n"))
        .collect();
    let outline = build_symbol_outline(&big_rs, 10);
    assert_eq!(outline.len(), 10);
    assert_eq!(outline.first().unwrap().0, 1);
    assert_eq!(outline.last().unwrap().0, 60);

    // 4. SWIFT V2 exact CVSS 3.1 scoring + CVSS 4.0 validation
    let c31 = evaluate_cvss_vector("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H").unwrap();
    assert_eq!(c31.base_score, Some(9.8));
    assert_eq!(c31.severity.as_deref(), Some("critical"));

    let c40 = evaluate_cvss_vector(
        "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:N/SC:N/SI:N/SA:N",
    )
    .unwrap();
    assert_eq!(c40.version, "4.0");
    assert!(c40.base_score.is_none());

    // 5. Claude Code / Artex deterministic PreToolUse guard hooks + CWE lookup
    use syncode::tools::security::lookup_cwe_offline;
    let cwe = lookup_cwe_offline("CWE-639").unwrap();
    assert!(cwe.1.contains("IDOR"));

    let hooks = builtin_guard_rules();
    assert!(matches!(
        evaluate_pre_tool_hooks(&hooks, "run_command", &json!({ "command": "rm -rf /" })),
        HookDecision::Deny { .. }
    ));
    assert!(matches!(
        evaluate_pre_tool_hooks(
            &hooks,
            "run_command",
            &json!({ "command": "git push origin main --force" })
        ),
        HookDecision::Ask { .. }
    ));
}

#[test]
fn local_models_hardware_compatibility_hf_parser_and_loopback_guard() {
    use syncode::local_models::hardware::{GpuInfo, HardwareProfile, assess_gguf_compatibility};
    use syncode::local_models::hf::{extract_quant_tag, parse_gguf_tree_entries};
    use syncode::provider::local::LocalOpenAiProvider;

    let gib = 1024u64 * 1024 * 1024;
    let hw = HardwareProfile {
        os: "windows".into(),
        arch: "x86_64".into(),
        cpu_name: "Test Ryzen".into(),
        cpu_threads: 16,
        ram_total_bytes: 32 * gib,
        ram_available_bytes: 24 * gib,
        gpus: vec![GpuInfo {
            name: "RTX 4070".into(),
            vendor: "nvidia".into(),
            vram_total_bytes: 12 * gib,
            vram_free_bytes: 11 * gib,
            backend: "cuda".into(),
        }],
        disk_free_bytes: 200 * gib,
        recommended_backend: "cuda".into(),
        recommended_max_gguf_bytes: 16 * gib,
        detected_runtimes: vec!["llama-server".into()],
    };

    // 4B Q4_K_M (~2.6 GiB) fits cleanly inside 12 GiB VRAM
    let small = assess_gguf_compatibility(&hw, (26 * gib) / 10, 16_384);
    assert_eq!(small.tier, "gpu_optimal");
    assert_eq!(small.recommended_gpu_layers, 99);

    // 24 GiB GGUF spills into Hybrid GPU + RAM
    let med = assess_gguf_compatibility(&hw, 20 * gib, 16_384);
    assert_eq!(med.tier, "hybrid_gpu_ram");
    assert!(med.recommended_gpu_layers > 0);

    // 90 GiB GGUF flagged too_large
    let huge = assess_gguf_compatibility(&hw, 90 * gib, 16_384);
    assert_eq!(huge.tier, "too_large");

    // HF tree parser extracts quant tags & builds download URLs
    assert_eq!(extract_quant_tag("spark-2.6-4b-heretic-Q4_K_M.gguf"), "Q4_K_M");
    let tree = json!([
        { "path": "spark-2.6-4b-heretic-Q4_K_M.gguf", "lfs": { "size": 2700000000u64 } },
        { "path": "spark-2.6-4b-heretic-Q8_0.gguf", "lfs": { "size": 4500000000u64 } },
        { "path": "README.md", "size": 1024 }
    ]);
    let files = parse_gguf_tree_entries("org/spark-2.6-4b-heretic-GGUF", &tree, &hw, 16_384);
    assert_eq!(files.len(), 2);
    assert_eq!(files[0].quant, "Q4_K_M");
    assert_eq!(files[0].compatibility.tier, "gpu_optimal");

    // LocalOpenAiProvider strictly enforces loopback (blocks non-local cloud URLs!)
    assert!(LocalOpenAiProvider::new("http://127.0.0.1:8080/v1/chat/completions", "local/m").is_ok());
    assert!(LocalOpenAiProvider::new("https://api.openai.com/v1/chat/completions", "gpt-5").is_err());
}

#[tokio::test]
async fn subagent_retest_finding_and_side_question_preserve_main_context() {
    let dir = tempdir().unwrap();
    let ws = dir.path();
    fs::write(ws.join("lib.rs"), "pub fn safe() -> bool { true }\n").unwrap();

    let provider = Arc::new(ScriptedProvider {
        idx: AtomicUsize::new(0),
        turns: vec![
            // Main Turn 1: spawn isolated subagent + retest finding
            CompletionResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "sub1".into(),
                    name: "spawn_subagent".into(),
                    arguments: json!({
                        "role": "Code Inspector",
                        "task": "Check lib.rs return value"
                    }),
                }],
                usage: TokenUsage::default(),
            },
            // Subagent Turn 1: returns summary immediately
            CompletionResponse {
                content: "lib.rs:1 defines safe() returning true.".into(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
            // Main Turn 2: final answer
            CompletionResponse {
                content: "Subagent verified lib.rs:1 cleanly.".into(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
            // Side Question response (stateless, must not mutate session.history())
            CompletionResponse {
                content: "Side answer: safe() is in lib.rs:1.".into(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ],
    });

    let cfg = SynCodeConfig::for_workspace(ws);
    let worklog = Arc::new(WorklogStore::open(&cfg.db_path()).unwrap());
    let memory = Arc::new(MemoryStore::open(&cfg.db_path()).unwrap());
    assert!(memory.has_fts5(), "bundled SQLite should support FTS5");

    let mut session = AgentSession::new(
        cfg,
        AgentMode::General,
        provider,
        Arc::new(default_registry()),
        worklog,
        memory,
        None,
        None,
    );

    let out = session.run_turn("Inspect lib.rs with a subagent").await.unwrap();
    assert!(out.final_answer.contains("Subagent verified"));
    let hist_len = session.history().len();
    let side = session.ask_side_question("Where is safe()?").await.unwrap();
    assert!(side.contains("Side answer"));
    assert_eq!(
        session.history().len(),
        hist_len,
        "side question must never mutate main history or cache"
    );

    // Verify disabling subagents in settings hides spawn_subagent from the sealed tool contract
    let mut no_sub_cfg = SynCodeConfig::for_workspace(ws);
    no_sub_cfg.subagents_enabled = false;
    let worklog2 = Arc::new(WorklogStore::open(&no_sub_cfg.db_path()).unwrap());
    let memory2 = Arc::new(MemoryStore::open(&no_sub_cfg.db_path()).unwrap());
    let no_sub_session = AgentSession::new(
        no_sub_cfg,
        AgentMode::General,
        Arc::new(ScriptedProvider {
            idx: AtomicUsize::new(0),
            turns: Vec::new(),
        }),
        Arc::new(default_registry()),
        worklog2,
        memory2,
        None,
        None,
    );
    assert!(!no_sub_session.sealed_system().contains("spawn_subagent:"));
}

#[test]
fn openrouter_and_custom_openai_compatible_providers_validate_and_persist() {
    use syncode::config::CustomProviderConfig;
    use syncode::provider::openai_compat::{OpenAiCompatProvider, normalize_model_slug};

    assert_eq!(
        normalize_model_slug("https://openrouter.ai/~z-ai/glm-latest:free"),
        "~z-ai/glm-latest:free"
    );
    assert_eq!(
        normalize_model_slug("  ~z-ai/glm-latest:free  "),
        "~z-ai/glm-latest:free"
    );

    assert!(OpenAiCompatProvider::openrouter("".into()).is_err());
    let or = OpenAiCompatProvider::openrouter("sk-or-v1-test".into()).unwrap();
    assert_eq!(or.endpoint(), "https://openrouter.ai/api/v1/chat/completions");

    let custom = OpenAiCompatProvider::custom("https://api.together.xyz/v1/", Some("k".into())).unwrap();
    assert_eq!(custom.endpoint(), "https://api.together.xyz/v1/chat/completions");

    let dir = tempdir().unwrap();
    let cfg = SynCodeConfig::for_workspace(dir.path());
    let store = WorklogStore::open(&cfg.db_path()).unwrap();
    let settings = WorkspaceSettings {
        active_provider: "custom:together".into(),
        openrouter_api_key: "sk-or-v1-saved".into(),
        custom_providers: vec![CustomProviderConfig {
            id: "together".into(),
            name: "Together".into(),
            base_url: "https://api.together.xyz/v1".into(),
            api_key: "tok".into(),
            default_model: "meta-llama/Llama-3.3-70B".into(),
        }],
        ..WorkspaceSettings::default()
    };
    store.save_settings(&settings).unwrap();
    let loaded = store.load_settings().unwrap();
    assert_eq!(loaded.active_provider, "custom:together");
    assert_eq!(loaded.openrouter_api_key, "sk-or-v1-saved");
    assert_eq!(loaded.custom_providers.len(), 1);
}
