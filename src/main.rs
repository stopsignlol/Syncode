use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use clap::{Parser, Subcommand};

use syncode::bridge::run_connect_bridge;
use syncode::config::{AgentMode, ByokProvider, EffortLevel, PermissionMode, SynCodeConfig};
use syncode::engine::AgentSession;
use syncode::engine::memory::MemoryStore;
use syncode::engine::worklog::WorklogStore;
use syncode::error::{Result, SynCodeError};
use syncode::git::checkpoints::{list_checkpoints, rewind_checkpoint};
use syncode::git::{drop_queued_fix, merge_queued_fix, revert_merged_fix};
use syncode::local_models::hardware::scan_system_hardware;
use syncode::local_models::hf::search_hf_models;
use syncode::local_models::manager::load_installed_models;
use syncode::mcp::{
    McpServerConfig, load_plugin_configs, register_mcp_plugins, remove_plugin_config,
    upsert_plugin_config,
};
use syncode::provider::LlmProvider;
use syncode::provider::local::LocalOpenAiProvider;
use syncode::provider::openai_compat::OpenAiCompatProvider;
use syncode::provider::syntax::SyntaxProvider;
use syncode::reports::render_finding_report;
use syncode::skills::load_all_skills;
use syncode::tools::default_registry;
use syncode::tools::fs::build_repo_map;
use syncode::web::serve_local_ui;

#[derive(Parser)]
#[command(
    name = "syncode",
    version,
    about = "Lightweight open-source Rust agent harness for Syntax.rip — deep bug fixing, authorized security auditing, reverse engineering, MCP plugins, and isolated Git fix queues."
)]
struct Cli {
    /// Workspace root directory (defaults to current directory)
    #[arg(long, global = true)]
    workspace: Option<PathBuf>,

    /// Model slug routed via Syntax.rip (e.g. anthropic/claude-sonnet-4.6, deepseek/deepseek-v3.2, z-ai/glm-5)
    #[arg(long, global = true, env = "SYNTAX_MODEL")]
    model: Option<String>,

    /// API provider: syntax (default), openrouter, or custom:<id>
    #[arg(long, global = true, env = "SYNCODE_PROVIDER")]
    provider: Option<String>,

    /// Optional custom OpenAI-compatible base URL (e.g. https://api.together.xyz/v1)
    #[arg(long, global = true)]
    custom_url: Option<String>,

    /// Optional API key override for OpenRouter or custom OpenAI-compatible provider
    #[arg(long, global = true)]
    api_key: Option<String>,

    /// Optional pass-through provider if you attached your own DeepSeek or GLM key on Syntax.rip
    #[arg(long, global = true)]
    byok: Option<String>,

    /// Reasoning & autonomy effort: light, medium, high, extra_high, ultra, persistent
    #[arg(long, global = true)]
    effort: Option<String>,

    /// Tool permission mode: ask (review mutations/shell/network) or turbo (autonomous)
    #[arg(long, global = true)]
    permission: Option<String>,

    /// Max model context window tokens (16000..1000000)
    #[arg(long, global = true)]
    max_context: Option<usize>,

    /// Custom startup instructions sealed into the byte-identical prefix
    #[arg(long, global = true)]
    startup_prompt: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a single non-interactive objective or audit
    Audit {
        /// Mode: general, bugs, security, reverse, malware
        #[arg(long, default_value = "bugs")]
        mode: String,
        /// Optional path to a scope policy brief to pin in the byte-identical prefix
        #[arg(long)]
        scope: Option<PathBuf>,
        /// Comma-separated authorized hostnames for HTTP tools (e.g. "api.example.com,*.example.com")
        #[arg(long)]
        allow_hosts: Option<String>,
        /// Prompt / objective
        prompt: String,
    },
    /// Interactive terminal session with byte-identical prefix caching & Ask-mode approvals
    Chat {
        #[arg(long, default_value = "general")]
        mode: String,
        #[arg(long)]
        scope: Option<PathBuf>,
        #[arg(long)]
        allow_hosts: Option<String>,
    },
    /// Launch the local Trace-dark Web Workspace + Findings, Memory, Skills/MCP & Git Fix Queue UI
    Serve {
        #[arg(long, default_value_t = 8787)]
        port: u16,
        /// Open the default browser automatically after binding
        #[arg(long, default_value_t = false)]
        open: bool,
    },
    /// Connect this local machine directly to the syntax.rip/app/ Web Chat
    Connect {
        #[arg(long, default_value = "https://syntax.rip")]
        url: String,
        #[arg(long)]
        token: String,
    },
    /// List verified findings in the local workspace ledger
    Findings,
    /// Draft a submission-ready Markdown report (PoC + remediation) for a finding ID
    Report {
        /// Finding ID (e.g. fnd_...)
        finding_id: String,
    },
    /// Manage isolated separate-branch Git fixes (list, merge, drop, revert)
    Fixes {
        #[command(subcommand)]
        action: FixAction,
    },
    /// Search passive claude-mem workspace memory observations
    Memory {
        /// Optional search filter
        query: Option<String>,
    },
    /// List built-in and workspace skills (.syncode/skills/*.md)
    Skills,
    /// Manage external MCP stdio plugins (.syncode/plugins.json)
    Plugins {
        #[command(subcommand)]
        action: PluginAction,
    },
    /// Scan GPU/CPU/RAM hardware, search Hugging Face GGUF models, and list local models
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// List or 1-click rewind per-turn workspace checkpoints
    Checkpoints {
        #[command(subcommand)]
        action: CheckpointAction,
    },
    /// Check local toolchain (git, disassemblers, Syntax API key, plugins)
    Doctor,
}

#[derive(Subcommand)]
enum ModelAction {
    /// Scan host GPU, VRAM, CPU, RAM, disk, and local runtimes
    Scan,
    /// Search Hugging Face GGUF models
    Search { query: String },
    /// List installed local GGUF models
    List,
}

#[derive(Subcommand)]
enum CheckpointAction {
    List,
    Rewind { id: String },
}

#[derive(Subcommand)]
enum FixAction {
    List,
    Merge { id: String },
    Drop { id: String },
    Revert { id: String },
}

#[derive(Subcommand)]
enum PluginAction {
    List,
    Add {
        name: String,
        command: String,
        args: Vec<String>,
    },
    Remove {
        name: String,
    },
}

fn build_config(
    cli: &Cli,
    worklog: Option<&WorklogStore>,
    allow_hosts: Option<&str>,
) -> Result<SynCodeConfig> {
    let ws = match &cli.workspace {
        Some(p) => p.clone(),
        None => std::env::current_dir()?,
    };
    let mut cfg = SynCodeConfig::for_workspace(ws);
    if let Some(store) = worklog
        && let Ok(saved) = store.load_settings()
    {
        cfg.apply_settings(&saved);
    }
    if let Some(m) = &cli.model {
        cfg.model = m.clone();
    }
    if let Some(p) = &cli.provider {
        cfg.active_provider = p.trim().to_string();
    }
    if let Some(key) = &cli.api_key {
        cfg.openrouter_api_key = Some(key.clone());
        cfg.api_key = Some(key.clone());
    }
    if let Some(url) = &cli.custom_url {
        let id = "cli".to_string();
        cfg.active_provider = format!("custom:{id}");
        cfg.custom_providers.push(syncode::config::CustomProviderConfig {
            id,
            name: "CLI Custom".into(),
            base_url: url.clone(),
            api_key: cli.api_key.clone().unwrap_or_default(),
            default_model: cfg.model.clone(),
        });
    }
    if let Some(b) = &cli.byok {
        cfg.byok_provider = match b.trim().to_ascii_lowercase().as_str() {
            "deepseek" => Some(ByokProvider::Deepseek),
            "glm" | "z-ai" | "zai" => Some(ByokProvider::Glm),
            _ => None,
        };
    }
    if let Some(eff) = &cli.effort {
        cfg.effort = EffortLevel::parse(eff)?;
        cfg.max_rounds = cfg.effort.max_rounds_per_epoch();
    }
    if let Some(perm) = &cli.permission {
        cfg.permission_mode = PermissionMode::parse(perm)?;
    }
    if let Some(ctx) = cli.max_context {
        cfg.context_window_tokens = ctx.clamp(16_000, 1_000_000);
    }
    if let Some(sp) = &cli.startup_prompt {
        cfg.custom_startup_prompt = sp.clone();
    }
    if let Some(hosts) = allow_hosts {
        cfg.allowed_hosts = hosts
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }
    Ok(cfg)
}

fn build_cli_provider(cfg: &SynCodeConfig) -> Result<Arc<dyn LlmProvider>> {
    if cfg.model.starts_with("local/") {
        let installed = load_installed_models(&cfg.local_models_path())
            .into_iter()
            .find(|m| m.id == cfg.model)
            .ok_or_else(|| {
                SynCodeError::Config(format!("local model '{}' is not installed", cfg.model))
            })?;
        let ep = format!("http://127.0.0.1:{}/v1/chat/completions", installed.port);
        return Ok(Arc::new(LocalOpenAiProvider::new(ep, installed.id)?));
    }
    let prov = cfg.active_provider.trim();
    if prov.eq_ignore_ascii_case("openrouter") {
        let key = cfg
            .openrouter_api_key
            .clone()
            .or_else(|| std::env::var("OPENROUTER_API_KEY").ok())
            .unwrap_or_default();
        return Ok(Arc::new(OpenAiCompatProvider::openrouter(key)?));
    }
    if let Some(custom_id) = prov.strip_prefix("custom:") {
        let found = cfg
            .custom_providers
            .iter()
            .find(|p| p.id == custom_id)
            .ok_or_else(|| {
                SynCodeError::Config(format!("custom provider '{custom_id}' not found"))
            })?;
        let key = if found.api_key.trim().is_empty() {
            None
        } else {
            Some(found.api_key.clone())
        };
        return Ok(Arc::new(OpenAiCompatProvider::custom(&found.base_url, key)?));
    }
    Ok(Arc::new(SyntaxProvider::from_config(cfg)?))
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_target(false)
        .init();

    if let Err(err) = run().await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let cli = Cli::parse();

    match &cli.command {
        Commands::Doctor => {
            let cfg = build_config(&cli, None, None)?;
            let plugins = load_plugin_configs(&cfg.plugins_path()).unwrap_or_default();
            let skills = load_all_skills(&cfg.skills_dir());
            println!("SynCode Doctor");
            println!("  workspace     : {}", cfg.workspace.display());
            println!("  syntax_url    : {}", cfg.syntax_url);
            println!("  model         : {}", cfg.model);
            println!("  effort        : {}", cfg.effort.as_str());
            println!("  permission    : {}", cfg.permission_mode.as_str());
            println!("  max_context   : {}", cfg.context_window_tokens);
            println!("  skills loaded : {}", skills.len());
            println!("  mcp plugins   : {}", plugins.len());
            println!(
                "  SYNTAX_API_KEY: {}",
                if cfg.api_key.is_some() {
                    "configured"
                } else {
                    "missing (set SYNTAX_API_KEY)"
                }
            );
            for tool in ["git", "rg", "llvm-objdump", "objdump"] {
                let ok = Command::new(tool).arg("--version").output().is_ok();
                println!("  {tool:<14}: {}", if ok { "ok" } else { "not installed" });
            }
            Ok(())
        }
        Commands::Findings => {
            let cfg = build_config(&cli, None, None)?;
            let store = WorklogStore::open(&cfg.db_path())?;
            let findings = store.list_findings()?;
            if findings.is_empty() {
                println!("No verified findings recorded yet.");
            } else {
                for f in findings {
                    println!(
                        "[{}] {:<8} {:<13} {} @ {} (evidence:{})",
                        f.id, f.severity, f.kind, f.title, f.location, f.evidence_hash
                    );
                }
            }
            Ok(())
        }
        Commands::Report { finding_id } => {
            let cfg = build_config(&cli, None, None)?;
            let store = WorklogStore::open(&cfg.db_path())?;
            let finding = store
                .get_finding(finding_id)?
                .ok_or_else(|| SynCodeError::Config(format!("finding '{finding_id}' not found")))?;
            let fix = store.find_fix_for_finding(finding_id)?;
            println!("{}", render_finding_report(&finding, fix.as_ref()));
            Ok(())
        }
        Commands::Memory { query } => {
            let cfg = build_config(&cli, None, None)?;
            let mem = MemoryStore::open(&cfg.db_path())?;
            let rows = mem.search(query.as_deref().unwrap_or(""), 30)?;
            if rows.is_empty() {
                println!("No workspace memory observations found.");
            } else {
                for m in rows {
                    println!(
                        "[{}] ({} | hits={}) {} — {}",
                        m.id, m.category, m.relevance_hits, m.title, m.detail
                    );
                }
            }
            Ok(())
        }
        Commands::Skills => {
            let cfg = build_config(&cli, None, None)?;
            for sk in load_all_skills(&cfg.skills_dir()) {
                let kind = if sk.builtin { "built-in" } else { "custom" };
                println!("- {:<22} [{:<8}] {}", sk.name, kind, sk.description);
            }
            Ok(())
        }
        Commands::Plugins { action } => {
            let cfg = build_config(&cli, None, None)?;
            let path = cfg.plugins_path();
            match action {
                PluginAction::List => {
                    let list = load_plugin_configs(&path)?;
                    if list.is_empty() {
                        println!("No MCP stdio plugins configured in {}", path.display());
                    } else {
                        for p in list {
                            println!(
                                "- {} [{}] => {} {}",
                                p.name,
                                if p.enabled { "enabled" } else { "disabled" },
                                p.command,
                                p.args.join(" ")
                            );
                        }
                    }
                }
                PluginAction::Add {
                    name,
                    command,
                    args,
                } => {
                    upsert_plugin_config(
                        &path,
                        McpServerConfig {
                            name: name.clone(),
                            command: command.clone(),
                            args: args.clone(),
                            env: BTreeMap::new(),
                            enabled: true,
                        },
                    )?;
                    println!("Saved MCP plugin '{name}' in {}.", path.display());
                }
                PluginAction::Remove { name } => {
                    let removed = remove_plugin_config(&path, name)?;
                    if removed {
                        println!("Removed MCP plugin '{name}'.");
                    } else {
                        println!("MCP plugin '{name}' was not found.");
                    }
                }
            }
            Ok(())
        }
        Commands::Models { action } => {
            let cfg = build_config(&cli, None, None)?;
            match action {
                ModelAction::Scan => {
                    let hw = scan_system_hardware(Some(&cfg.bin_dir()), Some(&cfg.models_dir()));
                    println!("SynCode Hardware Scan");
                    println!("  OS / Arch : {} / {}", hw.os, hw.arch);
                    println!("  CPU       : {} ({} threads)", hw.cpu_name, hw.cpu_threads);
                    println!(
                        "  RAM       : {:.1} GiB total ({:.1} GiB available)",
                        hw.ram_total_bytes as f64 / 1073741824.0,
                        hw.ram_available_bytes as f64 / 1073741824.0
                    );
                    if hw.gpus.is_empty() {
                        println!("  GPU       : none detected (CPU mode)");
                    } else {
                        for g in &hw.gpus {
                            println!(
                                "  GPU       : {} [{}, {:.1} GiB VRAM]",
                                g.name,
                                g.backend,
                                g.vram_total_bytes as f64 / 1073741824.0
                            );
                        }
                    }
                    println!("  Backend   : {}", hw.recommended_backend);
                    println!(
                        "  Runtimes  : {}",
                        if hw.detected_runtimes.is_empty() {
                            "none (auto-provisions llama-server)".to_string()
                        } else {
                            hw.detected_runtimes.join(", ")
                        }
                    );
                }
                ModelAction::Search { query } => {
                    let list = search_hf_models(query, 12).await?;
                    if list.is_empty() {
                        println!("No Hugging Face models matched '{query}'.");
                    } else {
                        for m in list {
                            println!(
                                "- {:<52} [{}] downloads={} likes={}",
                                m.repo_id,
                                if m.has_gguf_tag { "GGUF" } else { "repo" },
                                m.downloads,
                                m.likes
                            );
                        }
                    }
                }
                ModelAction::List => {
                    let list = load_installed_models(&cfg.local_models_path());
                    if list.is_empty() {
                        println!("No local models installed yet. Run `syncode serve` -> Local Models (HF).");
                    } else {
                        for m in list {
                            println!(
                                "- {} ({}) {:.2} GiB [{} · ngl={}]",
                                m.id,
                                m.quant,
                                m.size_bytes as f64 / 1073741824.0,
                                m.backend,
                                m.gpu_layers
                            );
                        }
                    }
                }
            }
            Ok(())
        }
        Commands::Checkpoints { action } => {
            let cfg = build_config(&cli, None, None)?;
            match action {
                CheckpointAction::List => {
                    let list = list_checkpoints(&cfg.workspace, 25);
                    if list.is_empty() {
                        println!("No checkpoints recorded yet.");
                    } else {
                        for cp in list {
                            println!(
                                "[{}] {} ({} file(s))",
                                cp.id,
                                cp.label,
                                cp.files.len()
                            );
                        }
                    }
                }
                CheckpointAction::Rewind { id } => {
                    let restored = rewind_checkpoint(&cfg.workspace, id)?;
                    println!("Rewound checkpoint {id}. Restored: {}", restored.join(", "));
                }
            }
            Ok(())
        }
        Commands::Fixes { action } => {
            let cfg = build_config(&cli, None, None)?;
            let store = WorklogStore::open(&cfg.db_path())?;
            match action {
                FixAction::List => {
                    let fixes = store.list_queued_fixes()?;
                    if fixes.is_empty() {
                        println!("No queued Git fixes yet.");
                    } else {
                        for fx in fixes {
                            println!(
                                "[{}] {:<8} {:<8} {} ({} -> {})",
                                fx.id, fx.status, fx.severity, fx.title, fx.branch_name, fx.base_branch
                            );
                        }
                    }
                }
                FixAction::Merge { id } => {
                    let fx = merge_queued_fix(&cfg.workspace, &store, id)?;
                    println!("Merged {} ({}) into {}.", fx.id, fx.branch_name, fx.base_branch);
                }
                FixAction::Drop { id } => {
                    let fx = drop_queued_fix(&cfg.workspace, &store, id)?;
                    println!("Dropped queued branch {} ({}).", fx.branch_name, fx.id);
                }
                FixAction::Revert { id } => {
                    let fx = revert_merged_fix(&cfg.workspace, &store, id)?;
                    println!("Reverted merged fix {} on {}.", fx.id, fx.base_branch);
                }
            }
            Ok(())
        }
        Commands::Serve { port, open } => {
            let cfg = build_config(&cli, None, None)?;
            if *open {
                let url = format!("http://127.0.0.1:{port}/");
                if cfg!(windows) {
                    let _ = Command::new("cmd").args(["/C", "start", "", &url]).spawn();
                } else if cfg!(target_os = "macos") {
                    let _ = Command::new("open").arg(&url).spawn();
                } else {
                    let _ = Command::new("xdg-open").arg(&url).spawn();
                }
            }
            serve_local_ui(cfg, *port).await
        }
        Commands::Connect { url, token } => {
            let cfg = build_config(&cli, None, None)?;
            run_connect_bridge(&cfg, url, token).await
        }
        Commands::Audit {
            mode,
            scope,
            allow_hosts,
            prompt,
        } => {
            let base = build_config(&cli, None, None)?;
            let worklog = Arc::new(WorklogStore::open(&base.db_path())?);
            let memory = Arc::new(MemoryStore::open(&base.db_path())?);
            let cfg = build_config(&cli, Some(&worklog), allow_hosts.as_deref())?;
            let agent_mode = AgentMode::parse(mode)?;
            let scope_text = match scope {
                Some(p) => Some(fs::read_to_string(p)?),
                None => None,
            };
            let repo_map = build_repo_map(&cfg.workspace, 180);
            let provider = build_cli_provider(&cfg)?;
            let mut registry = default_registry();
            let _ = register_mcp_plugins(&cfg.plugins_path(), &mut registry).await;
            let mut session = AgentSession::new(
                cfg,
                agent_mode,
                provider,
                Arc::new(registry),
                worklog,
                memory,
                scope_text.as_deref(),
                Some(&repo_map),
            );
            let mut outcome = session.run_turn(prompt.clone()).await?;
            while let Some(pending) = &outcome.pending_approval {
                eprintln!(
                    "\n[Ask mode] Approve tool '{}' with args {}? [y/N]: ",
                    pending.tool_name, pending.arguments
                );
                let mut ans = String::new();
                io::stdin().read_line(&mut ans)?;
                let approved = matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes");
                outcome = session.resolve_approval(approved).await?;
            }
            println!("{}", outcome.final_answer);
            eprintln!(
                "\n[syncode] effort={} epochs={} rounds={} tools={} js_batches={} dedup={} diet_saved_tok={} prefix={} cache_hit={:.1}%",
                outcome.effort.as_str(),
                outcome.epochs_executed,
                outcome.rounds_executed,
                outcome.tool_calls_executed,
                outcome.parallel_js_batches,
                outcome.deduplicated_calls,
                outcome.tokens_saved_by_diet,
                outcome.telemetry.prefix_hash,
                outcome.telemetry.hit_ratio() * 100.0
            );
            Ok(())
        }
        Commands::Chat {
            mode,
            scope,
            allow_hosts,
        } => {
            let base = build_config(&cli, None, None)?;
            let worklog = Arc::new(WorklogStore::open(&base.db_path())?);
            let memory = Arc::new(MemoryStore::open(&base.db_path())?);
            let cfg = build_config(&cli, Some(&worklog), allow_hosts.as_deref())?;
            let agent_mode = AgentMode::parse(mode)?;
            let scope_text = match scope {
                Some(p) => Some(fs::read_to_string(p)?),
                None => None,
            };
            let repo_map = build_repo_map(&cfg.workspace, 180);
            let provider = build_cli_provider(&cfg)?;
            let mut registry = default_registry();
            let _ = register_mcp_plugins(&cfg.plugins_path(), &mut registry).await;
            let mut session = AgentSession::new(
                cfg,
                agent_mode,
                provider,
                Arc::new(registry),
                worklog,
                memory,
                scope_text.as_deref(),
                Some(&repo_map),
            );
            println!(
                "SynCode ({} · {} · {}) · prefix={} · type /exit to quit",
                agent_mode.as_str(),
                session.config().effort.as_str(),
                session.config().permission_mode.as_str(),
                session.prefix_hash()
            );
            let stdin = io::stdin();
            let mut line = String::new();
            loop {
                print!("\nsyncode> ");
                io::stdout().flush()?;
                line.clear();
                if stdin.read_line(&mut line)? == 0 {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == "/exit" || trimmed == "/quit" {
                    break;
                }
                let mut outcome = session.run_turn(trimmed.to_string()).await?;
                while let Some(pending) = &outcome.pending_approval {
                    print!(
                        "\n[Ask mode] Approve tool '{}' ({})? [y/N]: ",
                        pending.tool_name, pending.arguments
                    );
                    io::stdout().flush()?;
                    let mut ans = String::new();
                    stdin.read_line(&mut ans)?;
                    let approved = matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes");
                    outcome = session.resolve_approval(approved).await?;
                }
                println!("\n{}", outcome.final_answer);
                eprintln!(
                    "[cache {:.1}% · {} rounds · {} tools · {} js · {} dedup · {} diet tok]",
                    outcome.telemetry.hit_ratio() * 100.0,
                    outcome.rounds_executed,
                    outcome.tool_calls_executed,
                    outcome.parallel_js_batches,
                    outcome.deduplicated_calls,
                    outcome.tokens_saved_by_diet
                );
            }
            Ok(())
        }
    }
}
