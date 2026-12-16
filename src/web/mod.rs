use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Json};
use axum::routing::{delete, get, post};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::Mutex;

use crate::config::{AgentMode, SynCodeConfig, WorkspaceSettings};
use crate::engine::AgentSession;
use crate::engine::hooks::{HookRule, load_hook_rules, save_user_hook_rules};
use crate::engine::memory::MemoryStore;
use crate::engine::worklog::WorklogStore;
use crate::error::Result;
use crate::git::checkpoints::{
    list_checkpoints, load_checkpoint, render_checkpoint_diff, rewind_checkpoint,
};
use crate::git::{drop_queued_fix, merge_queued_fix, revert_merged_fix};
use crate::local_models::hardware::scan_system_hardware;
use crate::local_models::hf::{list_hf_gguf_files, search_hf_models};
use crate::local_models::manager::{DownloadRequest, LocalModelManager};
use crate::mcp::{
    McpServerConfig, load_plugin_configs, register_mcp_plugins, remove_plugin_config,
    upsert_plugin_config,
};
use crate::provider::LlmProvider;
use crate::provider::local::LocalOpenAiProvider;
use crate::provider::openai_compat::OpenAiCompatProvider;
use crate::provider::syntax::SyntaxProvider;
use crate::reports::render_finding_report;
use crate::skills::{load_all_skills, save_custom_skill};
use crate::tools::default_registry;
use crate::tools::fs::build_repo_map;

const LOCAL_UI_HTML: &str = include_str!("ui.html");
const LOGO_PNG: &[u8] = include_bytes!("../../assets/logo.png");
const ICON_PNG: &[u8] = include_bytes!("../../assets/icon.png");

async fn asset_logo() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "image/png")], LOGO_PNG)
}

async fn asset_icon() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "image/png")], ICON_PNG)
}

struct AppState {
    base_config: SynCodeConfig,
    worklog: Arc<WorklogStore>,
    memory: Arc<MemoryStore>,
    local_models: Arc<LocalModelManager>,
    session: Mutex<Option<AgentSession>>,
}

#[derive(Deserialize)]
struct ChatInput {
    prompt: String,
    mode: Option<String>,
    model: Option<String>,
}

#[derive(Deserialize)]
struct ApproveInput {
    approved: bool,
}

#[derive(Deserialize)]
struct SideQuestionInput {
    question: String,
}

#[derive(Deserialize)]
struct MemoryQuery {
    q: Option<String>,
}

#[derive(Deserialize)]
struct SearchQuery {
    q: Option<String>,
}

#[derive(Deserialize)]
struct RepoFilesQuery {
    repo: String,
}

#[derive(Deserialize)]
struct RemoveLocalModelInput {
    id: String,
}

#[derive(Deserialize)]
struct FindingStatusInput {
    status: String,
}

#[derive(Deserialize)]
struct SkillInput {
    name: String,
    body: String,
}

async fn index_html() -> Html<&'static str> {
    Html(LOCAL_UI_HTML)
}

async fn get_state(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let settings = state.worklog.load_settings().unwrap_or_default();
    let findings = state.worklog.list_findings().unwrap_or_default();
    let fixes = state.worklog.list_queued_fixes().unwrap_or_default();
    let metrics = state.worklog.latest_metrics().unwrap_or_default();
    let chat_turns = state.worklog.list_chat_turns(60).unwrap_or_default();
    let plan = state.worklog.list_plan_steps().unwrap_or_default();
    let checkpoints = list_checkpoints(&state.base_config.workspace, 25);
    let memory = state.memory.search("", 40).unwrap_or_default();
    let skills = load_all_skills(&state.base_config.skills_dir());
    let plugins = load_plugin_configs(&state.base_config.plugins_path()).unwrap_or_default();
    let hooks = load_hook_rules(&state.base_config.hooks_path());
    let local_installed = state.local_models.list_installed();
    let local_jobs = state.local_models.list_jobs().await;
    let pending_approval = state
        .session
        .lock()
        .await
        .as_ref()
        .and_then(AgentSession::pending_approval);

    Json(json!({
        "workspace": state.base_config.workspace.display().to_string(),
        "model": settings.model,
        "syntax_url": state.base_config.syntax_url,
        "settings": settings,
        "findings": findings,
        "fixes": fixes,
        "checkpoints": checkpoints,
        "plan": plan,
        "metrics": metrics,
        "chat_turns": chat_turns,
        "memory": memory,
        "skills": skills,
        "plugins": plugins,
        "hooks": hooks,
        "local_models": local_installed,
        "local_jobs": local_jobs,
        "pending_approval": pending_approval,
    }))
}

async fn resolve_provider(
    state: &AppState,
    cfg: &SynCodeConfig,
) -> Result<Arc<dyn LlmProvider>> {
    if cfg.model.starts_with("local/") {
        let (endpoint, served_model) = state
            .local_models
            .ensure_model_endpoint(&cfg.model)
            .await?;
        let local = LocalOpenAiProvider::new(endpoint, served_model)?;
        return Ok(Arc::new(local));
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
                crate::error::SynCodeError::Config(format!(
                    "custom provider '{custom_id}' not found in Settings"
                ))
            })?;
        let key = if found.api_key.trim().is_empty() {
            None
        } else {
            Some(found.api_key.clone())
        };
        return Ok(Arc::new(OpenAiCompatProvider::custom(&found.base_url, key)?));
    }

    let syntax = SyntaxProvider::from_config(cfg)?;
    Ok(Arc::new(syntax))
}

async fn post_chat(
    State(state): State<Arc<AppState>>,
    Json(input): Json<ChatInput>,
) -> impl IntoResponse {
    let mode = match input.mode.as_deref().map(AgentMode::parse) {
        Some(Ok(m)) => m,
        Some(Err(e)) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response();
        }
        None => AgentMode::Bugs,
    };

    let settings = state.worklog.load_settings().unwrap_or_default();
    let mut guard = state.session.lock().await;
    let needs_new = guard
        .as_ref()
        .map(|s| {
            s.mode != mode
                || s.config().effort != settings.effort
                || s.config().permission_mode != settings.permission_mode
                || s.config().model != settings.model
                || s.config().active_provider != settings.active_provider
        })
        .unwrap_or(true);

    if needs_new {
        let mut cfg = state.base_config.clone();
        cfg.apply_settings(&settings);
        if let Some(m) = input.model.filter(|s| !s.trim().is_empty()) {
            cfg.model = m;
        }
        let provider = match resolve_provider(&state, &cfg).await {
            Ok(p) => p,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": e.to_string() })),
                )
                    .into_response();
            }
        };
        let mut registry = default_registry();
        let _ = register_mcp_plugins(&cfg.plugins_path(), &mut registry).await;
        let repo_map = build_repo_map(&cfg.workspace, 160);
        let session = AgentSession::new(
            cfg,
            mode,
            provider,
            Arc::new(registry),
            Arc::clone(&state.worklog),
            Arc::clone(&state.memory),
            None,
            Some(&repo_map),
        );
        *guard = Some(session);
    }

    let session = guard.as_mut().expect("session initialized");
    match session.run_turn(input.prompt).await {
        Ok(outcome) => (StatusCode::OK, Json(json!(outcome))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn post_side_question(
    State(state): State<Arc<AppState>>,
    Json(input): Json<SideQuestionInput>,
) -> impl IntoResponse {
    let q = input.question.trim();
    if q.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "question cannot be empty" })),
        )
            .into_response();
    }
    let guard = state.session.lock().await;
    if let Some(session) = guard.as_ref() {
        return match session.ask_side_question(q).await {
            Ok(answer) => (StatusCode::OK, Json(json!({ "answer": answer }))).into_response(),
            Err(e) => (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response(),
        };
    }
    drop(guard);

    // If no active session exists yet, run a one-shot read-only side answer cleanly.
    let settings = state.worklog.load_settings().unwrap_or_default();
    let mut cfg = state.base_config.clone();
    cfg.apply_settings(&settings);
    let provider = match resolve_provider(&state, &cfg).await {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    };
    let repo_map = build_repo_map(&cfg.workspace, 120);
    let temp = AgentSession::new(
        cfg,
        AgentMode::General,
        provider,
        Arc::new(default_registry()),
        Arc::clone(&state.worklog),
        Arc::clone(&state.memory),
        None,
        Some(&repo_map),
    );
    match temp.ask_side_question(q).await {
        Ok(answer) => (StatusCode::OK, Json(json!({ "answer": answer }))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn post_approve(
    State(state): State<Arc<AppState>>,
    Json(input): Json<ApproveInput>,
) -> impl IntoResponse {
    let mut guard = state.session.lock().await;
    let Some(session) = guard.as_mut() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "no active session awaiting approval" })),
        )
            .into_response();
    };
    match session.resolve_approval(input.approved).await {
        Ok(outcome) => (StatusCode::OK, Json(json!(outcome))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn post_session_reset(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut guard = state.session.lock().await;
    *guard = None;
    (StatusCode::OK, Json(json!({ "ok": true })))
}

async fn get_settings(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let settings = state.worklog.load_settings().unwrap_or_default();
    Json(settings)
}

async fn put_settings(
    State(state): State<Arc<AppState>>,
    Json(settings): Json<WorkspaceSettings>,
) -> impl IntoResponse {
    if let Err(e) = state.worklog.save_settings(&settings) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response();
    }
    let mut guard = state.session.lock().await;
    *guard = None;
    (StatusCode::OK, Json(json!({ "settings": settings }))).into_response()
}

async fn get_hooks(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let hooks = load_hook_rules(&state.base_config.hooks_path());
    Json(json!({ "hooks": hooks }))
}

async fn put_hooks(
    State(state): State<Arc<AppState>>,
    Json(rules): Json<Vec<HookRule>>,
) -> impl IntoResponse {
    match save_user_hook_rules(&state.base_config.hooks_path(), &rules) {
        Ok(()) => {
            let mut guard = state.session.lock().await;
            *guard = None;
            (StatusCode::OK, Json(json!({ "hooks": rules }))).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn get_checkpoints(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let list = list_checkpoints(&state.base_config.workspace, 30);
    Json(json!({ "checkpoints": list }))
}

async fn get_checkpoint_diff(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match load_checkpoint(&state.base_config.workspace, &id) {
        Ok(cp) => (
            StatusCode::OK,
            Json(json!({ "id": cp.id, "diff": render_checkpoint_diff(&cp) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn post_checkpoint_rewind(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match rewind_checkpoint(&state.base_config.workspace, &id) {
        Ok(files) => (StatusCode::OK, Json(json!({ "restored": files }))).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn get_skills(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let skills = load_all_skills(&state.base_config.skills_dir());
    Json(json!({ "skills": skills }))
}

async fn post_skill(
    State(state): State<Arc<AppState>>,
    Json(input): Json<SkillInput>,
) -> impl IntoResponse {
    match save_custom_skill(&state.base_config.skills_dir(), &input.name, &input.body) {
        Ok(skill) => {
            let mut settings = state.worklog.load_settings().unwrap_or_default();
            if !settings
                .active_skills
                .iter()
                .any(|s| s.eq_ignore_ascii_case(&skill.name))
            {
                settings.active_skills.push(skill.name.clone());
                let _ = state.worklog.save_settings(&settings);
            }
            let mut guard = state.session.lock().await;
            *guard = None;
            (StatusCode::OK, Json(json!({ "skill": skill }))).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn get_memory(
    State(state): State<Arc<AppState>>,
    Query(q): Query<MemoryQuery>,
) -> impl IntoResponse {
    let items = state
        .memory
        .search(q.q.as_deref().unwrap_or(""), 50)
        .unwrap_or_default();
    Json(json!({ "observations": items }))
}

async fn delete_memory(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match state.memory.delete(&id) {
        Ok(removed) => (StatusCode::OK, Json(json!({ "deleted": removed }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn get_plugins(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let plugins = load_plugin_configs(&state.base_config.plugins_path()).unwrap_or_default();
    Json(json!({ "plugins": plugins }))
}

async fn post_plugin(
    State(state): State<Arc<AppState>>,
    Json(cfg): Json<McpServerConfig>,
) -> impl IntoResponse {
    match upsert_plugin_config(&state.base_config.plugins_path(), cfg) {
        Ok(plugins) => {
            let mut guard = state.session.lock().await;
            *guard = None;
            (StatusCode::OK, Json(json!({ "plugins": plugins }))).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn delete_plugin(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> impl IntoResponse {
    match remove_plugin_config(&state.base_config.plugins_path(), &name) {
        Ok(deleted) => {
            let mut guard = state.session.lock().await;
            *guard = None;
            (StatusCode::OK, Json(json!({ "deleted": deleted }))).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn post_finding_status(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(input): Json<FindingStatusInput>,
) -> impl IntoResponse {
    let status = input.status.trim();
    if !matches!(
        status,
        "pending_verification" | "verified" | "fixed" | "reported" | "deployed" | "dismissed"
    ) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid finding status" })),
        )
            .into_response();
    }
    match state.worklog.update_finding_status(&id, status) {
        Ok(true) => (StatusCode::OK, Json(json!({ "id": id, "status": status }))).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("finding '{id}' not found") })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn get_finding_report(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match state.worklog.get_finding(&id) {
        Ok(Some(finding)) => {
            let linked = state.worklog.find_fix_for_finding(&id).unwrap_or(None);
            let markdown = render_finding_report(&finding, linked.as_ref());
            (
                StatusCode::OK,
                Json(json!({ "finding_id": id, "markdown": markdown })),
            )
                .into_response()
        }
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("finding '{id}' not found") })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn post_fix_action(
    State(state): State<Arc<AppState>>,
    Path((id, action)): Path<(String, String)>,
) -> impl IntoResponse {
    let res = match action.as_str() {
        "merge" => merge_queued_fix(&state.base_config.workspace, &state.worklog, &id),
        "drop" => drop_queued_fix(&state.base_config.workspace, &state.worklog, &id),
        "revert" => revert_merged_fix(&state.base_config.workspace, &state.worklog, &id),
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "invalid action (expected merge, drop, revert)" })),
            )
                .into_response();
        }
    };
    match res {
        Ok(fix) => (StatusCode::OK, Json(json!({ "fix": fix }))).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

// ---------- Local AI Models (Hardware Scan + Hugging Face + Auto-Setup) ----------

async fn get_local_hardware(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let bin_dir = state.local_models.bin_dir().to_path_buf();
    let models_dir = state.local_models.models_dir().to_path_buf();
    let hw = tokio::task::spawn_blocking(move || {
        scan_system_hardware(Some(&bin_dir), Some(&models_dir))
    })
    .await
    .unwrap_or_else(|_| scan_system_hardware(None, None));
    Json(hw)
}

async fn get_local_search(Query(q): Query<SearchQuery>) -> impl IntoResponse {
    let query = q.q.unwrap_or_default();
    match search_hf_models(&query, 15).await {
        Ok(models) => (StatusCode::OK, Json(json!({ "models": models }))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn get_local_files(
    State(state): State<Arc<AppState>>,
    Query(q): Query<RepoFilesQuery>,
) -> impl IntoResponse {
    let bin_dir = state.local_models.bin_dir().to_path_buf();
    let models_dir = state.local_models.models_dir().to_path_buf();
    let hw = tokio::task::spawn_blocking(move || {
        scan_system_hardware(Some(&bin_dir), Some(&models_dir))
    })
    .await
    .unwrap_or_else(|_| scan_system_hardware(None, None));

    let settings = state.worklog.load_settings().unwrap_or_default();
    match list_hf_gguf_files(&q.repo, &hw, settings.max_context_tokens.min(32_768)).await {
        Ok(files) => (StatusCode::OK, Json(json!({ "files": files, "hardware": hw }))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn post_local_download(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DownloadRequest>,
) -> impl IntoResponse {
    let bin_dir = state.local_models.bin_dir().to_path_buf();
    let models_dir = state.local_models.models_dir().to_path_buf();
    let hw = tokio::task::spawn_blocking(move || {
        scan_system_hardware(Some(&bin_dir), Some(&models_dir))
    })
    .await
    .unwrap_or_else(|_| scan_system_hardware(None, None));

    let job = state.local_models.start_download_and_setup(req, hw).await;
    (StatusCode::ACCEPTED, Json(json!({ "job": job })))
}

async fn get_local_jobs(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let jobs = state.local_models.list_jobs().await;
    let installed = state.local_models.list_installed();
    Json(json!({ "jobs": jobs, "installed": installed }))
}

async fn post_cancel_local_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    let ok = state.local_models.cancel_job(&id).await;
    (StatusCode::OK, Json(json!({ "cancelled": ok })))
}

async fn post_remove_local_model(
    State(state): State<Arc<AppState>>,
    Json(input): Json<RemoveLocalModelInput>,
) -> impl IntoResponse {
    match state.local_models.remove_installed(&input.id).await {
        Ok(removed) => (StatusCode::OK, Json(json!({ "removed": removed }))).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn serve_local_ui(config: SynCodeConfig, port: u16) -> Result<()> {
    let worklog = Arc::new(WorklogStore::open(&config.db_path())?);
    let memory = Arc::new(MemoryStore::open(&config.db_path())?);
    let local_models = Arc::new(LocalModelManager::new(
        config.models_dir(),
        config.bin_dir(),
        config.local_models_path(),
    ));
    let state = Arc::new(AppState {
        base_config: config,
        worklog,
        memory,
        local_models,
        session: Mutex::new(None),
    });

    let app = Router::new()
        .route("/", get(index_html))
        .route("/assets/logo.png", get(asset_logo))
        .route("/assets/icon.png", get(asset_icon))
        .route("/api/state", get(get_state))
        .route("/api/chat", post(post_chat))
        .route("/api/side-question", post(post_side_question))
        .route("/api/approve", post(post_approve))
        .route("/api/session/reset", post(post_session_reset))
        .route("/api/settings", get(get_settings).put(put_settings))
        .route("/api/hooks", get(get_hooks).put(put_hooks))
        .route("/api/checkpoints", get(get_checkpoints))
        .route("/api/checkpoints/{id}/diff", get(get_checkpoint_diff))
        .route("/api/checkpoints/{id}/rewind", post(post_checkpoint_rewind))
        .route("/api/skills", get(get_skills).post(post_skill))
        .route("/api/memory", get(get_memory))
        .route("/api/memory/{id}", delete(delete_memory))
        .route("/api/plugins", get(get_plugins).post(post_plugin))
        .route("/api/plugins/{name}", delete(delete_plugin))
        .route("/api/findings/{id}/report", get(get_finding_report))
        .route("/api/findings/{id}/status", post(post_finding_status))
        .route("/api/fixes/{id}/{action}", post(post_fix_action))
        .route("/api/local-models/hardware", get(get_local_hardware))
        .route("/api/local-models/search", get(get_local_search))
        .route("/api/local-models/files", get(get_local_files))
        .route("/api/local-models/download", post(post_local_download))
        .route("/api/local-models/jobs", get(get_local_jobs))
        .route("/api/local-models/jobs/{id}/cancel", post(post_cancel_local_job))
        .route("/api/local-models/remove", post(post_remove_local_model))
        .with_state(state);

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    println!("SynCode local workspace listening at http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
