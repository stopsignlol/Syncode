use std::collections::HashMap;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, RwLock};

use crate::error::{Result, SynCodeError};
use crate::local_models::hardware::{HardwareProfile, assess_gguf_compatibility};
use crate::provider::cache::short_sha256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstalledLocalModel {
    pub id: String,
    pub display_name: String,
    pub repo_id: String,
    pub filename: String,
    pub gguf_path: PathBuf,
    pub quant: String,
    pub size_bytes: u64,
    pub backend: String,
    pub gpu_layers: i32,
    pub port: u16,
    pub context_size: usize,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelJob {
    pub job_id: String,
    pub model_id: String,
    pub repo_id: String,
    pub filename: String,
    /// `"queued"` | `"downloading"` | `"setting_up_runtime"` | `"starting_server"` | `"ready"` | `"failed"` | `"cancelled"`
    pub stage: String,
    pub message: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub percent: f32,
    pub error: Option<String>,
    pub started_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DownloadRequest {
    pub repo_id: String,
    pub filename: String,
    pub download_url: String,
    pub size_bytes: u64,
    pub quant: String,
    pub context_size: Option<usize>,
}

/// Manages local Hugging Face GGUF downloads, automatic `llama-server` / `ollama`
/// runtime provisioning, loopback server lifecycle, and live background progress jobs.
pub struct LocalModelManager {
    models_dir: PathBuf,
    bin_dir: PathBuf,
    registry_path: PathBuf,
    jobs: Arc<RwLock<Vec<LocalModelJob>>>,
    cancels: Arc<RwLock<HashMap<String, Arc<AtomicBool>>>>,
    running: Arc<Mutex<HashMap<String, (u16, Child)>>>,
}

impl LocalModelManager {
    pub fn new(models_dir: PathBuf, bin_dir: PathBuf, registry_path: PathBuf) -> Self {
        Self {
            models_dir,
            bin_dir,
            registry_path,
            jobs: Arc::new(RwLock::new(Vec::new())),
            cancels: Arc::new(RwLock::new(HashMap::new())),
            running: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn bin_dir(&self) -> &Path {
        &self.bin_dir
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub fn list_installed(&self) -> Vec<InstalledLocalModel> {
        load_installed_models(&self.registry_path)
    }

    pub async fn list_jobs(&self) -> Vec<LocalModelJob> {
        self.jobs.read().await.clone()
    }

    pub async fn cancel_job(&self, job_id: &str) -> bool {
        if let Some(flag) = self.cancels.read().await.get(job_id) {
            flag.store(true, Ordering::SeqCst);
            return true;
        }
        false
    }

    /// Starts a non-blocking background download + auto-setup pipeline and returns the initial job.
    pub async fn start_download_and_setup(
        &self,
        req: DownloadRequest,
        hw: HardwareProfile,
    ) -> LocalModelJob {
        let slug = slugify_model_id(&req.repo_id, &req.quant);
        let model_id = format!("local/{slug}");
        let ts = Utc::now().timestamp_millis();
        let job_id = format!(
            "dl_{}",
            &short_sha256(format!("{ts}:{}:{}", req.repo_id, req.filename).as_bytes())[..8]
        );
        let context_size = req.context_size.unwrap_or(16_384).clamp(4096, 131_072);

        let initial = LocalModelJob {
            job_id: job_id.clone(),
            model_id: model_id.clone(),
            repo_id: req.repo_id.clone(),
            filename: req.filename.clone(),
            stage: "queued".into(),
            message: format!("Queued download for {} ({})", req.filename, req.quant),
            downloaded_bytes: 0,
            total_bytes: req.size_bytes,
            speed_bps: 0,
            percent: 0.0,
            error: None,
            started_at: ts,
            updated_at: ts,
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.cancels
            .write()
            .await
            .insert(job_id.clone(), Arc::clone(&cancel_flag));
        {
            let mut guard = self.jobs.write().await;
            guard.insert(0, initial.clone());
            guard.truncate(20);
        }

        let jobs = Arc::clone(&self.jobs);
        let running = Arc::clone(&self.running);
        let models_dir = self.models_dir.clone();
        let bin_dir = self.bin_dir.clone();
        let registry_path = self.registry_path.clone();
        let job_id_bg = job_id.clone();

        tokio::spawn(async move {
            let outcome = run_setup_pipeline(
                &job_id_bg,
                &model_id,
                req,
                context_size,
                hw,
                &models_dir,
                &bin_dir,
                &registry_path,
                &jobs,
                &running,
                &cancel_flag,
            )
            .await;

            if let Err(err) = outcome {
                let cancelled = cancel_flag.load(Ordering::SeqCst);
                update_job(&jobs, &job_id_bg, |j| {
                    j.stage = if cancelled {
                        "cancelled".into()
                    } else {
                        "failed".into()
                    };
                    j.message = if cancelled {
                        "Download cancelled by user.".into()
                    } else {
                        format!("Setup failed: {err}")
                    };
                    j.error = if cancelled { None } else { Some(err.to_string()) };
                    j.updated_at = Utc::now().timestamp_millis();
                })
                .await;
            }
        });

        initial
    }

    /// Removes an installed local model, stops its server if active, and frees its `.gguf` file.
    pub async fn remove_installed(&self, model_id: &str) -> Result<bool> {
        if let Some((_, mut child)) = self.running.lock().await.remove(model_id) {
            let _ = child.kill().await;
        }
        let mut list = load_installed_models(&self.registry_path);
        let before = list.len();
        for item in &list {
            if item.id == model_id && item.gguf_path.exists() {
                let _ = fs::remove_file(&item.gguf_path);
            }
        }
        list.retain(|m| m.id != model_id);
        if list.len() != before {
            save_installed_models(&self.registry_path, &list)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Ensures the local loopback server for `local/<slug>` is running and returns its endpoint URL.
    pub async fn ensure_model_endpoint(&self, model_id: &str) -> Result<(String, String)> {
        let installed = load_installed_models(&self.registry_path)
            .into_iter()
            .find(|m| m.id == model_id)
            .ok_or_else(|| {
                SynCodeError::Config(format!("local model '{model_id}' is not installed"))
            })?;

        if installed.backend == "ollama" {
            return Ok((
                format!("http://127.0.0.1:{}/v1/chat/completions", installed.port),
                installed.display_name,
            ));
        }

        // Check if already running and healthy
        {
            let mut map = self.running.lock().await;
            if let Some((port, child)) = map.get_mut(model_id) {
                if child.try_wait().ok().flatten().is_none() {
                    return Ok((
                        format!("http://127.0.0.1:{port}/v1/chat/completions"),
                        installed.id.clone(),
                    ));
                }
                map.remove(model_id);
            }
        }

        // Boot llama-server on demand
        let server_bin = find_llama_server(&self.bin_dir).ok_or_else(|| {
            SynCodeError::Config(
                "llama-server binary not found; re-run model setup from Settings -> Local Models"
                    .into(),
            )
        })?;
        let port = pick_free_loopback_port()?;
        let child = spawn_llama_server(
            &server_bin,
            &installed.gguf_path,
            port,
            installed.context_size,
            installed.gpu_layers,
        )?;
        wait_for_server_health(port, 25).await?;
        self.running
            .lock()
            .await
            .insert(model_id.to_string(), (port, child));

        Ok((
            format!("http://127.0.0.1:{port}/v1/chat/completions"),
            installed.id,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_setup_pipeline(
    job_id: &str,
    model_id: &str,
    req: DownloadRequest,
    context_size: usize,
    hw: HardwareProfile,
    models_dir: &Path,
    bin_dir: &Path,
    registry_path: &Path,
    jobs: &Arc<RwLock<Vec<LocalModelJob>>>,
    running: &Arc<Mutex<HashMap<String, (u16, Child)>>>,
    cancel: &Arc<AtomicBool>,
) -> Result<()> {
    fs::create_dir_all(models_dir)?;
    let safe_file = req
        .filename
        .rsplit('/')
        .next()
        .unwrap_or(&req.filename)
        .replace(['\\', ':', '*', '?', '"', '<', '>', '|'], "_");
    let final_path = models_dir.join(&safe_file);
    let part_path = models_dir.join(format!("{safe_file}.part"));

    // Stage 1: Streaming download from Hugging Face (skip if identical file already downloaded)
    let already_exists = final_path.is_file()
        && req.size_bytes > 0
        && fs::metadata(&final_path)
            .map(|m| m.len() == req.size_bytes)
            .unwrap_or(false);

    let mut actual_size = req.size_bytes;
    if !already_exists {
        update_job(jobs, job_id, |j| {
            j.stage = "downloading".into();
            j.message = format!("Downloading {} from Hugging Face…", safe_file);
            j.updated_at = Utc::now().timestamp_millis();
        })
        .await;

        let mut client_builder = Client::builder()
            .user_agent(concat!("SynCode-Downloader/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(20));
        if let Ok(tok) = std::env::var("HF_TOKEN")
            && !tok.trim().is_empty()
        {
            let mut hdrs = reqwest::header::HeaderMap::new();
            if let Ok(v) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", tok.trim()))
            {
                hdrs.insert(reqwest::header::AUTHORIZATION, v);
                client_builder = client_builder.default_headers(hdrs);
            }
        }
        let client = client_builder.build()?;
        let mut resp = client.get(&req.download_url).send().await?;
        if !resp.status().is_success() {
            return Err(SynCodeError::ProviderHttp {
                status: resp.status().as_u16(),
                message: format!("download failed for {}", req.download_url),
            });
        }
        let total = resp.content_length().unwrap_or(req.size_bytes);
        if total > 0 {
            actual_size = total;
        }

        let mut file = tokio::fs::File::create(&part_path).await?;
        let mut downloaded: u64 = 0;
        let started = Instant::now();
        let mut last_tick = Instant::now();

        while let Some(chunk) = resp.chunk().await? {
            if cancel.load(Ordering::SeqCst) {
                drop(file);
                let _ = fs::remove_file(&part_path);
                return Err(SynCodeError::Config("cancelled".into()));
            }
            file.write_all(&chunk).await?;
            downloaded += chunk.len() as u64;

            if last_tick.elapsed() >= Duration::from_millis(220) {
                let elapsed = started.elapsed().as_secs_f64().max(0.05);
                let speed = (downloaded as f64 / elapsed) as u64;
                let pct = if total > 0 {
                    ((downloaded as f64 / total as f64) * 100.0).min(99.5) as f32
                } else {
                    0.0
                };
                update_job(jobs, job_id, |j| {
                    j.downloaded_bytes = downloaded;
                    j.total_bytes = total;
                    j.speed_bps = speed;
                    j.percent = pct;
                    j.message = format!(
                        "Downloading {} — {:.1}% ({:.1} MB/s)",
                        safe_file,
                        pct,
                        (speed as f64) / (1024.0 * 1024.0)
                    );
                    j.updated_at = Utc::now().timestamp_millis();
                })
                .await;
                last_tick = Instant::now();
            }
        }
        file.flush().await?;
        drop(file);
        fs::rename(&part_path, &final_path)?;
        if actual_size == 0 {
            actual_size = downloaded;
        }
    }

    // Stage 2: Ensure local inference runtime (`llama-server` or `ollama`)
    update_job(jobs, job_id, |j| {
        j.stage = "setting_up_runtime".into();
        j.downloaded_bytes = actual_size;
        j.total_bytes = actual_size;
        j.percent = 92.0;
        j.message = "Checking local inference runtime (llama-server / Ollama)…".into();
        j.updated_at = Utc::now().timestamp_millis();
    })
    .await;

    let compat = assess_gguf_compatibility(&hw, actual_size, context_size);
    let mut backend = "llama-server".to_string();
    let mut server_port: u16 = 0;

    let llama_bin = match find_llama_server(bin_dir) {
        Some(path) => Some(path),
        None => {
            update_job(jobs, job_id, |j| {
                j.message = format!(
                    "Provisioning llama.cpp ({} backend) automatically…",
                    hw.recommended_backend
                );
                j.updated_at = Utc::now().timestamp_millis();
            })
            .await;
            auto_install_llama_server(bin_dir, &hw.recommended_backend)
                .await
                .ok()
        }
    };

    // Stage 3: Start loopback server (or import into Ollama if installed)
    if let Some(bin_path) = llama_bin {
        update_job(jobs, job_id, |j| {
            j.stage = "starting_server".into();
            j.percent = 96.0;
            j.message = format!(
                "Starting local llama-server (ngl={}, ctx={})…",
                compat.recommended_gpu_layers, context_size
            );
            j.updated_at = Utc::now().timestamp_millis();
        })
        .await;

        let port = pick_free_loopback_port()?;
        let child = spawn_llama_server(
            &bin_path,
            &final_path,
            port,
            context_size,
            compat.recommended_gpu_layers,
        )?;
        // Wait briefly for health; even if large model takes longer, register cleanly and let ensure_model_endpoint handle readiness.
        let _ = wait_for_server_health(port, 20).await;
        server_port = port;
        running.lock().await.insert(model_id.to_string(), (port, child));
    } else if std::process::Command::new("ollama")
        .arg("--version")
        .output()
        .is_ok()
    {
        backend = "ollama".into();
        server_port = 11434;
        let modelfile = models_dir.join(format!("{}.Modelfile", slugify_model_id(&req.repo_id, &req.quant)));
        fs::write(&modelfile, format!("FROM \"{}\"\n", final_path.display()))?;
        let tag = model_id.strip_prefix("local/").unwrap_or(model_id);
        let _ = Command::new("ollama")
            .args(["create", tag, "-f"])
            .arg(&modelfile)
            .output()
            .await;
    }

    // Stage 4: Persist installed local model into `.syncode/local_models.json`
    let display_name = format!(
        "{} ({})",
        req.repo_id.rsplit('/').next().unwrap_or(&req.repo_id),
        req.quant
    );
    let record = InstalledLocalModel {
        id: model_id.to_string(),
        display_name: display_name.clone(),
        repo_id: req.repo_id,
        filename: safe_file,
        gguf_path: final_path,
        quant: req.quant,
        size_bytes: actual_size,
        backend,
        gpu_layers: compat.recommended_gpu_layers,
        port: server_port,
        context_size,
        created_at: Utc::now().timestamp_millis(),
    };
    upsert_installed_model(registry_path, record)?;

    update_job(jobs, job_id, |j| {
        j.stage = "ready".into();
        j.percent = 100.0;
        j.message = format!("{display_name} is ready and added as '{model_id}'!");
        j.updated_at = Utc::now().timestamp_millis();
    })
    .await;

    Ok(())
}

async fn update_job<F>(jobs: &Arc<RwLock<Vec<LocalModelJob>>>, job_id: &str, f: F)
where
    F: FnOnce(&mut LocalModelJob),
{
    let mut guard = jobs.write().await;
    if let Some(j) = guard.iter_mut().find(|x| x.job_id == job_id) {
        f(j);
    }
}

pub fn find_llama_server(bin_dir: &Path) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let local = bin_dir.join(exe);
    if local.is_file() {
        return Some(local);
    }
    // Check nested extracted directory if any
    if let Ok(entries) = fs::read_dir(bin_dir) {
        for entry in entries.flatten() {
            let nested = entry.path().join(exe);
            if nested.is_file() {
                return Some(nested);
            }
        }
    }
    if std::process::Command::new(exe)
        .arg("--version")
        .output()
        .is_ok()
    {
        return Some(PathBuf::from(exe));
    }
    None
}

async fn auto_install_llama_server(bin_dir: &Path, backend: &str) -> Result<PathBuf> {
    fs::create_dir_all(bin_dir)?;
    let client = Client::builder()
        .user_agent(concat!("SynCode/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(120))
        .build()?;

    let rel: Value = client
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
        .send()
        .await?
        .json()
        .await?;

    let assets = rel["assets"]
        .as_array()
        .ok_or_else(|| SynCodeError::Config("no llama.cpp release assets found".into()))?;

    let preferred_patterns: Vec<&str> = match (std::env::consts::OS, std::env::consts::ARCH, backend)
    {
        ("windows", _, "vulkan") => vec!["bin-win-vulkan-x64.zip", "bin-win-cpu-x64.zip"],
        ("windows", _, "cuda") => vec!["bin-win-vulkan-x64.zip", "bin-win-cpu-x64.zip"],
        ("windows", _, _) => vec!["bin-win-cpu-x64.zip"],
        ("macos", "aarch64", _) => vec!["bin-macos-arm64.zip", "bin-macos-arm64.tar.gz"],
        ("linux", "x86_64", "vulkan") => vec!["bin-ubuntu-vulkan-x64.zip", "bin-ubuntu-x64.zip"],
        ("linux", "x86_64", _) => vec!["bin-ubuntu-x64.zip", "bin-ubuntu-x64.tar.gz"],
        _ => vec!["bin-ubuntu-x64.zip"],
    };

    let mut chosen: Option<(String, String)> = None;
    'outer: for pat in preferred_patterns {
        for a in assets {
            let name = a["name"].as_str().unwrap_or("");
            let url = a["browser_download_url"].as_str().unwrap_or("");
            if name.ends_with(pat) && !url.is_empty() {
                chosen = Some((name.to_string(), url.to_string()));
                break 'outer;
            }
        }
    }

    let (asset_name, asset_url) = chosen.ok_or_else(|| {
        SynCodeError::Config("no compatible prebuilt llama.cpp archive matched this OS".into())
    })?;

    let archive_path = bin_dir.join(&asset_name);
    let bytes = client.get(&asset_url).send().await?.bytes().await?;
    fs::write(&archive_path, &bytes)?;

    if cfg!(windows) && asset_name.ends_with(".zip") {
        let ps = format!(
            "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
            archive_path.display(),
            bin_dir.display()
        );
        let _ = Command::new("powershell")
            .args(["-NoProfile", "-Command", &ps])
            .output()
            .await;
    } else if asset_name.ends_with(".zip") {
        let _ = Command::new("unzip")
            .args(["-o"])
            .arg(&archive_path)
            .arg("-d")
            .arg(bin_dir)
            .output()
            .await;
    } else {
        let _ = Command::new("tar")
            .args(["-xf"])
            .arg(&archive_path)
            .arg("-C")
            .arg(bin_dir)
            .output()
            .await;
    }
    let _ = fs::remove_file(&archive_path);

    find_llama_server(bin_dir).ok_or_else(|| {
        SynCodeError::Config("extracted llama.cpp archive did not contain llama-server".into())
    })
}

fn spawn_llama_server(
    server_bin: &Path,
    gguf_path: &Path,
    port: u16,
    context_size: usize,
    gpu_layers: i32,
) -> Result<Child> {
    let child = Command::new(server_bin)
        .arg("-m")
        .arg(gguf_path)
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-c",
            &context_size.to_string(),
            "-ngl",
            &gpu_layers.to_string(),
            "--jinja",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    Ok(child)
}

async fn wait_for_server_health(port: u16, max_secs: u64) -> Result<()> {
    let client = Client::builder().timeout(Duration::from_secs(2)).build()?;
    let url = format!("http://127.0.0.1:{port}/health");
    let deadline = Instant::now() + Duration::from_secs(max_secs);
    while Instant::now() < deadline {
        if let Ok(resp) = client.get(&url).send().await
            && resp.status().is_success()
        {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(450)).await;
    }
    Err(SynCodeError::Provider(format!(
        "local llama-server on port {port} did not become healthy within {max_secs}s"
    )))
}

fn pick_free_loopback_port() -> Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

pub fn slugify_model_id(repo_id: &str, quant: &str) -> String {
    let short = repo_id.rsplit('/').next().unwrap_or(repo_id);
    let raw = format!("{short}-{quant}");
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

pub fn load_installed_models(path: &Path) -> Vec<InstalledLocalModel> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn save_installed_models(path: &Path, list: &[InstalledLocalModel]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, serde_json::to_string_pretty(list)?)?;
    Ok(())
}

pub fn upsert_installed_model(path: &Path, model: InstalledLocalModel) -> Result<()> {
    let mut list = load_installed_models(path);
    if let Some(existing) = list.iter_mut().find(|m| m.id == model.id) {
        *existing = model;
    } else {
        list.push(model);
    }
    list.sort_by_key(|a| std::cmp::Reverse(a.created_at));
    save_installed_models(path, &list)
}
