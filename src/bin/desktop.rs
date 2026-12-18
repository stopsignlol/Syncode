#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use std::fs;
use std::path::PathBuf;
use std::sync::mpsc;

use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::window::{Icon, Theme, WindowBuilder};
use wry::{WebContext, WebViewBuilder};

use syncode::config::SynCodeConfig;
use syncode::web::{desktop_app_data_dir, load_last_workspace, save_last_workspace};

#[derive(Debug, Clone)]
enum DesktopEvent {
    Navigate(String),
    Error(String),
    WindowAction(String),
}

fn resolve_initial_workspace() -> PathBuf {
    if let Some(arg) = std::env::args_os().nth(1) {
        let p = PathBuf::from(arg);
        if p.is_dir() {
            save_last_workspace(&p);
            return p;
        }
    }
    if let Some(saved) = load_last_workspace() {
        return saved;
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| desktop_app_data_dir());
    save_last_workspace(&cwd);
    cwd
}

fn load_window_icon() -> Option<Icon> {
    let bytes = include_bytes!("../../assets/icon.png");
    let img = image::load_from_memory(bytes).ok()?.into_rgba8();
    let (w, h) = img.dimensions();
    Icon::from_rgba(img.into_raw(), w, h).ok()
}

fn splash_html() -> &'static str {
    r#"<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  html,body{height:100%;margin:0;background:#0c0d10;color:#f2f3f5;font-family:"SF Pro Text","Segoe UI",system-ui,sans-serif;display:grid;place-items:center}
  .box{text-align:center;max-width:380px;padding:24px}
  .ring{width:24px;height:24px;margin:0 auto 14px;border-radius:50%;border:2px solid #29282f;border-top-color:#8342ff;animation:spin .7s linear infinite}
  @keyframes spin{to{transform:rotate(360deg)}}
  h1{margin:0 0 6px;font-size:17px;font-weight:600;letter-spacing:-.25px}
  p{margin:0;font-size:12.5px;color:#767985}
  .err{color:#ef4444;margin-top:12px}
</style>
</head>
<body>
  <div class="box">
    <div class="ring" id="spin"></div>
    <h1>SynCode</h1>
    <p id="status">Starting workspace…</p>
    <p class="err" id="err"></p>
  </div>
</body>
</html>"#
}

fn main() -> wry::Result<()> {
    let workspace = resolve_initial_workspace();
    let mut cfg = SynCodeConfig::for_workspace(&workspace);
    // Load OpenRouter key from env if set
    if cfg.openrouter_api_key.is_none()
        && let Ok(or_key) = std::env::var("OPENROUTER_API_KEY")
        && !or_key.trim().is_empty()
    {
        cfg.openrouter_api_key = Some(or_key);
    }

    let udf = desktop_app_data_dir().join("WebView2");
    let _ = fs::create_dir_all(&udf);
    let mut web_context = WebContext::new(Some(udf));

    let event_loop = EventLoopBuilder::<DesktopEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    // Channel returns exact bound port synchronously before Axum enters serve loop.
    let (tx, rx) = mpsc::channel::<std::result::Result<String, String>>();
    let server_proxy = proxy.clone();
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
        {
            Ok(r) => r,
            Err(e) => {
                let msg = format!("runtime init failed: {e}");
                let _ = tx.send(Err(msg.clone()));
                let _ = server_proxy.send_event(DesktopEvent::Error(msg));
                return;
            }
        };

        rt.block_on(async move {
            let listener = match tokio::net::TcpListener::bind("127.0.0.1:0").await {
                Ok(l) => l,
                Err(e) => {
                    let msg = format!("port bind failed: {e}");
                    let _ = tx.send(Err(msg.clone()));
                    let _ = server_proxy.send_event(DesktopEvent::Error(msg));
                    return;
                }
            };
            let url = match listener.local_addr() {
                Ok(addr) => format!("http://{addr}/"),
                Err(e) => {
                    let msg = format!("addr lookup failed: {e}");
                    let _ = tx.send(Err(msg.clone()));
                    let _ = server_proxy.send_event(DesktopEvent::Error(msg));
                    return;
                }
            };
            let router = match syncode::web::build_app_router(cfg) {
                Ok(r) => r,
                Err(e) => {
                    let msg = format!("workspace init failed: {e}");
                    let _ = tx.send(Err(msg.clone()));
                    let _ = server_proxy.send_event(DesktopEvent::Error(msg));
                    return;
                }
            };
            let _ = tx.send(Ok(url.clone()));
            let _ = server_proxy.send_event(DesktopEvent::Navigate(url));

            if let Err(e) = axum::serve(listener, router).await {
                let _ = server_proxy.send_event(DesktopEvent::Error(format!("server error: {e}")));
            }
        });
    });

    let mut wb = WindowBuilder::new()
        .with_title("SynCode · v1.0 Beta")
        .with_inner_size(LogicalSize::new(1340.0, 860.0))
        .with_min_inner_size(LogicalSize::new(860.0, 600.0))
        .with_theme(Some(Theme::Dark))
        .with_decorations(!cfg!(target_os = "windows"));
    if let Some(icon) = load_window_icon() {
        wb = wb.with_window_icon(Some(icon));
    }
    let window = wb.build(&event_loop).expect("failed to build SynCode window");

    // In-process listener usually binds within <5ms, so if ready already load URL directly
    // and skip painting the splash screen altogether for instant startup!
    let initial_url = rx
        .recv_timeout(std::time::Duration::from_millis(120))
        .ok()
        .and_then(|r| r.ok());

    let ipc_proxy = proxy.clone();
    let mut builder = WebViewBuilder::new_with_web_context(&mut web_context)
        .with_clipboard(true)
        .with_initialization_script(if cfg!(target_os = "windows") {
            "window.__syncodeNativeFrame = true;"
        } else { "" })
        .with_ipc_handler(move |request| {
            // Window controls only. No filesystem, shell, network, or credential IPC.
            if !cfg!(target_os = "windows") { return; }
            let uri = request.uri();
            if uri.scheme_str() != Some("http") || uri.host() != Some("127.0.0.1") { return; }
            if matches!(request.body().as_str(), "drag" | "minimize" | "maximize" | "close") {
                let _ = ipc_proxy.send_event(DesktopEvent::WindowAction(request.body().clone()));
            }
        })
        .with_background_color((12, 13, 16, 255))
        .with_navigation_handler(|next| {
            next.starts_with("http://127.0.0.1:")
                || next.starts_with("http://localhost:")
                || next == "about:blank"
                || next.starts_with("data:text/html")
        });

    builder = match &initial_url {
        Some(url) => builder.with_url(url),
        None => builder.with_html(splash_html()),
    };
    let webview = builder.build(&window)?;
    let already_navigated = initial_url.is_some();
    let mut loaded = already_navigated;

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::UserEvent(DesktopEvent::WindowAction(action)) => {
                match action.as_str() {
                    "drag" => { let _ = window.drag_window(); }
                    "minimize" => window.set_minimized(true),
                    "maximize" => window.set_maximized(!window.is_maximized()),
                    "close" => *control_flow = ControlFlow::Exit,
                    _ => {}
                }
            }
            Event::UserEvent(DesktopEvent::Navigate(url)) => {
                if !loaded {
                    loaded = true;
                    let _ = webview.load_url(&url);
                }
            }
            Event::UserEvent(DesktopEvent::Error(err)) => {
                let escaped = serde_json::to_string(&err).unwrap_or_else(|_| "\"Startup failed\"".into());
                let _ = webview.evaluate_script(&format!(
                    "const s=document.getElementById('spin');if(s)s.style.display='none';const e=document.getElementById('err');if(e)e.textContent={escaped};"
                ));
            }
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                *control_flow = ControlFlow::Exit;
            }
            _ => {}
        }
    });
}
