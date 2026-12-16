use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::time::{Duration, Instant};

use regex::Regex;
use reqwest::{Client, redirect::Policy};
use serde_json::{Value, json};
use walkdir::WalkDir;

use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};
use crate::tools::binary::shannon_entropy;
use crate::tools::fs::resolve_workspace_path;
use crate::tools::http::host_in_scope;
use crate::tools::{Tool, ToolContext};

fn is_ignored_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | ".syncode"
            | "node_modules"
            | "target"
            | ".next"
            | "dist"
            | "build"
            | "__pycache__"
            | ".venv"
    )
}

/// Verifies whether target hosts or URLs fall inside the pinned authorized scope.
pub struct ScopeCheckTool;

impl Tool for ScopeCheckTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "scope_check".into(),
            description: "Check one or more hostnames or URLs against the pinned authorized scope list before running any network inspection.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "targets": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Hostnames or full URLs to verify against pinned allowed_hosts"
                    }
                },
                "required": ["targets"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let targets = args["targets"]
                .as_array()
                .ok_or_else(|| SynCodeError::Tool {
                    tool: "scope_check".into(),
                    message: "targets must be an array of hostnames or URLs".into(),
                })?;

            if ctx.allowed_hosts.is_empty() {
                return Ok(
                    "Pinned authorized scope is EMPTY. No external host is permitted; pass --allow-hosts or pin scope first."
                        .into(),
                );
            }

            let mut lines = vec![format!("Pinned scope rules: {}", ctx.allowed_hosts.join(", "))];
            for item in targets {
                let raw = item.as_str().unwrap_or("").trim();
                if raw.is_empty() {
                    continue;
                }
                let host = if raw.contains("://") {
                    reqwest::Url::parse(raw)
                        .ok()
                        .and_then(|u| u.host_str().map(ToString::to_string))
                        .unwrap_or_default()
                } else {
                    raw.split('/').next().unwrap_or("").split(':').next().unwrap_or("").to_string()
                };
                let ok = host_in_scope(&host, &ctx.allowed_hosts);
                lines.push(format!(
                    "- {raw} (host='{host}'): {}",
                    if ok { "IN_SCOPE" } else { "OUT_OF_SCOPE" }
                ));
            }
            Ok(lines.join("\n"))
        })
    }
}

/// Strictly scope-gated HTTP security header, CORS, and cookie hygiene inspector.
pub struct HttpSecurityHeadersTool;

impl Tool for HttpSecurityHeadersTool {
    fn read_only(&self) -> bool {
        true
    }

    fn requires_approval(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "http_security_headers".into(),
            description: "Inspect defensive HTTP response security headers (HSTS, CSP, X-Frame-Options, CORS, Set-Cookie flags) on a pinned in-scope URL.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "url": { "type": "string" },
                    "origin": { "type": "string", "description": "Optional Origin header to check CORS policy configuration" }
                },
                "required": ["url"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let raw_url = args["url"].as_str().unwrap_or("").trim();
            let parsed = reqwest::Url::parse(raw_url).map_err(|e| SynCodeError::Tool {
                tool: "http_security_headers".into(),
                message: format!("invalid URL: {e}"),
            })?;
            let host = parsed.host_str().unwrap_or("");
            if !host_in_scope(host, &ctx.allowed_hosts) {
                return Err(SynCodeError::ScopeViolation(format!(
                    "host '{host}' is outside pinned authorized scope ({:?})",
                    ctx.allowed_hosts
                )));
            }

            let client = Client::builder()
                .redirect(Policy::none())
                .timeout(Duration::from_secs(15))
                .user_agent(concat!("SynCode-Audit/", env!("CARGO_PKG_VERSION")))
                .build()?;

            let mut req = client.get(parsed.clone());
            if let Some(origin) = args["origin"].as_str().filter(|s| !s.trim().is_empty()) {
                req = req.header("Origin", origin);
            }

            let started = Instant::now();
            let resp = req.send().await?;
            let elapsed_ms = started.elapsed().as_millis();
            let status = resp.status();
            let headers = resp.headers();

            let mut report = vec![format!(
                "Security Header Audit: {raw_url} -> {status} ({elapsed_ms}ms)"
            )];

            let get_hdr = |name: &str| -> Option<String> {
                headers
                    .get(name)
                    .and_then(|v| v.to_str().ok())
                    .map(ToString::to_string)
            };

            if parsed.scheme() == "https" {
                match get_hdr("strict-transport-security") {
                    Some(v) => report.push(format!("[OK] Strict-Transport-Security: {v}")),
                    None => report.push("[WARN] Missing Strict-Transport-Security (HSTS) on HTTPS endpoint".into()),
                }
            }

            match get_hdr("content-security-policy") {
                Some(v) => {
                    let mut flags = Vec::new();
                    if v.contains("unsafe-inline") {
                        flags.push("unsafe-inline");
                    }
                    if v.contains("unsafe-eval") {
                        flags.push("unsafe-eval");
                    }
                    if flags.is_empty() {
                        report.push(format!("[OK] Content-Security-Policy present ({} chars)", v.len()));
                    } else {
                        report.push(format!(
                            "[WARN] Content-Security-Policy weakens script isolation ({}): {}",
                            flags.join(", "),
                            v.chars().take(180).collect::<String>()
                        ));
                    }
                }
                None => report.push("[WARN] Missing Content-Security-Policy header".into()),
            }

            match get_hdr("x-content-type-options") {
                Some(v) if v.eq_ignore_ascii_case("nosniff") => {
                    report.push("[OK] X-Content-Type-Options: nosniff".into());
                }
                Some(v) => report.push(format!("[WARN] Unexpected X-Content-Type-Options: {v}")),
                None => report.push("[WARN] Missing X-Content-Type-Options: nosniff".into()),
            }

            let has_frame_ancestors = get_hdr("content-security-policy")
                .map(|c| c.to_ascii_lowercase().contains("frame-ancestors"))
                .unwrap_or(false);
            match get_hdr("x-frame-options") {
                Some(v) => report.push(format!("[OK] X-Frame-Options: {v}")),
                None if has_frame_ancestors => {
                    report.push("[OK] Framing restricted via CSP frame-ancestors".into());
                }
                None => report.push("[WARN] Missing X-Frame-Options / CSP frame-ancestors".into()),
            }

            if let Some(rp) = get_hdr("referrer-policy") {
                report.push(format!("[OK] Referrer-Policy: {rp}"));
            } else {
                report.push("[INFO] Referrer-Policy not explicitly set".into());
            }

            let acao = get_hdr("access-control-allow-origin");
            let acac = get_hdr("access-control-allow-credentials");
            if let Some(origin_val) = acao {
                let creds = acac
                    .as_deref()
                    .map(|v| v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                if creds && (origin_val == "*" || origin_val == "null") {
                    report.push(format!(
                        "[HIGH] Permissive CORS with credentials: ACAO='{origin_val}', ACAC='true'"
                    ));
                } else if creds {
                    report.push(format!(
                        "[CHECK] CORS allows credentials for ACAO='{origin_val}' — verify strict allowlist"
                    ));
                } else {
                    report.push(format!("[INFO] Access-Control-Allow-Origin: {origin_val}"));
                }
            }

            for val in headers.get_all("set-cookie") {
                if let Ok(cookie) = val.to_str() {
                    let lower = cookie.to_ascii_lowercase();
                    let name = cookie.split('=').next().unwrap_or("<cookie>");
                    let mut missing = Vec::new();
                    if !lower.contains("httponly") {
                        missing.push("HttpOnly");
                    }
                    if !lower.contains("secure") {
                        missing.push("Secure");
                    }
                    if !lower.contains("samesite") {
                        missing.push("SameSite");
                    }
                    if missing.is_empty() {
                        report.push(format!("[OK] Cookie '{name}' sets HttpOnly, Secure, SameSite"));
                    } else {
                        report.push(format!(
                            "[WARN] Cookie '{name}' missing attributes: {}",
                            missing.join(", ")
                        ));
                    }
                }
            }

            for hdr in ["server", "x-powered-by"] {
                if let Some(v) = get_hdr(hdr) {
                    report.push(format!("[INFO] Banner header {hdr}: {v}"));
                }
            }

            Ok(report.join("\n"))
        })
    }
}

/// Offline base64url decoder (RFC 4648 §5) with zero external crate dependencies.
pub fn decode_base64url(input: &str) -> std::result::Result<Vec<u8>, String> {
    let cleaned = input.trim().trim_end_matches('=');
    let mut out = Vec::with_capacity((cleaned.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;

    for b in cleaned.bytes() {
        let val: u32 = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'-' | b'+' => 62,
            b'_' | b'/' => 63,
            b'\n' | b'\r' | b' ' => continue,
            _ => return Err(format!("invalid base64url byte: 0x{b:02x}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

/// Decodes a JWT offline and reports defensive configuration & claim hygiene checks.
pub fn inspect_jwt_token(token: &str) -> std::result::Result<String, String> {
    let trimmed = token.trim().strip_prefix("Bearer ").unwrap_or(token.trim());
    let parts: Vec<&str> = trimmed.split('.').collect();
    if parts.len() != 3 {
        return Err(format!(
            "expected 3 dot-separated JWT segments, found {}",
            parts.len()
        ));
    }

    let hdr_bytes = decode_base64url(parts[0])?;
    let payload_bytes = decode_base64url(parts[1])?;
    let hdr: Value =
        serde_json::from_slice(&hdr_bytes).map_err(|e| format!("invalid JWT header JSON: {e}"))?;
    let payload: Value = serde_json::from_slice(&payload_bytes)
        .map_err(|e| format!("invalid JWT payload JSON: {e}"))?;

    let mut findings = Vec::new();
    match hdr["alg"].as_str() {
        None => findings.push("[HIGH] Missing 'alg' in JWT header".into()),
        Some(alg) if alg.eq_ignore_ascii_case("none") => {
            findings.push("[CRITICAL] JWT header declares alg='none' (unsigned token)".into());
        }
        Some(alg) if alg.starts_with("HS") => {
            findings.push(format!(
                "[INFO] Symmetric HMAC algorithm '{alg}' — verify strong secret and server-side alg pinning"
            ));
        }
        Some(alg) => {
            findings.push(format!("[OK] Asymmetric signature algorithm '{alg}'"));
        }
    }

    if parts[2].trim().is_empty() {
        findings.push("[CRITICAL] Signature segment is empty".into());
    }
    if hdr.get("jwk").is_some() || hdr.get("jku").is_some() || hdr.get("x5u").is_some() {
        findings.push(
            "[WARN] Header contains embedded/remote key parameter (jwk/jku/x5u) — ensure verifier ignores untrusted header keys"
                .into(),
        );
    }
    if hdr.get("kid").is_some() {
        findings.push("[CHECK] Header includes 'kid' — verify strict allowlist lookup without path/SQL interpolation".into());
    }

    let now = chrono::Utc::now().timestamp();
    match payload["exp"].as_i64() {
        None => findings.push("[WARN] Missing 'exp' claim (token never expires)".into()),
        Some(exp) if exp < now => {
            findings.push(format!("[INFO] Token expired {}s ago (exp={exp})", now - exp));
        }
        Some(exp) => {
            let ttl_hours = (exp - now) / 3600;
            if ttl_hours > 24 * 30 {
                findings.push(format!(
                    "[WARN] Very long token lifetime (~{ttl_hours}h remaining; exp={exp})"
                ));
            } else {
                findings.push(format!("[OK] Token has bounded expiry (~{ttl_hours}h remaining)"));
            }
        }
    }
    if payload.get("iss").is_none() {
        findings.push("[INFO] Missing 'iss' (issuer) claim".into());
    }
    if payload.get("aud").is_none() {
        findings.push("[INFO] Missing 'aud' (audience) claim".into());
    }

    if let Some(obj) = payload.as_object() {
        for key in obj.keys() {
            let lower = key.to_ascii_lowercase();
            if lower.contains("password")
                || lower.contains("secret")
                || lower.contains("private_key")
                || lower == "ssn"
            {
                findings.push(format!(
                    "[HIGH] Potentially sensitive field '{key}' stored in base64-readable JWT payload"
                ));
            }
        }
    }

    let mut out = String::new();
    out.push_str("## JWT Header\n");
    out.push_str(&serde_json::to_string_pretty(&hdr).unwrap_or_default());
    out.push_str("\n\n## JWT Payload\n");
    out.push_str(&serde_json::to_string_pretty(&payload).unwrap_or_default());
    out.push_str("\n\n## Hygiene Checks\n");
    for f in findings {
        out.push_str(&format!("- {f}\n"));
    }
    Ok(out)
}

pub struct JwtInspectTool;

impl Tool for JwtInspectTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "jwt_inspect".into(),
            description: "Decode a JWT offline and inspect header/claim security hygiene (alg, expiry, issuer, audience, embedded key fields, sensitive plaintext claims).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "token": { "type": "string", "description": "JWT string (optional 'Bearer ' prefix allowed)" }
                },
                "required": ["token"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, _ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let token = args["token"].as_str().unwrap_or("");
            inspect_jwt_token(token).map_err(|message| SynCodeError::Tool {
                tool: "jwt_inspect".into(),
                message,
            })
        })
    }
}

fn redact_secret(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    if chars.len() <= 10 {
        return "[REDACTED]".into();
    }
    let head: String = chars[..5].iter().collect();
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("{head}…{tail} (len={})", chars.len())
}

/// Scans local workspace files for accidentally committed API keys, tokens, and private keys.
pub fn scan_workspace_secrets(root: &std::path::Path, max_hits: usize) -> Vec<String> {
    let rules: Vec<(&str, Regex)> = vec![
        ("AWS Access Key ID", Regex::new(r"\bAKIA[0-9A-Z]{16}\b").expect("regex")),
        ("GitHub Personal Token", Regex::new(r"\bgh[pousr]_[A-Za-z0-9_]{24,}\b").expect("regex")),
        ("GitHub Fine-Grained PAT", Regex::new(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b").expect("regex")),
        ("Stripe Live Secret Key", Regex::new(r"\bsk_live_[0-9A-Za-z]{20,}\b").expect("regex")),
        ("Slack Token", Regex::new(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b").expect("regex")),
        ("Google API Key", Regex::new(r"\bAIza[0-9A-Za-z_-]{35}\b").expect("regex")),
        ("PEM Private Key Header", Regex::new(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |)?PRIVATE KEY-----").expect("regex")),
    ];
    let generic_assign = Regex::new(
        r#"(?i)\b(?:api_?key|secret_?key|access_?token|auth_?token|private_?key|db_?password)\b\s*[:=]\s*["']([A-Za-z0-9_\-+/=]{20,})["']"#,
    )
    .expect("regex");

    let mut hits = Vec::new();
    for entry in WalkDir::new(root)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !(e.depth() > 0 && e.file_type().is_dir() && is_ignored_dir(&name))
        })
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        if entry.metadata().map(|m| m.len() > 1_500_000).unwrap_or(true) {
            continue;
        }
        let Ok(bytes) = fs::read(entry.path()) else {
            continue;
        };
        if bytes.contains(&0) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        let rel = entry
            .path()
            .strip_prefix(root)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");

        for (idx, line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let mut matched_rule = false;
            for (label, re) in &rules {
                if let Some(m) = re.find(line) {
                    hits.push(format!(
                        "{rel}:{line_no} [{label}] {}",
                        redact_secret(m.as_str())
                    ));
                    matched_rule = true;
                    if hits.len() >= max_hits {
                        return hits;
                    }
                }
            }
            if !matched_rule && let Some(caps) = generic_assign.captures(line) {
                let candidate = caps.get(1).map(|m| m.as_str()).unwrap_or("");
                let ent = shannon_entropy(candidate.as_bytes());
                let lower = candidate.to_ascii_lowercase();
                let looks_placeholder = lower.contains("example")
                    || lower.contains("placeholder")
                    || lower.contains("changeme")
                    || lower.contains("your_");
                if ent >= 3.6 && !looks_placeholder {
                    hits.push(format!(
                        "{rel}:{line_no} [High-Entropy Secret (H={ent:.2})] {}",
                        redact_secret(candidate)
                    ));
                    if hits.len() >= max_hits {
                        return hits;
                    }
                }
            }
        }
    }
    hits
}

pub struct SecretScanTool;

impl Tool for SecretScanTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "secret_scan".into(),
            description: "Scan local workspace source files for accidentally committed API keys, private keys, and high-entropy credentials (values are redacted in output).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional relative subdirectory or file" },
                    "max_hits": { "type": "integer", "default": 60 }
                }
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let root = match args["path"].as_str().filter(|s| !s.trim().is_empty()) {
                Some(rel) => resolve_workspace_path(&ctx.workspace, rel)?,
                None => ctx.workspace.clone(),
            };
            let max_hits = args["max_hits"].as_u64().unwrap_or(60).min(200) as usize;
            let hits = scan_workspace_secrets(&root, max_hits);
            if hits.is_empty() {
                Ok("No hardcoded secrets or private keys detected.".into())
            } else {
                Ok(format!(
                    "Detected {} potential secret(s) (redacted):\n{}",
                    hits.len(),
                    hits.join("\n")
                ))
            }
        })
    }
}

/// Maps local HTTP routes across JS/TS/Rust/Python/Go files and flags auth middleware coverage.
pub fn audit_workspace_routes(root: &std::path::Path, max_routes: usize) -> Vec<String> {
    let js_route = Regex::new(
        r#"(?i)\b(?:app|router|server|api|hono|fastify)\.(get|post|put|patch|delete|all)\s*\(\s*["'`]([^"'`]+)["'`]"#,
    )
    .expect("regex");
    let next_handler =
        Regex::new(r"export\s+(?:async\s+)?function\s+(GET|POST|PUT|PATCH|DELETE)\b")
            .expect("regex");
    let axum_route = Regex::new(r#"\.route\s*\(\s*"([^"]+)"\s*,\s*([a-zA-Z0-9_:]+)"#).expect("regex");
    let py_route = Regex::new(
        r#"@\s*(?:app|router|bp)\.(get|post|put|patch|delete|route)\s*\(\s*["']([^"']+)["']"#,
    )
    .expect("regex");
    let go_route = Regex::new(
        r#"(?:HandleFunc|\.GET|\.POST|\.PUT|\.PATCH|\.DELETE)\s*\(\s*"([^"]+)""#,
    )
    .expect("regex");
    let auth_hint = Regex::new(
        r"(?i)\b(?:require_?auth|requireAuth|getSession|verify_?token|verifyToken|authenticate|authMiddleware|auth_guard|current_user|Depends\(|Authorization|bearer_auth|x-api-key|requireAdmin|checkPermission)\b",
    )
    .expect("regex");

    let mut out = Vec::new();
    for entry in WalkDir::new(root)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !(e.depth() > 0 && e.file_type().is_dir() && is_ignored_dir(&name))
        })
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let ext = entry
            .path()
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(
            ext.as_str(),
            "ts" | "tsx" | "js" | "jsx" | "mjs" | "rs" | "py" | "go"
        ) {
            continue;
        }
        let Ok(text) = fs::read_to_string(entry.path()) else {
            continue;
        };
        let rel = entry
            .path()
            .strip_prefix(root)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");
        let lines: Vec<&str> = text.lines().collect();

        for (idx, line) in lines.iter().enumerate() {
            let mut found: Option<(String, String)> = None;
            if let Some(c) = js_route.captures(line) {
                found = Some((c[1].to_ascii_uppercase(), c[2].to_string()));
            } else if rel.ends_with("route.ts") || rel.ends_with("route.js") {
                if let Some(c) = next_handler.captures(line) {
                    found = Some((c[1].to_string(), format!("/{rel}")));
                }
            } else if ext == "rs" {
                if let Some(c) = axum_route.captures(line) {
                    found = Some((c[2].to_string(), c[1].to_string()));
                }
            } else if ext == "py" {
                if let Some(c) = py_route.captures(line) {
                    found = Some((c[1].to_ascii_uppercase(), c[2].to_string()));
                }
            } else if ext == "go"
                && let Some(c) = go_route.captures(line)
            {
                found = Some(("GO".into(), c[1].to_string()));
            }

            if let Some((method, path)) = found {
                // Bound the guard inspection window so adjacent routes never bleed auth signals into each other.
                let is_route_line = |l: &str| {
                    js_route.is_match(l)
                        || ((rel.ends_with("route.ts") || rel.ends_with("route.js"))
                            && next_handler.is_match(l))
                        || (ext == "rs" && axum_route.is_match(l))
                        || (ext == "py" && py_route.is_match(l))
                        || (ext == "go" && go_route.is_match(l))
                };
                let mut win_start = idx;
                while win_start > idx.saturating_sub(3) {
                    if is_route_line(lines[win_start - 1]) {
                        break;
                    }
                    win_start -= 1;
                }
                let mut win_end = idx + 1;
                let max_end = (idx + 18).min(lines.len());
                while win_end < max_end {
                    if is_route_line(lines[win_end]) {
                        break;
                    }
                    win_end += 1;
                }
                let window = lines[win_start..win_end].join("\n");
                let has_auth = auth_hint.is_match(&window);
                let tag = if has_auth {
                    "auth-guard:present"
                } else {
                    "auth-guard:NOT_DETECTED"
                };
                out.push(format!("{rel}:{} | {method:<6} {path} | [{tag}]", idx + 1));
                if out.len() >= max_routes {
                    return out;
                }
            }
        }
    }
    out
}

pub struct RouteAuditTool;

impl Tool for RouteAuditTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "route_audit".into(),
            description: "Inventory HTTP route handlers across TS/JS/Next.js/Rust/Python/Go source files and flag handlers missing visible authentication/authorization guards.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional relative subdirectory" },
                    "max_routes": { "type": "integer", "default": 120 }
                }
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let root = match args["path"].as_str().filter(|s| !s.trim().is_empty()) {
                Some(rel) => resolve_workspace_path(&ctx.workspace, rel)?,
                None => ctx.workspace.clone(),
            };
            let max_routes = args["max_routes"].as_u64().unwrap_or(120).min(400) as usize;
            let routes = audit_workspace_routes(&root, max_routes);
            if routes.is_empty() {
                Ok("No HTTP route handlers matched in workspace.".into())
            } else {
                Ok(format!(
                    "Discovered {} route handler(s):\n{}",
                    routes.len(),
                    routes.join("\n")
                ))
            }
        })
    }
}

/// Static extractor for local JS/TS files and bundles.
pub fn inspect_js_source(label: &str, source: &str) -> String {
    let api_re = Regex::new(r#"["'`](/(?:api|v[0-9]|graphql|admin|auth|internal)[^"'`\s]{0,120})["'`]"#)
        .expect("regex");
    let env_re = Regex::new(r"\b(?:NEXT_PUBLIC|VITE|REACT_APP|PUBLIC)_[A-Z0-9_]+\b").expect("regex");
    let url_re = Regex::new(r"https?://[A-Za-z0-9._:-]+(?:/[A-Za-z0-9._~:/?#@!$&'()*+,;=-]{0,80})?")
        .expect("regex");
    let gql_re = Regex::new(r"\b(query|mutation|subscription)\s+([A-Za-z_][A-Za-z0-9_]*)").expect("regex");
    let map_re = Regex::new(r"sourceMappingURL=([^\s*]+)").expect("regex");

    let mut api_paths = BTreeSet::new();
    let mut env_vars = BTreeSet::new();
    let mut urls = BTreeSet::new();
    let mut gql_ops = BTreeSet::new();
    let mut sourcemaps = BTreeSet::new();

    for c in api_re.captures_iter(source) {
        api_paths.insert(c[1].to_string());
    }
    for m in env_re.find_iter(source) {
        env_vars.insert(m.as_str().to_string());
    }
    for m in url_re.find_iter(source) {
        urls.insert(m.as_str().to_string());
    }
    for c in gql_re.captures_iter(source) {
        gql_ops.insert(format!("{} {}", &c[1], &c[2]));
    }
    for c in map_re.captures_iter(source) {
        sourcemaps.insert(c[1].to_string());
    }

    let mut out = format!("JS Static Inspection: {label} ({} bytes)\n", source.len());
    let emit = |out: &mut String, title: &str, set: &BTreeSet<String>| {
        out.push_str(&format!("\n## {title} ({})\n", set.len()));
        for item in set.iter().take(60) {
            out.push_str(&format!("- {item}\n"));
        }
    };
    emit(&mut out, "API / App Paths", &api_paths);
    emit(&mut out, "Client Env Variables", &env_vars);
    emit(&mut out, "GraphQL Operations", &gql_ops);
    emit(&mut out, "Source Maps", &sourcemaps);
    emit(&mut out, "External URLs", &urls);
    out
}

pub struct JsBundleInspectTool;

impl Tool for JsBundleInspectTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "js_bundle_inspect".into(),
            description: "Statically extract API routes, client env vars (NEXT_PUBLIC_*/VITE_*), GraphQL operations, source maps, and external endpoints from a local JS/TS file or bundle.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Workspace-relative JS/TS file path" }
                },
                "required": ["path"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let rel = args["path"].as_str().unwrap_or("");
            let path = resolve_workspace_path(&ctx.workspace, rel)?;
            let src = fs::read_to_string(&path)?;
            Ok(inspect_js_source(rel, &src))
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockedPackage {
    pub ecosystem: String,
    pub name: String,
    pub version: String,
}

/// Extracts `(ecosystem, name, version)` tuples from common lockfiles in `workspace`.
pub fn parse_workspace_lockfiles(workspace: &std::path::Path) -> Vec<LockedPackage> {
    let mut pkgs = Vec::new();

    // 1. Cargo.lock
    if let Ok(text) = fs::read_to_string(workspace.join("Cargo.lock")) {
        let mut cur_name: Option<String> = None;
        let mut cur_ver: Option<String> = None;
        for line in text.lines() {
            let t = line.trim();
            if t == "[[package]]" {
                if let (Some(n), Some(v)) = (cur_name.take(), cur_ver.take()) {
                    pkgs.push(LockedPackage {
                        ecosystem: "crates.io".into(),
                        name: n,
                        version: v,
                    });
                }
            } else if let Some(rest) = t.strip_prefix("name = \"") {
                cur_name = rest.strip_suffix('"').map(ToString::to_string);
            } else if let Some(rest) = t.strip_prefix("version = \"") {
                cur_ver = rest.strip_suffix('"').map(ToString::to_string);
            }
        }
        if let (Some(n), Some(v)) = (cur_name, cur_ver) {
            pkgs.push(LockedPackage {
                ecosystem: "crates.io".into(),
                name: n,
                version: v,
            });
        }
    }

    // 2. package-lock.json (npm v2/v3 `packages` map)
    if let Ok(text) = fs::read_to_string(workspace.join("package-lock.json"))
        && let Ok(val) = serde_json::from_str::<Value>(&text)
        && let Some(map) = val["packages"].as_object()
    {
        for (k, entry) in map {
            if k.is_empty() {
                continue;
            }
            let name = k.rsplit("node_modules/").next().unwrap_or(k);
            if let Some(ver) = entry["version"].as_str() {
                pkgs.push(LockedPackage {
                    ecosystem: "npm".into(),
                    name: name.to_string(),
                    version: ver.to_string(),
                });
            }
        }
    }

    // 3. requirements.txt (`pkg==1.2.3`)
    if let Ok(text) = fs::read_to_string(workspace.join("requirements.txt")) {
        for line in text.lines() {
            let clean = line.split('#').next().unwrap_or("").trim();
            if let Some((n, v)) = clean.split_once("==") {
                let name = n.split('[').next().unwrap_or(n).trim();
                let ver = v.trim();
                if !name.is_empty() && !ver.is_empty() {
                    pkgs.push(LockedPackage {
                        ecosystem: "PyPI".into(),
                        name: name.to_string(),
                        version: ver.to_string(),
                    });
                }
            }
        }
    }

    // 4. go.mod
    if let Ok(text) = fs::read_to_string(workspace.join("go.mod")) {
        let mut in_block = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with("require (") {
                in_block = true;
                continue;
            }
            if in_block && t == ")" {
                in_block = false;
                continue;
            }
            let body = if in_block {
                Some(t)
            } else {
                t.strip_prefix("require ")
            };
            if let Some(b) = body {
                let mut parts = b.split_whitespace();
                if let (Some(name), Some(ver)) = (parts.next(), parts.next())
                    && !name.starts_with("//")
                {
                    pkgs.push(LockedPackage {
                        ecosystem: "Go".into(),
                        name: name.to_string(),
                        version: ver.trim_start_matches('v').to_string(),
                    });
                }
            }
        }
    }

    // Deduplicate deterministically
    let mut seen: BTreeMap<(String, String, String), LockedPackage> = BTreeMap::new();
    for p in pkgs {
        seen.entry((p.ecosystem.clone(), p.name.clone(), p.version.clone()))
            .or_insert(p);
    }
    seen.into_values().collect()
}

/// Checks local lockfiles against Google's public OSV.dev advisory database (defensive SCA).
pub struct OsvAuditTool;

impl Tool for OsvAuditTool {
    fn read_only(&self) -> bool {
        true
    }

    fn requires_approval(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "osv_audit".into(),
            description: "Parse local lockfiles (Cargo.lock, package-lock.json, requirements.txt, go.mod) and check packages for known CVEs via https://api.osv.dev/v1/querybatch (or list inventory offline).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "offline": { "type": "boolean", "default": false, "description": "If true, only list parsed lockfile packages without querying osv.dev" },
                    "limit": { "type": "integer", "default": 100 }
                }
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let offline = args["offline"].as_bool().unwrap_or(false);
            let limit = args["limit"].as_u64().unwrap_or(100).min(250) as usize;
            let mut pkgs = parse_workspace_lockfiles(&ctx.workspace);
            if pkgs.is_empty() {
                return Ok(
                    "No supported lockfiles (Cargo.lock, package-lock.json, requirements.txt, go.mod) found in workspace root."
                        .into(),
                );
            }
            pkgs.truncate(limit);

            if offline {
                let mut lines = vec![format!("Parsed {} locked packages (offline mode):", pkgs.len())];
                for p in &pkgs {
                    lines.push(format!("- [{}] {}@{}", p.ecosystem, p.name, p.version));
                }
                return Ok(lines.join("\n"));
            }

            let queries: Vec<Value> = pkgs
                .iter()
                .map(|p| {
                    json!({
                        "version": p.version,
                        "package": {
                            "name": p.name,
                            "ecosystem": p.ecosystem
                        }
                    })
                })
                .collect();

            let client = Client::builder()
                .timeout(Duration::from_secs(20))
                .user_agent(concat!("SynCode-SCA/", env!("CARGO_PKG_VERSION")))
                .build()?;

            let resp = client
                .post("https://api.osv.dev/v1/querybatch")
                .json(&json!({ "queries": queries }))
                .send()
                .await?;
            let status = resp.status();
            let raw = resp.text().await?;
            if !status.is_success() {
                return Err(SynCodeError::Tool {
                    tool: "osv_audit".into(),
                    message: format!("OSV API returned HTTP {status}: {}", raw.chars().take(200).collect::<String>()),
                });
            }

            let parsed: Value = serde_json::from_str(&raw)?;
            let results = parsed["results"].as_array().cloned().unwrap_or_default();
            let mut findings = Vec::new();
            for (pkg, res) in pkgs.iter().zip(results.iter()) {
                if let Some(vulns) = res["vulns"].as_array()
                    && !vulns.is_empty()
                {
                    let ids: Vec<String> = vulns
                        .iter()
                        .filter_map(|v| v["id"].as_str().map(ToString::to_string))
                        .collect();
                    findings.push(format!(
                        "- [{}] {}@{} -> {} advisory(ies): {}",
                        pkg.ecosystem,
                        pkg.name,
                        pkg.version,
                        ids.len(),
                        ids.join(", ")
                    ));
                }
            }

            if findings.is_empty() {
                Ok(format!(
                    "Checked {} locked package(s) against OSV.dev — 0 known advisories reported.",
                    pkgs.len()
                ))
            } else {
                Ok(format!(
                    "Checked {} locked package(s) against OSV.dev — {} vulnerable package(s):\n{}",
                    pkgs.len(),
                    findings.len(),
                    findings.join("\n")
                ))
            }
        })
    }
}

/// Read-only query over the automatic `claude-mem` workspace observation store.
pub struct MemorySearchTool;

impl Tool for MemorySearchTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "memory_search".into(),
            description: "Search persistent workspace memory (captured automatically from prior findings, fixes, and sessions). Read-only — memory capture happens automatically.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Keyword or empty string for top relevant observations" },
                    "limit": { "type": "integer", "default": 12 }
                }
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let query = args["query"].as_str().unwrap_or("");
            let limit = args["limit"].as_u64().unwrap_or(12).min(40) as usize;
            let items = ctx.memory.search(query, limit)?;
            if items.is_empty() {
                return Ok("No matching workspace memory observations found.".into());
            }
            let lines: Vec<String> = items
                .into_iter()
                .map(|m| {
                    format!(
                        "- [{} | hits={}] {} — {} (tags: {})",
                        m.category, m.relevance_hits, m.title, m.detail, m.tags
                    )
                })
                .collect();
            Ok(lines.join("\n"))
        })
    }
}

/// Instant offline CWE encyclopedia + live OSV / CVE advisory lookup tool.
pub fn lookup_cwe_offline(cwe_id: &str) -> Option<(&'static str, &'static str, &'static str)> {
    let digits = cwe_id
        .trim()
        .to_ascii_uppercase()
        .strip_prefix("CWE-")
        .unwrap_or(cwe_id.trim())
        .to_string();
    match digits.as_str() {
        "20" => Some(("CWE-20", "Improper Input Validation", "Validate type, bounds, schema, and canonical encoding at every trust boundary before use.")),
        "22" => Some(("CWE-22", "Path Traversal", "Canonicalize paths against an allowlisted root directory and reject `..`, symlinks escaping root, and absolute paths.")),
        "78" => Some(("CWE-78", "OS Command Injection", "Use parameterized exec APIs (argv arrays) without a shell; never interpolate untrusted input into shell commands.")),
        "79" => Some(("CWE-79", "Cross-Site Scripting (XSS)", "Apply context-aware output encoding, avoid innerHTML/dangerouslySetInnerHTML, and enforce a strict CSP without unsafe-inline.")),
        "89" => Some(("CWE-89", "SQL Injection", "Use parameterized queries / prepared statements for all dynamic values; allowlist identifiers like ORDER BY columns.")),
        "94" => Some(("CWE-94", "Code Injection", "Avoid eval/new Function/dynamic template compilation on untrusted inputs; isolate untrusted logic in a sandbox.")),
        "119" => Some(("CWE-119", "Improper Restriction of Operations within Memory Buffer", "Use bounds-checked slices/safe languages; verify length invariants before every copy or index.")),
        "200" => Some(("CWE-200", "Exposure of Sensitive Information", "Filter error responses, strip internal stack traces/tokens, and enforce field-level response DTOs.")),
        "269" => Some(("CWE-269", "Improper Privilege Management", "Enforce least privilege and verify explicit role/scope claims server-side on every privileged mutation.")),
        "287" => Some(("CWE-287", "Improper Authentication", "Verify cryptographic session/JWT signatures, issuer, audience, and expiry server-side before authorizing actions.")),
        "295" => Some(("CWE-295", "Improper Certificate Validation", "Keep TLS hostname and chain verification enabled; never disable certificate validation in production clients.")),
        "327" => Some(("CWE-327", "Use of Broken or Risky Cryptographic Algorithm", "Use AEAD ciphers (AES-256-GCM / ChaCha20-Poly1305), SHA-256+, and Argon2id/scrypt for password hashing.")),
        "352" => Some(("CWE-352", "Cross-Site Request Forgery (CSRF)", "Verify Origin/Referer, use SameSite=Lax/Strict cookies, and require anti-CSRF tokens or custom non-simple headers.")),
        "362" => Some(("CWE-362", "Race Condition (TOCTOU)", "Use atomic DB transactions, row-level locks (`SELECT ... FOR UPDATE`), or unique idempotency keys for balance/state mutations.")),
        "400" => Some(("CWE-400", "Uncontrolled Resource Consumption (DoS)", "Enforce request body limits, pagination caps, timeouts, rate limits, and bounded regex/decompression budgets.")),
        "416" => Some(("CWE-416", "Use After Free", "Ensure deterministic ownership/lifetimes (RAII/smart pointers/Rust borrow checker) and nullify freed handles.")),
        "502" => Some(("CWE-502", "Deserialization of Untrusted Data", "Use strict schema-validated data formats (JSON/Protobuf) instead of native object serialization (pickle/Java/YAML load).")),
        "601" => Some(("CWE-601", "URL Redirection to Untrusted Site (Open Redirect)", "Allow only relative paths starting with single `/` or exact host matches against a static allowlist.")),
        "611" => Some(("CWE-611", "Improper Restriction of XML External Entity (XXE)", "Disable DTD processing and external entity resolution in all XML parsers.")),
        "639" => Some(("CWE-639", "Authorization Bypass Through User-Controlled Key (IDOR)", "Scope every DB lookup by authenticated `tenant_id`/`owner_id` (e.g. `WHERE id = ? AND owner_id = ?`).")),
        "787" => Some(("CWE-787", "Out-of-Bounds Write", "Validate destination buffer capacity and integer arithmetic for overflow prior to every write.")),
        "798" => Some(("CWE-798", "Use of Hard-Coded Credentials", "Move secrets to environment/KMS vaults, rotate exposed credentials immediately, and enforce CI secret scanning.")),
        "862" => Some(("CWE-862", "Missing Authorization", "Attach explicit authentication + authorization middleware to every non-public route handler by default.")),
        "863" => Some(("CWE-863", "Incorrect Authorization", "Enforce object-level and function-level RBAC/ABAC checks matching the exact action and resource owner.")),
        "918" => Some(("CWE-918", "Server-Side Request Forgery (SSRF)", "Validate destination URLs against an allowlist of public hosts, block RFC1918/loopback/link-local IPs after DNS resolution, and disable redirects.")),
        "1321" => Some(("CWE-1321", "Prototype Pollution", "Block `__proto__`, `constructor`, and `prototype` keys during object merges or use `Object.create(null)` / `Map`.")),
        _ => None,
    }
}

pub struct CveCweLookupTool;

impl Tool for CveCweLookupTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "cve_cwe_lookup".into(),
            description: "Look up a CWE weakness (instant offline taxonomy + remediation), CVE ID (MITRE CVE / OSV), or OSV/GHSA/RUSTSEC advisory ID.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Identifier such as CWE-639, CVE-2024-3094, GHSA-..., or RUSTSEC-..."
                    },
                    "offline": {
                        "type": "boolean",
                        "default": false,
                        "description": "If true, skip external OSV/CVE API lookups and only resolve offline CWE references"
                    }
                },
                "required": ["id"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, _ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let raw = args["id"].as_str().unwrap_or("").trim();
            let offline = args["offline"].as_bool().unwrap_or(false);
            if raw.is_empty() {
                return Err(SynCodeError::Tool {
                    tool: "cve_cwe_lookup".into(),
                    message: "id is required (e.g. CWE-639, CVE-2024-..., GHSA-...)".into(),
                });
            }
            let upper = raw.to_ascii_uppercase();

            // 1. CWE instant offline lookup
            if upper.starts_with("CWE-") {
                let num = upper.strip_prefix("CWE-").unwrap_or("");
                if let Some((code, title, fix)) = lookup_cwe_offline(&upper) {
                    return Ok(format!(
                        "# {code}: {title}\n- Reference: https://cwe.mitre.org/data/definitions/{num}.html\n- Remediation Guidance: {fix}"
                    ));
                }
                return Ok(format!(
                    "# {upper}\n- Reference: https://cwe.mitre.org/data/definitions/{num}.html\n- Note: Not in built-in top-26 quick table; consult MITRE CWE definition URL."
                ));
            }

            if offline {
                return Ok(format!(
                    "Offline mode enabled; cannot fetch live advisory for '{upper}'. Reference: https://osv.dev/vulnerability/{upper}"
                ));
            }

            let client = Client::builder()
                .timeout(Duration::from_secs(15))
                .user_agent(concat!("SynCode-Advisory/", env!("CARGO_PKG_VERSION")))
                .build()?;

            // 2. OSV.dev advisory lookup (supports CVE-*, GHSA-*, RUSTSEC-*, PYSEC-*, GO-*)
            let osv_url = format!("https://api.osv.dev/v1/vulns/{upper}");
            if let Ok(resp) = client.get(&osv_url).send().await
                && resp.status().is_success()
                && let Ok(val) = resp.json::<Value>().await
            {
                let summary = val["summary"].as_str().unwrap_or("(no summary)");
                let details: String = val["details"]
                    .as_str()
                    .unwrap_or("")
                    .chars()
                    .take(800)
                    .collect();
                let aliases: Vec<&str> = val["aliases"]
                    .as_array()
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let sev = val["database_specific"]["severity"]
                    .as_str()
                    .or_else(|| val["severity"][0]["score"].as_str())
                    .unwrap_or("unspecified");
                return Ok(format!(
                    "# Advisory {upper} (OSV.dev)\n- Severity / Vector: {sev}\n- Aliases: {}\n- Summary: {summary}\n- Details:\n{details}\n- URL: https://osv.dev/vulnerability/{upper}",
                    if aliases.is_empty() { "none".into() } else { aliases.join(", ") }
                ));
            }

            // 3. Fallback to official MITRE CVE Services API for CVE-* IDs
            if upper.starts_with("CVE-") {
                let cve_url = format!("https://cveawg.mitre.org/api/cve/{upper}");
                if let Ok(resp) = client.get(&cve_url).send().await
                    && resp.status().is_success()
                    && let Ok(val) = resp.json::<Value>().await
                {
                    let cna = &val["containers"]["cna"];
                    let desc = cna["descriptions"]
                        .as_array()
                        .and_then(|arr| arr.first())
                        .and_then(|d| d["value"].as_str())
                        .unwrap_or("(no description)");
                    let title = cna["title"].as_str().unwrap_or(&upper);
                    return Ok(format!(
                        "# {upper}: {title} (MITRE CVE)\n- Description: {}\n- Reference: https://nvd.nist.gov/vuln/detail/{upper}",
                        desc.chars().take(900).collect::<String>()
                    ));
                }
            }

            Ok(format!(
                "No live OSV/MITRE advisory found for '{upper}'. Check https://osv.dev/vulnerability/{upper} or https://nvd.nist.gov/vuln/detail/{upper}."
            ))
        })
    }
}
