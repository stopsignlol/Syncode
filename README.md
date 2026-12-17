# SynCode

**Lightweight, open-source Rust agent harness for deep bug fixing, authorized security auditing, reverse engineering, defensive triage, local Hugging Face GGUF models, and isolated Git fix queues.**

Built as the local companion to [syntax.rip](https://syntax.rip).

## Highlights & Architecture

SynCode synthesizes the strongest systems ideas from **Codex CLI**, **Claude Code**, **T3 Code**, **MiniMax Code**, **Google Harness²**, **Decepticon**, **Hermes Agent**, **Artex**, and **Swift (V1 & V2)** into one fast, zero-bloat Rust binary:

- **Byte-Identical Prefix Caching (`src/provider/cache.rs`):** Mode prompt, auto-discovered `SYNTAX.md` / `AGENTS.md` / `CLAUDE.md`, custom startup prompt, active skills, initial FTS5 memory digest, pinned scope, workspace map, and tool contracts (with deferred MCP indexing) seal into a deterministic SHA-256 prefix with zero volatile timestamps.
- **MiniMax-Style Context Diet & JS Parallel Batching (`src/engine/compaction.rs`, `src/engine/parallel_js.rs`):**
  - Strips bulky tool-call input arguments immediately upon recording into model history so only compact outputs occupy prompt budget.
  - Full UI chat transcripts stay in SQLite (`chat_turns`), while the LLM sees a bounded rolling window with automatic epoch compaction.
  - Concurrent read-only inspections via JavaScript syntax (`await Promise.all([read_file_range(...), grep_search(...), route_audit(...)])`) powered by `tokio::task::JoinSet`.
- **Multi-File Atomic `apply_patch` & Sampled Symbol Outlines (`src/tools/patch.rs`, `src/tools/fs.rs`):** Codex-style multi-hunk atomic patches + Swift-style sampled declaration maps with SHA-256 digests on large file reads.
- **Unified Bugs + Vulnerabilities Findings Board & Auto Report Drafts (`src/tools/findings.rs`, `src/reports/`):** Track both software bugs and security vulnerabilities across lifecycle statuses (`Pending Verification`, `Verified`, `Fixed`, `Reported`, `Deployed`, `Dismissed`) with exact FIRST.org **CVSS 3.1** scoring, **CVSS 4.0** validation, isolated `syntax-rip/fix-*` branches, and 1-click Markdown PoC + remediation report drafting.
- **Authorized Security & Advisory Suite (`src/tools/security.rs`):** `scope_check`, `http_security_headers`, `jwt_inspect`, `secret_scan` (auto-redacted), `route_audit`, `js_bundle_inspect`, `osv_audit` (Cargo/npm/PyPI/Go lockfile CVE checks), **`cve_cwe_lookup`** (instant offline CWE encyclopedia + live OSV/MITRE CVE lookup), `cvss_score`, and pure-Rust ELF/PE/Mach-O `binary_inspect` & `binary_disasm`.
- **Togglable Isolated Subagents, Finding Retester & Side Questions (`src/engine/mod.rs`):** Toggle `spawn_subagent` and `retest_finding` on/off in Settings; ask cache-preserving Side Questions (`POST /api/side-question`) without polluting main chat history.
- **Deterministic Hooks & Per-Turn Rewind Checkpoints (`src/engine/hooks.rs`, `src/git/checkpoints.rs`):** `.syncode/hooks.json` `PreToolUse`/`PostToolUse` rules + automatic per-turn file snapshots with diff viewer and 1-click rewind.
- **6 Effort Modes + Ask/Turbo Permissions + Passive FTS5 Memory (`src/config.rs`, `src/engine/memory.rs`):** `light`, `medium`, `high`, `extra_high`, `ultra`, and `persistent` (24/7 autonomous multi-epoch), `ask` vs. `turbo` tool permissions, and SQLite FTS5 BM25 memory + `crystallize_skill`.
- **Multi-Provider Support (`src/provider/`):** Use **Syntax.rip** (default cached balance), **OpenRouter API** (`OPENROUTER_API_KEY` or saved in Settings), any **Custom OpenAI-Compatible API** (Together, Groq, vLLM, LM Studio, self-hosted endpoints), or **1-Click Local Hugging Face GGUF Models** (`src/local_models/`): scans host GPU/VRAM, CPU, RAM, and disk; rates quantizations (`Fits GPU`, `Hybrid GPU + RAM`, `CPU / RAM Only`, `Too Large`); streams downloads with live progress bars and persistent background toast notifications; and auto-provisions `llama-server` / Ollama.
- **Local PC Remote Control via `syntax.rip` (`syncode connect`):** Pair your local PC to your `syntax.rip` account/subscription so you can control your own machine, local repos, and local GPU models straight from `https://syntax.rip/app/` alongside hosted cloud workspaces.

## Quick Start (v1.0 Beta)

Build both the native desktop app (`SynCode`) and CLI (`syncode`):

```bash
cargo build --release --bins
```

- **Desktop App:** Launch `target/release/syncode-desktop.exe` (or `SynCode.exe` if copied out — zero console popup, instant native dark WebView2 window).
- **CLI / Server:** `./target/release/syncode doctor`, `./target/release/syncode serve --port 8787 --open`, or `./target/release/syncode models scan`.
- **OpenRouter Free / GLM 5.4 Trial:** Open **Settings -> Providers & API**, choose **OpenRouter API**, paste your `sk-or-v1-...` key (or set `OPENROUTER_API_KEY`), and click **1-Click GLM Latest (Free)** (`~z-ai/glm-latest:free`) or `z-ai/glm-5.4`.

```bash
export SYNTAX_API_KEY="sk-syn_..."

# Launch the Trace-styled local dark Web Workspace (includes Local HF Models + Findings Board)
syncode serve --port 8787

# Interactive CLI session
syncode chat --mode bugs --effort high --permission ask

# Autonomous persistent audit
syncode audit --mode security --effort persistent --permission turbo --allow-hosts "api.example.com" "Audit routes and auth boundaries"

# Inspect findings, reports, checkpoints, memory, skills, MCP plugins, and local models
syncode findings
syncode report fnd_...
syncode fixes list
syncode checkpoints list
syncode memory
syncode skills
syncode plugins list
syncode models search "qwen3 coder"
```

## Verification

```bash
cargo clippy --all-targets -- -D warnings
cargo test
```

## License

MIT — audit every line before running it on your machine.
