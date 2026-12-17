<div align="center">
  <img src="assets/logo.png" alt="SynCode" width="100" />
  <h1>SynCode</h1>
  <p><strong>One workspace for deep technical work.</strong></p>
  <p>Open-source Rust agent harness for coding, debugging, authorized security review, binary inspection, research and local AI.</p>
  <p>
    <a href="https://syntax.rip">Syntax</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="docs/reliability-roadmap.md">Roadmap</a>
  </p>
  <img alt="Rust" src="https://img.shields.io/badge/Rust-2024-222222?logo=rust&logoColor=white" />
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-222222" />
  <img alt="Status: beta" src="https://img.shields.io/badge/Status-Beta-8342ff" />
</div>

---

## Built for real work

SynCode is the local companion to Syntax. It combines a native desktop workspace, a CLI, model routing, local GGUF model management, a findings board and Git-based remediation.

| Capability | What it does |
| --- | --- |
| Agent runtime | Coding, debugging, research and authorized review workflows |
| Findings | Candidate bugs and vulnerabilities, operator review, report drafts |
| Git | Queued fix branches, diffs, merge and rewind controls |
| Models | Syntax, OpenRouter, OpenAI-compatible endpoints and local GGUF |
| Context | Deterministic system prefix, bounded history and cache telemetry |
| Extensions | Skills, MCP, hooks and optional subagents |

**Beta:** these capabilities are under active development. Do not assume that a model-generated finding is verified, that provider caching is guaranteed, or that a local model will run on every machine. See the [reliability roadmap](docs/reliability-roadmap.md) for acceptance gates.

## Quick start

Install the Rust stable toolchain with support for edition 2024. On Windows, install the MSVC C++ build tools and WebView2 Runtime.

```powershell
git clone https://github.com/stopsignlol/Syncode.git
cd Syncode
cargo build --release --locked --bins
.\target\release\syncode-desktop.exe
```

For the CLI:

```text
syncode doctor
syncode serve --port 8787 --open
syncode chat --mode general --effort high --permission ask
syncode findings
syncode models scan
```

Open **Settings → Providers** to configure your provider. Use **Models** to configure context limits or browse compatible Hugging Face GGUF models. Provider access and model availability vary; use a supported model ID from the provider.

## Architecture

```text
Desktop WebView / CLI
         |
   Local Axum API
         |
     Agent runtime
      /    |    \
 Models  Tools  Workspace
           |        |
       Skills/MCP  SQLite + artifacts + Git
```

| Directory | Responsibility |
| --- | --- |
| `src/engine/` | Execution loop, compaction, memory and hooks |
| `src/provider/` | Model adapters and prompt-prefix serialization |
| `src/web/` | Local web API and desktop interface |
| `src/local_models/` | Hardware discovery, downloads and runtime setup |
| `src/tools/` | Tool implementations |
| `src/git/` | Fix queues and checkpoints |

## Development

```text
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
cargo build --locked --release --bins
```

Report reproducible bugs with the SynCode version, OS, model/provider, sanitized error details and exact reproduction steps. Never include API keys, private source or sensitive findings in public issues.

SynCode is intended for authorized work. Review generated code and findings, keep testing within permission boundaries, and isolate untrusted files.

## License

MIT. See [LICENSE](LICENSE).

<div align="center">
  <sub>Built for deep technical work. All of it.</sub>
</div>
