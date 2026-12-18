# SynCode: reliability and UI release gates

This document distinguishes code changes from verified runtime behavior. Do not mark a gate complete until the actual test passes.

## First pass

- [ ] Windows build, formatting, lint and test suite pass.
- [ ] Real provider errors (401, 429, timeout, unsupported request, empty result) remain visible after refresh. Stored errors survive restart. No keys in errors.
- [ ] Approval errors use the same presentation and do not silently discard pending work.
- [ ] Custom Windows titlebar drag, double-click maximize, minimize, restore, close, snap, resizing, DPI scaling and keyboard shortcuts work. Native browser mode remains unaffected.
- [ ] Startup transition is quick and respects reduced-motion settings.
- [ ] Hardware probing does not open visible PowerShell or GPU utility windows.
- [ ] Composer shows clean model labels, effort and permissions. Context lives in Models.
- [ ] Settings writes are serialized; failures never show a success toast.
- [ ] Direct DeepSeek and GLM provider presets accept their own credentials and exact model IDs; test with mock server first, then an opt-in live request.
- [ ] Model-created findings are pending verification; operator can review evidence and linked Git actions.
- [ ] Git merge/revert failures remain visible.

## Workspace and session architecture (not implemented by this pass)

Global app data: settings, provider credentials (OS credential store), approved skills, MCP configuration, verified model assets/runtime and shared tool binaries. Each chat owns a unique immutable workspace ID, its own SQLite state, transcript, artifacts, downloads, repository clones and browser profile. No shared mutable chat directories. Subagents inherit only their parent workspace and permission boundaries.

Add a workspace catalog and migration that never destroys user files; existing projects open explicitly and new conversations create new directories. Test switching, restarting, concurrent jobs and cross-workspace isolation. Do not claim this is finished until those tests pass.

## UI and model management

- Unified Models screen: configurable picker entries with stable provider/model IDs, per-model context and settings, installed models, catalog search and compatibility.
- Locally bundled official or licensed model-family logos; validate aliases (NVIDIA/Nemotron, Meta, Google/Gemma/Gemini, GLM, DeepSeek, Anthropic, OpenAI, Qwen, MiniMax and other families). Unknown families get a neutral fallback. Never fetch arbitrary remote icons during private work.
- Minimal neutral surfaces with accent colors derived from the existing logo. Preserve the six-position effort slider. Use accessible icons, tooltips and keyboard navigation.
- Voice input with explicit microphone permission and an honest unavailable state if the local speech backend is absent. Optional speech playback.
- Browser inspector for user-controlled and authorized sessions only; display actual runtime events rather than fake cursor animation.
- General, Providers, Models, Skills & MCP and Network settings; proxy configuration with credential protection and explicit consent.
- Findings integrated with evidence, review history, linked fix branches, independent merge/revert, and clear distinctions between candidate, verified, fixed and deployed. Never treat a model-provided proof string as independently verified.

## Context and execution

- Keep full durable transcript separate from provider context. Preserve user constraints, decisions and unresolved tasks across compaction; retain immutable references to archived records.
- Validate serialized prefix equality and actual provider cache telemetry; fixed cache points and deterministic schema ordering; report estimated versus billed tokens separately.
- Persistent means goal-directed bounded work, not a 24/7 promise. Define success criteria, explicit budget, cancellation, blocked/stalled states and resumable checkpoints. Never claim a goal is achieved simply because a model says so.
- Keep stateful approval and cancellation transitions durable. Test restart recovery, retries, repeated events, and provider compatibility on benign fixtures.
- Local model setup must verify artifact integrity, available disk/RAM/VRAM, runtime compatibility, cancellation, partial download recovery and actual inference before marking Ready.
- Review all process spawning sites for Windows console behavior; the first pass only covers hardware probes.

## Cloud later

Separate cloud control plane and isolated execution environments. Remote PC pairing must use explicit consent, per-device authentication, scoped permissions, revocation, visible activity and encrypted transport. Do not expose the local API directly to the public Internet. No cloud deployment or website redesign until local release gates pass.

## Windows build

Use stable Rust, MSVC build tools and WebView2. Run cargo fmt, clippy, test and release build. Launch the newly built executable in a disposable test workspace. Record exact results and failures; never substitute an old binary for a new build.
