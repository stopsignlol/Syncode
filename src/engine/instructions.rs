use std::fs;
use std::path::Path;

/// Hierarchical project instruction loader inspired by Codex (`AGENTS.md`) and Claude Code (`CLAUDE.md`).
/// Discovers `SYNTAX.md`, `AGENTS.override.md`, `AGENTS.md`, and `CLAUDE.md` in the workspace
/// deterministically (bounded to 8 KiB) for sealing once into the byte-identical prefix.
pub fn discover_project_instructions(workspace: &Path) -> Option<String> {
    const CANDIDATES: &[&str] = &[
        "SYNTAX.md",
        "AGENTS.override.md",
        "AGENTS.md",
        "CLAUDE.md",
    ];
    const MAX_TOTAL_CHARS: usize = 8_192;

    let mut sections = Vec::new();
    let mut used = 0usize;

    for filename in CANDIDATES {
        let p = workspace.join(filename);
        if !p.is_file() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&p) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let remaining = MAX_TOTAL_CHARS.saturating_sub(used);
        if remaining < 64 {
            break;
        }
        let clipped: String = trimmed.chars().take(remaining).collect();
        used += clipped.len();
        sections.push(format!("### {filename}\n{clipped}"));
    }

    if sections.is_empty() {
        None
    } else {
        Some(sections.join("\n\n"))
    }
}
