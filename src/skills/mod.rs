use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::Result;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub body: String,
    pub builtin: bool,
}

pub fn builtin_skills() -> Vec<Skill> {
    vec![
        Skill {
            name: "token-efficiency".into(),
            description: "MiniMax/Harness-2 style context diet & parallel JS tool batching.".into(),
            body: concat!(
                "- Batch independent read-only lookups in a single parallel tool turn instead of serial back-and-forth.\n",
                "- Prefer grep_search and targeted read_file_range windows over dumping whole files.\n",
                "- When a tool output spills to .syncode/artifacts/, inspect only the relevant line window."
            ).into(),
            builtin: true,
        },
        Skill {
            name: "verified-findings".into(),
            description: "SWIFT evidence-gated bug & vulnerability verification discipline.".into(),
            body: concat!(
                "- Never report a speculative hunch as a finding: verify exact file:line or live response proof first.\n",
                "- Always explain the boundary crossed, minimal reproduction steps, and concrete remediation diff.\n",
                "- Isolate every verified code fix onto its own branch via queue_git_fix."
            ).into(),
            builtin: true,
        },
        Skill {
            name: "api-auth-audit".into(),
            description: "Systematic authorization, IDOR, race-condition, and JWT hygiene review.".into(),
            body: concat!(
                "- Map every route handler and verify auth/ownership guards execute BEFORE state mutations or response writes.\n",
                "- Check multi-tenant object lookups for missing tenant/owner scoping.\n",
                "- Inspect credit, coupon, and balance mutations for TOCTOU races lacking atomic DB locks or unique idempotency keys."
            ).into(),
            builtin: true,
        },
        Skill {
            name: "binary-triage".into(),
            description: "Structured ELF/PE/Mach-O reverse engineering & defensive static triage.".into(),
            body: concat!(
                "- Run binary_inspect first to map format, arch, section entropy (>7.2 flags packing), and suspicious API indicators.\n",
                "- Never execute untrusted samples; cross-reference offsets and symbols with binary_disasm."
            ).into(),
            builtin: true,
        },
    ]
}

/// Loads built-in skills merged with user-authored Markdown files in `.syncode/skills/*.md`.
pub fn load_all_skills(skills_dir: &Path) -> Vec<Skill> {
    let mut skills = builtin_skills();
    if let Ok(entries) = fs::read_dir(skills_dir) {
        let mut custom = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if let Ok(body) = fs::read_to_string(&path) {
                let first = body
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("Custom workspace skill")
                    .trim_start_matches('#')
                    .trim()
                    .to_string();
                custom.push(Skill {
                    name: stem.to_string(),
                    description: first,
                    body: body.trim().to_string(),
                    builtin: false,
                });
            }
        }
        custom.sort_by(|a, b| a.name.cmp(&b.name));
        skills.extend(custom);
    }
    skills
}

pub fn save_custom_skill(skills_dir: &Path, name: &str, body: &str) -> Result<Skill> {
    let clean: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    let final_name = if clean.is_empty() {
        "custom-skill".to_string()
    } else {
        clean
    };
    fs::create_dir_all(skills_dir)?;
    let path = skills_dir.join(format!("{final_name}.md"));
    fs::write(&path, body.trim())?;
    let desc = body
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("Custom workspace skill")
        .trim_start_matches('#')
        .trim()
        .to_string();
    Ok(Skill {
        name: final_name,
        description: desc,
        body: body.trim().to_string(),
        builtin: false,
    })
}

/// Renders active skills deterministically for inclusion in the sealed byte-identical prefix.
pub fn render_active_skills(skills_dir: &Path, active_names: &[String]) -> String {
    if active_names.is_empty() {
        return String::new();
    }
    let all = load_all_skills(skills_dir);
    let mut selected: Vec<&Skill> = all
        .iter()
        .filter(|s| active_names.iter().any(|n| n.eq_ignore_ascii_case(&s.name)))
        .collect();
    selected.sort_by(|a, b| a.name.cmp(&b.name));

    let mut out = String::new();
    for skill in selected {
        out.push_str(&format!("### Skill: {}\n{}\n\n", skill.name, skill.body));
    }
    out.trim().to_string()
}
