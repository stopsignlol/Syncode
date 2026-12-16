pub mod cvss;

use crate::engine::worklog::{Finding, QueuedFixRecord};
use crate::reports::cvss::evaluate_cvss_vector;

/// Generates a clean, submission-ready Markdown triage & remediation report
/// suitable for HackerOne, Bugcrowd, internal security reviews, or GitHub PRs.
pub fn render_finding_report(finding: &Finding, linked_fix: Option<&QueuedFixRecord>) -> String {
    let sev_upper = finding.severity.to_ascii_uppercase();
    let kind_label = if finding.kind == "vulnerability" {
        "Security Vulnerability"
    } else {
        "Software Defect / Logic Bug"
    };

    let mut md = String::with_capacity(2048);
    md.push_str(&format!("# [{sev_upper}] {}\n\n", finding.title));
    md.push_str("| Field | Value |\n");
    md.push_str("| --- | --- |\n");
    md.push_str(&format!("| **Finding ID** | `{}` |\n", finding.id));
    md.push_str(&format!("| **Classification** | {kind_label} |\n"));
    md.push_str(&format!("| **Severity** | **{sev_upper}** |\n"));
    md.push_str(&format!("| **Disposition** | `{}` |\n", finding.status));
    md.push_str(&format!("| **Affected Location** | `{}` |\n", finding.location));
    md.push_str(&format!("| **Evidence Digest** | `{}` |\n", finding.evidence_hash));

    // If a CVSS vector appears in summary or proof, score/validate it deterministically.
    if let Some(vec_str) = extract_cvss_vector(&finding.summary)
        .or_else(|| extract_cvss_vector(&finding.proof))
        && let Ok(cvss) = evaluate_cvss_vector(&vec_str)
    {
        if let Some(score) = cvss.base_score {
            md.push_str(&format!(
                "| **CVSS {}** | **{:.1}** (`{}`) |\n",
                cvss.version, score, cvss.vector
            ));
        } else {
            md.push_str(&format!(
                "| **CVSS {}** | `{}` (validated) |\n",
                cvss.version, cvss.vector
            ));
        }
    }

    if let Some(fix) = linked_fix {
        md.push_str(&format!(
            "| **Isolated Fix Branch** | `{}` (`{}`) |\n",
            fix.branch_name, fix.status
        ));
    }
    md.push_str("\n## Summary & Root Cause\n\n");
    md.push_str(&finding.summary);
    md.push_str("\n\n## Verified Proof of Concept / Reproduction\n\n```\n");
    md.push_str(&finding.proof);
    md.push_str("\n```\n");

    md.push_str("\n## Remediation & Patch\n\n");
    if let Some(fix) = linked_fix {
        md.push_str(&format!(
            "A verified patch has been isolated on branch `{}` (commit `{}` against `{}`):\n\n",
            fix.branch_name, fix.commit_sha, fix.base_branch
        ));
        if !fix.diff_preview.trim().is_empty() {
            md.push_str("```diff\n");
            md.push_str(fix.diff_preview.trim());
            md.push_str("\n```\n\n");
        }
        if !fix.verification_log.trim().is_empty() {
            md.push_str("### Verification Output\n\n```\n");
            md.push_str(fix.verification_log.trim());
            md.push_str("\n```\n");
        }
    } else {
        md.push_str(
            "Enforce validation / authorization checks prior to state mutation or response serialization, and add a regression test covering the reproduction path above.\n",
        );
    }

    md.push_str(
        "\n---\n*Drafted deterministically by SynCode (`syntax.rip`). Review and validate every step before external submission.*\n",
    );
    md
}

fn extract_cvss_vector(text: &str) -> Option<String> {
    for prefix in ["CVSS:3.1/", "CVSS:4.0/"] {
        if let Some(idx) = text.find(prefix) {
            let slice = &text[idx..];
            let end = slice
                .find(|c: char| c.is_whitespace() || matches!(c, ')' | ']' | ',' | '`'))
                .unwrap_or(slice.len());
            return Some(slice[..end].to_string());
        }
    }
    None
}
