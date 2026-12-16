use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};
use crate::tools::{Tool, ToolContext};

/// Exact CVSS 3.1 scorer and CVSS 4.0 vector validator (adopted from SWIFT V2 `cvss.js`).
/// Never fabricates a CVSS 4.0 numerical score from memory — validates all 11 mandatory
/// metrics cleanly and scores CVSS 3.1 directly from FIRST.org specification formulas.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CvssAssessment {
    pub version: String,
    pub vector: String,
    pub base_score: Option<f64>,
    pub severity: Option<String>,
    pub note: String,
}

fn roundup1(val: f64) -> f64 {
    let scaled = (val * 100_000.0).round() as i64;
    if scaled % 10_000 == 0 {
        (scaled as f64) / 100_000.0
    } else {
        (((scaled / 10_000) + 1) as f64) / 10.0
    }
}

fn severity_for_score(score: f64) -> &'static str {
    if score == 0.0 {
        "none"
    } else if score < 4.0 {
        "low"
    } else if score < 7.0 {
        "medium"
    } else if score < 9.0 {
        "high"
    } else {
        "critical"
    }
}

pub fn evaluate_cvss_vector(vector: &str) -> std::result::Result<CvssAssessment, String> {
    let trimmed = vector.trim();
    if let Some(rest) = trimmed.strip_prefix("CVSS:3.1/") {
        return score_cvss31(trimmed, rest);
    }
    if let Some(rest) = trimmed.strip_prefix("CVSS:4.0/") {
        return validate_cvss40(trimmed, rest);
    }
    Err("vector must begin with 'CVSS:3.1/' or 'CVSS:4.0/'".into())
}

fn parse_metrics(rest: &str) -> std::result::Result<HashMap<&str, &str>, String> {
    let mut map = HashMap::new();
    for seg in rest.split('/') {
        let Some((k, v)) = seg.split_once(':') else {
            return Err(format!("malformed metric segment '{seg}'"));
        };
        if map.insert(k, v).is_some() {
            return Err(format!("duplicate metric '{k}'"));
        }
    }
    Ok(map)
}

fn score_cvss31(full: &str, rest: &str) -> std::result::Result<CvssAssessment, String> {
    let m = parse_metrics(rest)?;
    let get = |k: &str| m.get(k).copied().ok_or_else(|| format!("missing CVSS 3.1 metric '{k}'"));

    let av = match get("AV")? {
        "N" => 0.85,
        "A" => 0.62,
        "L" => 0.55,
        "P" => 0.20,
        v => return Err(format!("invalid AV:{v}")),
    };
    let ac = match get("AC")? {
        "L" => 0.77,
        "H" => 0.44,
        v => return Err(format!("invalid AC:{v}")),
    };
    let scope_changed = match get("S")? {
        "U" => false,
        "C" => true,
        v => return Err(format!("invalid S:{v}")),
    };
    let pr = match (get("PR")?, scope_changed) {
        ("N", _) => 0.85,
        ("L", false) => 0.62,
        ("L", true) => 0.68,
        ("H", false) => 0.27,
        ("H", true) => 0.50,
        (v, _) => return Err(format!("invalid PR:{v}")),
    };
    let ui = match get("UI")? {
        "N" => 0.85,
        "R" => 0.62,
        v => return Err(format!("invalid UI:{v}")),
    };
    let cia = |k: &str| -> std::result::Result<f64, String> {
        match get(k)? {
            "H" => Ok(0.56),
            "L" => Ok(0.22),
            "N" => Ok(0.0),
            v => Err(format!("invalid {k}:{v}")),
        }
    };
    let c = cia("C")?;
    let i = cia("I")?;
    let a = cia("A")?;

    let iss = 1.0 - ((1.0 - c) * (1.0 - i) * (1.0 - a));
    let impact = if scope_changed {
        7.52 * (iss - 0.029) - 3.25 * (iss - 0.02).powi(15)
    } else {
        6.42 * iss
    };
    let exploitability = 8.22 * av * ac * pr * ui;
    let base = if impact <= 0.0 {
        0.0
    } else if scope_changed {
        roundup1((1.08 * (impact + exploitability)).min(10.0))
    } else {
        roundup1((impact + exploitability).min(10.0))
    };

    Ok(CvssAssessment {
        version: "3.1".into(),
        vector: full.to_string(),
        base_score: Some(base),
        severity: Some(severity_for_score(base).to_string()),
        note: "Exact FIRST.org CVSS 3.1 base score.".into(),
    })
}

fn validate_cvss40(full: &str, rest: &str) -> std::result::Result<CvssAssessment, String> {
    let m = parse_metrics(rest)?;
    let rules: &[(&str, &[&str])] = &[
        ("AV", &["N", "A", "L", "P"]),
        ("AC", &["L", "H"]),
        ("AT", &["N", "P"]),
        ("PR", &["N", "L", "H"]),
        ("UI", &["N", "P", "A"]),
        ("VC", &["H", "L", "N"]),
        ("VI", &["H", "L", "N"]),
        ("VA", &["H", "L", "N"]),
        ("SC", &["H", "L", "N"]),
        ("SI", &["H", "L", "N"]),
        ("SA", &["H", "L", "N"]),
    ];
    for (metric, allowed) in rules {
        let val = m
            .get(metric)
            .copied()
            .ok_or_else(|| format!("missing CVSS 4.0 base metric '{metric}'"))?;
        if !allowed.contains(&val) {
            return Err(format!("invalid CVSS 4.0 value {metric}:{val}"));
        }
    }
    Ok(CvssAssessment {
        version: "4.0".into(),
        vector: full.to_string(),
        base_score: None,
        severity: None,
        note: "Valid CVSS 4.0 base vector (all 11 metrics verified; platform computes MacroVector score).".into(),
    })
}

pub struct CvssScoreTool;

impl Tool for CvssScoreTool {
    fn read_only(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "cvss_score".into(),
            description: "Compute exact FIRST.org CVSS 3.1 base score and severity bucket, or validate CVSS 4.0 vector syntax without hallucinating scores.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "vector": {
                        "type": "string",
                        "description": "CVSS 3.1 or 4.0 vector string, e.g. CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N"
                    }
                },
                "required": ["vector"]
            }),
        }
    }

    fn execute<'a>(&'a self, args: Value, _ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let vector = args["vector"].as_str().unwrap_or("");
            let assessment = evaluate_cvss_vector(vector).map_err(|message| SynCodeError::Tool {
                tool: "cvss_score".into(),
                message,
            })?;
            Ok(serde_json::to_string_pretty(&assessment)?)
        })
    }
}
