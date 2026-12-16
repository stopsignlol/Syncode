use std::fs;
use std::process::Command;

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::error::{Result, SynCodeError};
use crate::provider::{BoxFuture, ToolSpec};
use crate::tools::fs::resolve_workspace_path;
use crate::tools::{Tool, ToolContext};

#[derive(Debug, Clone, Serialize)]
pub struct SectionInfo {
    pub name: String,
    pub virtual_size: u64,
    pub raw_offset: u64,
    pub raw_size: u64,
    pub entropy: f64,
    pub suspicious_packed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BinaryReport {
    pub path: String,
    pub size_bytes: usize,
    pub sha256: String,
    pub format: String,
    pub arch: String,
    pub overall_entropy: f64,
    pub sections: Vec<SectionInfo>,
    pub suspicious_indicators: Vec<String>,
    pub sample_strings: Vec<String>,
}

pub fn shannon_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut freq = [0usize; 256];
    for &b in data {
        freq[b as usize] += 1;
    }
    let len = data.len() as f64;
    let mut entropy = 0.0f64;
    for count in freq {
        if count > 0 {
            let p = (count as f64) / len;
            entropy -= p * p.log2();
        }
    }
    (entropy * 1000.0).round() / 1000.0
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let slice = bytes.get(off..off + 8)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn parse_pe(data: &[u8]) -> Option<(String, Vec<SectionInfo>)> {
    if data.len() < 0x40 || &data[0..2] != b"MZ" {
        return None;
    }
    let pe_off = read_u32_le(data, 0x3c)? as usize;
    if data.get(pe_off..pe_off + 4)? != b"PE\0\0" {
        return None;
    }
    let machine = read_u16_le(data, pe_off + 4)?;
    let num_sections = read_u16_le(data, pe_off + 6)? as usize;
    let opt_size = read_u16_le(data, pe_off + 20)? as usize;
    let arch = match machine {
        0x8664 => "x86_64",
        0x014c => "x86",
        0xaa64 => "aarch64",
        other => return Some((format!("PE(0x{other:04x})"), Vec::new())),
    }
    .to_string();

    let sec_table = pe_off + 24 + opt_size;
    let mut sections = Vec::new();
    for i in 0..num_sections.min(64) {
        let base = sec_table + i * 40;
        let Some(name_bytes) = data.get(base..base + 8) else {
            break;
        };
        let name = String::from_utf8_lossy(name_bytes)
            .trim_end_matches('\0')
            .to_string();
        let virtual_size = read_u32_le(data, base + 8).unwrap_or(0) as u64;
        let raw_size = read_u32_le(data, base + 16).unwrap_or(0) as u64;
        let raw_offset = read_u32_le(data, base + 20).unwrap_or(0) as u64;
        let slice = data
            .get(raw_offset as usize..(raw_offset + raw_size) as usize)
            .unwrap_or(&[]);
        let entropy = shannon_entropy(slice);
        sections.push(SectionInfo {
            name,
            virtual_size,
            raw_offset,
            raw_size,
            entropy,
            suspicious_packed: entropy >= 7.2 && raw_size >= 512,
        });
    }
    Some((arch, sections))
}

fn parse_elf(data: &[u8]) -> Option<(String, Vec<SectionInfo>)> {
    if data.len() < 64 || &data[0..4] != b"\x7fELF" {
        return None;
    }
    let class = data[4];
    let endian = data[5];
    if endian != 1 {
        return Some(("ELF-BE".into(), Vec::new()));
    }
    let machine = read_u16_le(data, 18)?;
    let arch = match machine {
        0x3e => "x86_64",
        0x03 => "x86",
        0xb7 => "aarch64",
        0xf3 => "riscv",
        other => return Some((format!("ELF(0x{other:04x})"), Vec::new())),
    }
    .to_string();

    let mut sections = Vec::new();
    if class == 2 {
        let shoff = read_u64_le(data, 40)? as usize;
        let shentsize = read_u16_le(data, 58)? as usize;
        let shnum = read_u16_le(data, 60)? as usize;
        let shstrndx = read_u16_le(data, 62)? as usize;
        let strtab_slice = if shstrndx < shnum && shentsize >= 64 {
            let off = shoff + shstrndx * shentsize;
            let s_off = read_u64_le(data, off + 24).unwrap_or(0) as usize;
            let s_size = read_u64_le(data, off + 32).unwrap_or(0) as usize;
            data.get(s_off..s_off.saturating_add(s_size)).unwrap_or(&[])
        } else {
            &[]
        };

        for i in 0..shnum.min(64) {
            let off = shoff + i * shentsize;
            if off + 40 > data.len() {
                break;
            }
            let name_idx = read_u32_le(data, off).unwrap_or(0) as usize;
            let name = strtab_slice
                .get(name_idx..)
                .and_then(|s| s.split(|&b| b == 0).next())
                .map(|s| String::from_utf8_lossy(s).to_string())
                .unwrap_or_default();
            if name.is_empty() {
                continue;
            }
            let raw_offset = read_u64_le(data, off + 24).unwrap_or(0);
            let raw_size = read_u64_le(data, off + 32).unwrap_or(0);
            let slice = data
                .get(raw_offset as usize..(raw_offset + raw_size) as usize)
                .unwrap_or(&[]);
            let entropy = shannon_entropy(slice);
            sections.push(SectionInfo {
                name,
                virtual_size: raw_size,
                raw_offset,
                raw_size,
                entropy,
                suspicious_packed: entropy >= 7.2 && raw_size >= 512,
            });
        }
    }
    Some((arch, sections))
}

fn extract_ascii_strings(data: &[u8], min_len: usize, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = Vec::new();
    for &b in data {
        if (0x20..=0x7e).contains(&b) {
            current.push(b);
        } else {
            if current.len() >= min_len {
                out.push(String::from_utf8_lossy(&current).to_string());
                if out.len() >= limit {
                    return out;
                }
            }
            current.clear();
        }
    }
    if current.len() >= min_len && out.len() < limit {
        out.push(String::from_utf8_lossy(&current).to_string());
    }
    out
}

pub fn inspect_binary_bytes(rel_path: &str, data: &[u8]) -> BinaryReport {
    let sha256 = hex::encode(Sha256::digest(data));
    let overall_entropy = shannon_entropy(data);

    let (format, arch, sections) = if let Some((a, s)) = parse_pe(data) {
        ("PE".to_string(), a, s)
    } else if let Some((a, s)) = parse_elf(data) {
        ("ELF".to_string(), a, s)
    } else if data.len() >= 4
        && matches!(
            &data[0..4],
            [0xfe, 0xed, 0xfa, 0xcf]
                | [0xcf, 0xfa, 0xed, 0xfe]
                | [0xca, 0xfe, 0xba, 0xbe]
        )
    {
        ("Mach-O".to_string(), "apple".to_string(), Vec::new())
    } else {
        ("Raw/Unknown".to_string(), "unknown".to_string(), Vec::new())
    };

    let all_strings = extract_ascii_strings(data, 6, 400);
    const WATCH_TOKENS: &[&str] = &[
        "VirtualAllocEx",
        "WriteProcessMemory",
        "CreateRemoteThread",
        "NtUnmapViewOfSection",
        "IsDebuggerPresent",
        "LoadLibraryA",
        "GetProcAddress",
        "WinExec",
        "URLDownloadToFile",
        "ptrace",
        "/etc/shadow",
        "http://",
        "https://",
        "UPX0",
        "UPX1",
    ];

    let mut suspicious = Vec::new();
    if overall_entropy >= 7.3 && data.len() >= 1024 {
        suspicious.push(format!("High overall Shannon entropy ({overall_entropy}) — possible packing/encryption"));
    }
    for sec in &sections {
        if sec.suspicious_packed {
            suspicious.push(format!("Section '{}' entropy {} (packed/encrypted candidate)", sec.name, sec.entropy));
        }
    }
    for s in &all_strings {
        for tok in WATCH_TOKENS {
            if s.contains(tok) {
                let note = format!("indicator '{tok}' in string: {}", s.chars().take(100).collect::<String>());
                if !suspicious.contains(&note) && suspicious.len() < 40 {
                    suspicious.push(note);
                }
            }
        }
    }

    BinaryReport {
        path: rel_path.to_string(),
        size_bytes: data.len(),
        sha256,
        format,
        arch,
        overall_entropy,
        sections,
        suspicious_indicators: suspicious,
        sample_strings: all_strings.into_iter().take(40).collect(),
    }
}

pub struct BinaryInspectTool;
impl Tool for BinaryInspectTool {
    fn read_only(&self) -> bool {
        true
    }
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "binary_inspect".into(),
            description: "Pure-Rust static inspection of ELF/PE/Mach-O binaries: SHA-256, architecture, sections, per-section Shannon entropy, packing heuristics, strings, and suspicious defensive indicators.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" }
                },
                "required": ["path"]
            }),
        }
    }
    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let rel = args["path"].as_str().unwrap_or("");
            let path = resolve_workspace_path(&ctx.workspace, rel)?;
            let meta = fs::metadata(&path)?;
            if meta.len() > 64 * 1024 * 1024 {
                return Err(SynCodeError::Tool {
                    tool: "binary_inspect".into(),
                    message: "binary exceeds 64 MiB safety limit".into(),
                });
            }
            let bytes = fs::read(&path)?;
            let report = inspect_binary_bytes(rel, &bytes);
            Ok(serde_json::to_string_pretty(&report)?)
        })
    }
}

pub struct BinaryDisasmTool;
impl Tool for BinaryDisasmTool {
    fn read_only(&self) -> bool {
        true
    }
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "binary_disasm".into(),
            description: "Disassemble a binary or named symbol via installed llvm-objdump / objdump without executing the binary.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "symbol": { "type": "string", "description": "Optional symbol name to disassemble" },
                    "max_lines": { "type": "integer", "default": 250 }
                },
                "required": ["path"]
            }),
        }
    }
    fn execute<'a>(&'a self, args: Value, ctx: &'a ToolContext) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let rel = args["path"].as_str().unwrap_or("");
            let path = resolve_workspace_path(&ctx.workspace, rel)?;
            let symbol = args["symbol"].as_str().map(str::trim).filter(|s| !s.is_empty());
            let max_lines = args["max_lines"].as_u64().unwrap_or(250).min(1500) as usize;

            for bin in ["llvm-objdump", "objdump"] {
                let mut cmd = Command::new(bin);
                cmd.arg("-d");
                if let Some(sym) = symbol {
                    cmd.arg(format!("--disassemble={sym}"));
                }
                cmd.arg(&path);
                if let Ok(out) = cmd.output()
                    && out.status.success()
                {
                    let text = String::from_utf8_lossy(&out.stdout);
                    let clipped: Vec<&str> = text.lines().take(max_lines).collect();
                    return Ok(clipped.join("\n"));
                }
            }
            Err(SynCodeError::Tool {
                tool: "binary_disasm".into(),
                message: "neither llvm-objdump nor objdump was found on PATH; use binary_inspect for pure-Rust analysis".into(),
            })
        })
    }
}
