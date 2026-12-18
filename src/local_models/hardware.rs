use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::Value;

// Windows GUI processes should not flash a console for background hardware probes.
fn quiet_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut command = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    #[cfg(not(windows))]
    { let _ = &mut command; }
    command
}

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: String,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_name: String,
    pub cpu_threads: usize,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub gpus: Vec<GpuInfo>,
    pub disk_free_bytes: u64,
    pub recommended_backend: String,
    pub recommended_max_gguf_bytes: u64,
    pub detected_runtimes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompatibilityAssessment {
    /// `"gpu_optimal"` | `"hybrid_gpu_ram"` | `"cpu_ram_only"` | `"too_large"`
    pub tier: String,
    pub label: String,
    pub estimated_memory_bytes: u64,
    pub recommended_gpu_layers: i32,
    pub summary: String,
}

/// Scans the host machine's CPU, RAM, GPUs/VRAM, free disk, and local inference runtimes.
pub fn scan_system_hardware(bin_dir: Option<&Path>, models_dir: Option<&Path>) -> HardwareProfile {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let mut cpu_name = format!("{arch} CPU ({cpu_threads} threads)");
    let mut ram_total_bytes: u64 = 8 * GIB;
    let mut ram_available_bytes: u64 = 4 * GIB;
    let mut gpus: Vec<GpuInfo> = detect_nvidia_gpus();
    let mut disk_free_bytes: u64 = 0;

    #[cfg(target_os = "windows")]
    {
        if let Some(win) = probe_windows_cim(models_dir) {
            if !win.cpu_name.is_empty() {
                cpu_name = win.cpu_name;
            }
            if win.ram_total_bytes > 0 {
                ram_total_bytes = win.ram_total_bytes;
            }
            if win.ram_available_bytes > 0 {
                ram_available_bytes = win.ram_available_bytes;
            }
            if win.disk_free_bytes > 0 {
                disk_free_bytes = win.disk_free_bytes;
            }
            if gpus.is_empty() {
                gpus = win.gpus;
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let _ = models_dir;
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        ram_total_bytes = kb * 1024;
                    }
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        ram_available_bytes = kb * 1024;
                    }
                }
            }
        }
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in cpuinfo.lines() {
                if let Some((_, val)) = line.split_once(':')
                    && line.trim_start().starts_with("model name")
                {
                    cpu_name = val.trim().to_string();
                    break;
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let _ = models_dir;
        if let Ok(out) = quiet_command("sysctl").args(["-n", "hw.memsize"]).output()
            && let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>()
        {
            ram_total_bytes = bytes;
            ram_available_bytes = (bytes * 70) / 100;
        }
        if let Ok(out) = quiet_command("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
        {
            let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !name.is_empty() {
                cpu_name = name;
            }
        }
        if arch == "aarch64" && gpus.is_empty() {
            let unified = (ram_total_bytes * 75) / 100;
            gpus.push(GpuInfo {
                name: format!("Apple Silicon Unified GPU ({cpu_name})"),
                vendor: "apple".into(),
                vram_total_bytes: unified,
                vram_free_bytes: unified,
                backend: "metal".into(),
            });
        }
    }

    let recommended_backend = if gpus.iter().any(|g| g.backend == "cuda") {
        "cuda".to_string()
    } else if gpus.iter().any(|g| g.backend == "metal") {
        "metal".to_string()
    } else if gpus
        .iter()
        .any(|g| g.backend == "vulkan" && g.vram_total_bytes >= 3 * GIB)
    {
        "vulkan".to_string()
    } else {
        "cpu".to_string()
    };

    let best_vram = gpus
        .iter()
        .map(|g| g.vram_total_bytes)
        .max()
        .unwrap_or(0);
    let recommended_max_gguf_bytes = if best_vram >= 4 * GIB {
        // Prefer models that fit cleanly in VRAM or fast hybrid offload
        ((best_vram * 80) / 100).max((ram_total_bytes * 50) / 100)
    } else {
        (ram_total_bytes * 55) / 100
    };

    let detected_runtimes = detect_local_runtimes(bin_dir);

    HardwareProfile {
        os,
        arch,
        cpu_name,
        cpu_threads,
        ram_total_bytes,
        ram_available_bytes,
        gpus,
        disk_free_bytes,
        recommended_backend,
        recommended_max_gguf_bytes,
        detected_runtimes,
    }
}

fn detect_nvidia_gpus() -> Vec<GpuInfo> {
    let Ok(out) = quiet_command("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() >= 3 {
            let total_mib = parts[1].parse::<u64>().unwrap_or(0);
            let free_mib = parts[2].parse::<u64>().unwrap_or(total_mib);
            if total_mib > 0 {
                gpus.push(GpuInfo {
                    name: parts[0].to_string(),
                    vendor: "nvidia".into(),
                    vram_total_bytes: total_mib * MIB,
                    vram_free_bytes: free_mib * MIB,
                    backend: "cuda".into(),
                });
            }
        }
    }
    gpus
}

#[cfg(target_os = "windows")]
struct WinProbe {
    cpu_name: String,
    ram_total_bytes: u64,
    ram_available_bytes: u64,
    disk_free_bytes: u64,
    gpus: Vec<GpuInfo>,
}

#[cfg(target_os = "windows")]
fn probe_windows_cim(models_dir: Option<&Path>) -> Option<WinProbe> {
    let drive_letter = models_dir
        .and_then(|p| p.to_str())
        .and_then(|s| s.chars().next())
        .filter(|c| c.is_ascii_alphabetic())
        .unwrap_or('C');

    let ps = format!(
        "$cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name); \
         $os=Get-CimInstance Win32_OperatingSystem; \
         $disk=(Get-CimInstance Win32_LogicalDisk -Filter \"DeviceID='{drive_letter}:'\" | Select-Object -First 1 -ExpandProperty FreeSpace); \
         $gpus=@(Get-CimInstance Win32_VideoController | ForEach-Object {{ @{{ name=$_.Name; vram=[int64]$_.AdapterRAM }} }}); \
         @{{ cpu=$cpu; ram_total_kb=[int64]$os.TotalVisibleMemorySize; ram_free_kb=[int64]$os.FreePhysicalMemory; disk_free=[int64]$disk; gpus=$gpus }} | ConvertTo-Json -Compress"
    );

    let out = quiet_command("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &ps])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let val: Value = serde_json::from_slice(&out.stdout).ok()?;
    let cpu_name = val["cpu"].as_str().unwrap_or("").trim().to_string();
    let ram_total_bytes = val["ram_total_kb"].as_u64().unwrap_or(0) * 1024;
    let ram_available_bytes = val["ram_free_kb"].as_u64().unwrap_or(0) * 1024;
    let disk_free_bytes = val["disk_free"].as_u64().unwrap_or(0);

    let mut gpus = Vec::new();
    let gpu_arr: Vec<&Value> = match &val["gpus"] {
        Value::Array(a) => a.iter().collect(),
        obj @ Value::Object(_) => vec![obj],
        _ => Vec::new(),
    };
    for g in gpu_arr {
        let name = g["name"].as_str().unwrap_or("").trim().to_string();
        if name.is_empty() {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        let (vendor, backend) = if lower.contains("nvidia") || lower.contains("geforce") || lower.contains("rtx") {
            ("nvidia", "cuda")
        } else if lower.contains("amd") || lower.contains("radeon") {
            ("amd", "vulkan")
        } else if lower.contains("intel") {
            ("intel", "vulkan")
        } else {
            ("unknown", "cpu")
        };
        let vram = g["vram"].as_u64().unwrap_or(0);
        gpus.push(GpuInfo {
            name,
            vendor: vendor.into(),
            vram_total_bytes: vram,
            vram_free_bytes: vram,
            backend: backend.into(),
        });
    }

    Some(WinProbe {
        cpu_name,
        ram_total_bytes,
        ram_available_bytes,
        disk_free_bytes,
        gpus,
    })
}

pub fn detect_local_runtimes(bin_dir: Option<&Path>) -> Vec<String> {
    let mut found = Vec::new();
    let llama_bin = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    let has_local_llama = bin_dir
        .map(|d| d.join(llama_bin).is_file())
        .unwrap_or(false);
    if has_local_llama || quiet_command(llama_bin).arg("--version").output().is_ok() {
        found.push("llama-server".into());
    }
    if quiet_command("ollama").arg("--version").output().is_ok() {
        found.push("ollama".into());
    }
    found
}

/// Evaluates whether a GGUF model file fits the user's GPU VRAM, Hybrid GPU+RAM,
/// or CPU/RAM, and recommends optimal `llama-server -ngl` offload layers.
pub fn assess_gguf_compatibility(
    hw: &HardwareProfile,
    file_bytes: u64,
    context_tokens: usize,
) -> CompatibilityAssessment {
    // KV cache + llama.cpp runtime buffer estimate
    let kv_bytes = ((context_tokens as u64).max(4096) * 24_576).max(512 * MIB);
    let overhead = (file_bytes / 7).max(512 * MIB);
    let estimated_memory_bytes = file_bytes.saturating_add(overhead.max(kv_bytes));

    let best_gpu = hw.gpus.iter().max_by_key(|g| g.vram_total_bytes);
    let best_vram = best_gpu.map(|g| g.vram_total_bytes).unwrap_or(0);
    let usable_ram = hw.ram_total_bytes.saturating_mul(82) / 100;
    let combined_pool = best_vram.saturating_add(usable_ram);

    let file_gb = (file_bytes as f64) / (GIB as f64);
    let need_gb = (estimated_memory_bytes as f64) / (GIB as f64);

    if let Some(gpu) = best_gpu
        && best_vram > 0
        && estimated_memory_bytes <= (best_vram.saturating_mul(92) / 100)
    {
        let vram_gb = (best_vram as f64) / (GIB as f64);
        return CompatibilityAssessment {
            tier: "gpu_optimal".into(),
            label: "Fits GPU (Fast)".into(),
            estimated_memory_bytes,
            recommended_gpu_layers: 99,
            summary: format!(
                "{file_gb:.2} GiB weights (~{need_gb:.2} GiB w/ KV) fit fully inside {} ({vram_gb:.1} GiB VRAM).",
                gpu.name
            ),
        };
    }

    if let Some(gpu) = best_gpu
        && best_vram >= 2 * GIB
        && estimated_memory_bytes <= (combined_pool.saturating_mul(88) / 100)
    {
        let ratio = ((best_vram as f64) * 0.78) / (estimated_memory_bytes.max(1) as f64);
        let layers = ((ratio * 40.0).round() as i32).clamp(4, 60);
        let vram_gb = (best_vram as f64) / (GIB as f64);
        let ram_gb = (hw.ram_total_bytes as f64) / (GIB as f64);
        return CompatibilityAssessment {
            tier: "hybrid_gpu_ram".into(),
            label: "Hybrid GPU + RAM".into(),
            estimated_memory_bytes,
            recommended_gpu_layers: layers,
            summary: format!(
                "~{need_gb:.2} GiB needed: offloads ~{layers} layers to {} ({vram_gb:.1} GiB) + spill to {ram_gb:.0} GiB RAM.",
                gpu.name
            ),
        };
    }

    if estimated_memory_bytes <= usable_ram {
        let ram_gb = (hw.ram_total_bytes as f64) / (GIB as f64);
        return CompatibilityAssessment {
            tier: "cpu_ram_only".into(),
            label: "CPU / RAM Only".into(),
            estimated_memory_bytes,
            recommended_gpu_layers: 0,
            summary: format!(
                "~{need_gb:.2} GiB fits in {ram_gb:.0} GiB system RAM ({} CPU threads; slower than GPU).",
                hw.cpu_threads
            ),
        };
    }

    let ram_gb = (hw.ram_total_bytes as f64) / (GIB as f64);
    CompatibilityAssessment {
        tier: "too_large".into(),
        label: "Too Large".into(),
        estimated_memory_bytes,
        recommended_gpu_layers: 0,
        summary: format!(
            "Needs ~{need_gb:.2} GiB, exceeding available VRAM + {ram_gb:.0} GiB RAM. Pick a smaller quantization (e.g. Q4_K_M / IQ4_XS)."
        ),
    }
}
