//! # `tensrun devices`
//!
//! Lists the devices tensmem can use, with their memory, and in a build for Apple GPUs the Mac's own, so a user can
//! see what `--device` accepts and how much room a model has.

use std::fmt::Write as _;

/// The Mac's GPU as `tensrun devices` lists it, and the closing line: how to choose it, or why it is not listed.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn apple_gpu() -> (String, String) {
    use tenslib::kernels::metal;
    match metal::Gpu::open() {
        Ok(gpu) => {
            let id = metal::device_id(0).to_string();
            let gib = gpu.working_set() as f64 / (1024.0 * 1024.0 * 1024.0);
            (
                format!("{id:<8} {}  (memory: shared with the CPU, up to {gib:.1} GiB for the GPU)\n", gpu.name()),
                format!("`tensrun chat` uses {id} unless told otherwise; --device cpu or --device metal chooses."),
            )
        }
        Err(error) => (String::new(), format!("The Mac's GPU cannot be used: {error}.")),
    }
}

/// A closing line about NVIDIA GPUs: how to choose one, or why none is listed.
#[cfg(any(feature = "cuda", not(feature = "metal")))]
fn gpu_note() -> String {
    #[cfg(not(feature = "cuda"))]
    return "This tensrun was built without NVIDIA GPU support, so only the CPU is listed.".to_string();
    #[cfg(feature = "cuda")]
    match tensmem::backend::cuda::unavailable_reason() {
        // A reason may end in its own question mark or full stop.
        Some(reason) if reason.ends_with(['?', '.', '!']) => format!("No NVIDIA GPU can be used: {reason}"),
        Some(reason) => format!("No NVIDIA GPU can be used: {reason}."),
        None if tensmem::device::list_devices().len() > 1 => {
            "`tensrun chat` uses cuda:0 unless told otherwise; --device cpu or --device cuda:N chooses.".to_string()
        }
        None => "The NVIDIA driver is running and reports no GPU.".to_string(),
    }
}

/// Windows' built-in "Power saver" plan, by the identity Windows gives it in every language.
#[cfg(any(windows, test))]
const POWER_SAVER: &str = "a1841308-3541-4fab-bc81-f71556f20b4a";

/// Whether `powercfg /getactivescheme`'s answer names the Power saver plan.
#[cfg(any(windows, test))]
fn names_power_saver(answer: &str) -> bool {
    answer.to_ascii_lowercase().contains(POWER_SAVER)
}

/// A note when the computer's power setting slows the work: on Windows, the Power saver plan, which holds the CPU
/// at low speeds (seen 2026-12-14: Qwen3-30B-A3B with part of its experts on the CPU, about 50 tokens a second where
/// Linux on the same machine gave 73). `None` where the setting is another, cannot be read, or on other systems.
/// Windows 11's "power mode" slider is a separate setting, which `powercfg` does not report, and is not read here.
/// DECISION (the owner, 2026-12-14): the note says what the setting is and what it does, not how to change it: a
/// how-to may lead people to change a setting without thinking, and goes out of date when Windows moves it.
pub fn power_note() -> Option<String> {
    #[cfg(windows)]
    {
        let answer = std::process::Command::new("powercfg").arg("/getactivescheme").output().ok()?;
        if names_power_saver(&String::from_utf8_lossy(&answer.stdout)) {
            return Some(
                "Windows' power plan is Power saver: the CPU runs slower, which matters most when part of a model \
                 runs on the CPU"
                    .to_string(),
            );
        }
        None
    }
    #[cfg(not(windows))]
    None
}

/// Runs `tensrun devices`, returning the report to print.
pub fn run() -> String {
    let mut out = String::new();
    for device in tensmem::device::list_devices() {
        let gib = |bytes: Option<u64>| match bytes {
            Some(b) => format!("{:.1} GiB", b as f64 / (1024.0 * 1024.0 * 1024.0)),
            None => "unknown".to_string(),
        };
        // A GPU's multiprocessors, their clock and its memory's theoretical bandwidth, where the driver says.
        let mut gpu = String::new();
        if let Some(sms) = device.multiprocessors {
            let _ = write!(gpu, ", {sms} multiprocessors");
            if let Some(khz) = device.clock_khz {
                let _ = write!(gpu, " at {:.2} GHz", f64::from(khz) / 1e6);
            }
        }
        if let Some(bandwidth) = device.memory_bandwidth {
            let _ = write!(gpu, ", memory bandwidth {:.0} GB/s", bandwidth as f64 / 1e9);
        }
        // A container's memory limit, below the machine's memory: what is available is within it.
        let within = match &device.limit {
            Some(limit) => format!(" within {} of {}", limit.what, gib(Some(limit.bytes))),
            None => String::new(),
        };
        let _ = writeln!(
            out,
            "{:<8} {}  (memory: {} total, {} available{within}{gpu})",
            device.id.to_string(),
            device.name,
            gib(device.total_bytes),
            gib(device.free_bytes)
        );
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        let (gpu, note) = apple_gpu();
        let _ = write!(out, "{gpu}\n{note}\n");
    }
    #[cfg(any(feature = "cuda", not(feature = "metal")))]
    let _ = writeln!(out, "\n{}", gpu_note());
    if let Some(note) = power_note() {
        let _ = writeln!(out, "{note}.");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// powercfg's answer, in English and in another language: the plan is known by its identity, not its name.
    #[test]
    fn the_power_saver_plan_is_known_by_its_identity() {
        let english = "Power Scheme GUID: a1841308-3541-4fab-bc81-f71556f20b4a  (Power saver)";
        let german = "GUID des Energieschemas: A1841308-3541-4FAB-BC81-F71556F20B4A  (Energiesparmodus)";
        let balanced = "Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)";
        assert!(names_power_saver(english) && names_power_saver(german));
        assert!(!names_power_saver(balanced) && !names_power_saver(""));
    }
}
