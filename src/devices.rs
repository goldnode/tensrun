//! # `tensrun devices`
//!
//! Lists the devices tensmem can use, with their memory, so a user can see what `--device` accepts
//! and how much room a model has.

use std::fmt::Write as _;

/// A closing line about NVIDIA GPUs: how to choose one, or why none is listed.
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
    let _ = writeln!(out, "\n{}", gpu_note());
    out
}
