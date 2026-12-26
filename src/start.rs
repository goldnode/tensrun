//! # `tensrun start`
//!
//! For someone new to all this: looks at the computer, says in plain words what it found and what is in the way, if
//! anything is, suggests one model that suits it, and with an Enter downloads that and starts the chat. `tensrun chat`
//! does the same where it finds no model at all.
//!
//! ```text
//!   look()  -> Machine     the GPU and its free memory, the system's memory, the disk, the driver
//!   suggest(&Machine)      -> which of FILES
//!   notes(&Machine)        -> what may make it slow, or stop it
//!   choose()               asks, downloads, and gives the model's name to the chat
//! ```
//!
//! Only `look` asks the system anything; the rest are sums over what it found, so the tests try computers we do not
//! have.
//!
//! DECISION (the owner, 2026-12-26): the models suggested are goldnode's own Gemma 4 files, made for graphics cards of
//! this size. The list is in the program: nothing is asked of any server until the person agrees to a download.

use std::fmt::Write as _;
use std::path::Path;

use crate::style::dim;

const GIB: f64 = (1u64 << 30) as f64;

/// One model file `start` may suggest.
#[derive(Debug, PartialEq)]
struct File {
    /// The name `-m` takes.
    name: &'static str,
    /// Who it is, for a person.
    title: &'static str,
    /// What to expect of it beside the others.
    is: &'static str,
    /// The download, in bytes.
    bytes: u64,
    /// The GPU memory it takes whole, with a chat of 8,192 tokens, in GiB: measured with tensrun on an RTX 5060 Ti
    /// (the model pages' tables, 2026-12-22; the largest reckoned from its size).
    whole: f64,
}

/// The files, the smallest first; each answers better than the one before it.
const FILES: [File; 6] = [
    File {
        name: "goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S",
        title: "Gemma 4 E2B (small)",
        is: "the fastest, and light enough for a computer without a GPU",
        bytes: 2_450_000_000,
        whole: 1.9,
    },
    File {
        name: "goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_M",
        title: "Gemma 4 E2B",
        is: "fast, and good for everyday questions",
        bytes: 3_350_000_000,
        whole: 2.5,
    },
    File {
        name: "goldnode/gemma-4-E4B-it-gnde-GGUF:Q4_K_M",
        title: "Gemma 4 E4B",
        is: "a good all-rounder",
        bytes: 5_310_000_000,
        whole: 4.2,
    },
    File {
        name: "goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ3_XXS",
        title: "Gemma 4 26B (compact)",
        is: "much more capable, and still fast",
        bytes: 10_700_000_000,
        whole: 10.9,
    },
    File {
        name: "goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ4_XS",
        title: "Gemma 4 26B",
        is: "the best balance for a large GPU",
        bytes: 13_370_000_000,
        whole: 13.4,
    },
    File {
        name: "goldnode/gemma-4-26B-A4B-it-gnde-GGUF:Q4_K_M",
        title: "Gemma 4 26B (more accurate)",
        is: "the most accurate of these",
        bytes: 16_610_000_000,
        whole: 16.4,
    },
];

/// The compact 26B's place in [`FILES`]: a mixture of experts, which stays fast with part of it in system memory.
const COMPACT_26B: usize = 3;

/// The GPU memory and the system memory, in GiB, that the compact 26B needs with part of it in system memory: measured
/// with 7 GiB free on the GPU, 104 to 113 tokens a second and about 8.6 GiB of system memory (2026-12-22).
const COMPACT_26B_SPLIT: (f64, f64) = (6.5, 10.0);

/// The oldest NVIDIA driver tensrun's GPU code runs with.
const DRIVER: (u32, u32) = (525, 60);

/// The GPU this program runs models on. (A build is for NVIDIA's or for a Mac's, and makes only its own.)
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
enum Gpu {
    /// An NVIDIA GPU: its name, and its memory and what of it is free, in GiB.
    Nvidia { name: String, total: f64, free: f64 },
    /// A Mac's: its name, and the most memory the system lets it use, in GiB, which it shares with everything else.
    Apple { name: String, most: f64 },
}

/// Why there is no GPU to run on, where the computer has one. (Each build makes some of these.)
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
enum Unused {
    /// An NVIDIA card whose driver is not there or did not start.
    NoDriver,
    /// An NVIDIA driver older than [`DRIVER`]: its version.
    OldDriver(String),
    /// An NVIDIA card from before the RTX 20 series: its name.
    OldCard(String),
    /// Another maker's: AMD or Intel.
    OtherMaker(&'static str),
    /// A Mac's own, which did not open.
    Mac,
    /// This tensrun was built without GPU support.
    Build,
}

/// What [`look`] found.
#[derive(Debug, Clone, PartialEq)]
struct Machine {
    gpu: Option<Gpu>,
    unused: Option<Unused>,
    cpu: String,
    /// The system's memory, and what of it is available, in GiB, where the system says.
    memory: Option<f64>,
    available: Option<f64>,
    /// Free where models are downloaded to, in bytes.
    disk: Option<u64>,
    /// [`crate::devices::power_note`].
    power: Option<String>,
}

/// The place in [`FILES`] of the best one that `free` GiB of an NVIDIA GPU and `available` GiB of system memory run well.
fn for_nvidia(free: f64, available: Option<f64>) -> usize {
    // A few hundred MiB over the measured need: other programs' use of the GPU moves.
    let whole = FILES.iter().rposition(|f| f.whole + 0.3 <= free).unwrap_or(0);
    let (gpu, system) = COMPACT_26B_SPLIT;
    if whole < COMPACT_26B && free >= gpu && available.is_some_and(|a| a >= system) { COMPACT_26B } else { whole }
}

/// The place in [`FILES`] of the one to suggest for `machine`.
fn suggest(machine: &Machine) -> usize {
    match &machine.gpu {
        Some(Gpu::Nvidia { free, .. }) => for_nvidia(*free, machine.available),
        // DECISION: three quarters of what macOS allows the GPU: the memory is everyone's, and a model that takes all it may
        // makes the whole Mac slow.
        Some(Gpu::Apple { most, .. }) => FILES.iter().rposition(|f| f.whole + 0.3 <= most * 0.75).unwrap_or(0),
        None => 0,
    }
}

/// The files to offer beside the one suggested: the next smaller, and the next larger where the computer could still run
/// it (its memory together holds the file, and the graphics card alone nearly does).
fn others(machine: &Machine, suggested: usize) -> Vec<usize> {
    let larger = suggested + 1;
    let room = match &machine.gpu {
        Some(Gpu::Nvidia { free, .. }) => (*free * 1.35, free + machine.available.unwrap_or(0.0) * 0.7),
        // A Mac's memory is everyone's: not a model that takes nearly all the GPU may have.
        Some(Gpu::Apple { most, .. }) => (*most * 0.9, *most),
        // On the processor: a larger one answers more slowly, and needs its size in memory.
        None => (machine.available.unwrap_or(0.0) * 0.5, machine.available.unwrap_or(0.0) * 0.7),
    };
    let runs = |f: &File| f.whole <= room.0 && f.whole <= room.1;
    let mut out: Vec<usize> = suggested.checked_sub(1).into_iter().collect();
    if FILES.get(larger).is_some_and(runs) {
        out.push(larger);
    }
    out
}

/// What the person should know before starting, most important first: each says what it is and what it does.
/// DECISION (the owner, 2026-12-14, for every message about a system setting): not how to change it.
fn notes(machine: &Machine, suggested: usize) -> Vec<String> {
    let mut out = Vec::new();
    let slower = "models run on the processor, which is much slower";
    match &machine.unused {
        Some(Unused::NoDriver) => out.push(format!(
            "There is an NVIDIA graphics card here, but its driver is not installed or did not start, so {slower}. \
             tensrun needs NVIDIA's driver, version {}.{} or later. CUDA itself is not needed.",
            DRIVER.0, DRIVER.1
        )),
        Some(Unused::OldDriver(version)) => out.push(format!(
            "The NVIDIA driver is version {version}, and tensrun needs {}.{} or later to use the graphics card. Until \
             it is updated, {slower}.",
            DRIVER.0, DRIVER.1
        )),
        Some(Unused::OldCard(name)) => out.push(format!(
            "The {name} is older than the NVIDIA cards tensrun can use (RTX 20 series and later), so {slower}."
        )),
        Some(Unused::OtherMaker(maker)) => {
            out.push(format!("tensrun cannot use {maker} graphics yet, only NVIDIA's and a Mac's, so {slower}."));
        }
        Some(Unused::Mac) => out.push(format!("This Mac's GPU could not be used, so {slower}.")),
        Some(Unused::Build) => {
            out.push(format!("This tensrun was built without support for graphics cards, so {slower}."));
        }
        None => {}
    }
    if let Some(Gpu::Nvidia { total, free, .. }) = &machine.gpu {
        let empty = for_nvidia(total * 0.94, machine.available);
        if empty > suggested {
            out.push(format!(
                "Other programs are using {:.1} of the graphics card's {:.0} GB. With them closed it has room for {}.",
                total - free,
                total,
                FILES[empty].title
            ));
        }
        let split = suggested == COMPACT_26B && FILES[suggested].whole > *free;
        if split {
            out.push(
                "This model is larger than the graphics card's free memory, so part of it goes in system memory. It is \
                 made for that, and stays fast."
                    .to_string(),
            );
        } else if (6.5..11.2).contains(free) && suggested < COMPACT_26B {
            out.push(format!(
                "With {:.0} GB of system memory free, this graphics card could run the more capable {}.",
                COMPACT_26B_SPLIT.1, FILES[COMPACT_26B].title
            ));
        }
    }
    if machine.gpu.is_none() && machine.available.is_some_and(|a| a < FILES[suggested].bytes as f64 / GIB + 1.0) {
        out.push(format!(
            "Only {:.1} GB of memory is free, and this model needs about {:.0}. Closing other programs first would help.",
            machine.available.unwrap_or(0.0),
            FILES[suggested].bytes as f64 / GIB + 1.0
        ));
    }
    if let Some(power) = &machine.power {
        out.push(format!("{power}."));
    }
    out
}

/// Whether `disk` bytes free hold the download of `file`, with a gigabyte to spare; unknown counts as yes.
fn has_room(disk: Option<u64>, file: &File) -> bool {
    disk.is_none_or(|free| free >= file.bytes + 1_000_000_000)
}

/// The computer in a few lines.
fn describe(machine: &Machine) -> String {
    let mut out = String::new();
    match &machine.gpu {
        Some(Gpu::Nvidia { name, total, free }) => {
            let _ = writeln!(out, "  Graphics card   {name}, {total:.0} GB ({free:.1} GB free)");
        }
        Some(Gpu::Apple { name, most }) => {
            let _ = writeln!(out, "  GPU             {name}, up to {most:.0} GB of the Mac's memory");
        }
        None => out.push_str("  Graphics card   none that tensrun can use\n"),
    }
    let _ = writeln!(out, "  Processor       {}", machine.cpu);
    if let Some(memory) = machine.memory {
        let free = machine.available.map_or(String::new(), |a| format!(" ({a:.1} GB free)"));
        let _ = writeln!(out, "  Memory          {memory:.0} GB{free}");
    }
    if let Some(disk) = machine.disk {
        let _ = writeln!(out, "  Free disk space {:.0} GB", disk as f64 / 1e9);
    }
    out
}

/// A graphics adapter's maker, by the number PCI gives it.
#[cfg(any(all(feature = "cuda", any(windows, target_os = "linux")), test))]
fn maker(vendor: &str) -> Option<&'static str> {
    match vendor.trim().trim_start_matches("0x").to_ascii_lowercase().as_str() {
        "10de" => Some("NVIDIA"),
        "1002" => Some("AMD"),
        "8086" => Some("Intel"),
        _ => None,
    }
}

/// The makers of the computer's graphics adapters, those that can be told.
#[cfg(feature = "cuda")]
fn adapters() -> Vec<&'static str> {
    #[cfg(target_os = "linux")]
    {
        // Each PCI device's class and vendor; class 0x03.... is a display controller.
        let read = |path: std::path::PathBuf| std::fs::read_to_string(path).unwrap_or_default();
        let devices = std::fs::read_dir("/sys/bus/pci/devices").into_iter().flatten().flatten();
        let display = devices.filter(|d| read(d.path().join("class")).starts_with("0x03"));
        display.filter_map(|d| maker(&read(d.path().join("vendor")))).collect()
    }
    #[cfg(windows)]
    {
        // The adapters plugged in now, each with its number: the registry also remembers those taken out.
        makers_in(&answer("pnputil", &["/enum-devices", "/connected", "/class", "Display"]))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    Vec::new()
}

/// What a Windows program prints, or nothing where it cannot be run.
#[cfg(all(windows, feature = "cuda"))]
fn answer(program: &str, arguments: &[&str]) -> String {
    let output = std::process::Command::new(program).args(arguments).stdin(std::process::Stdio::null()).output();
    output.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default()
}

/// The makers of the PCI devices named in `text` ("PCI\VEN_10DE&DEV_2D04&..."), a line each.
#[cfg(any(all(windows, feature = "cuda"), test))]
fn makers_in(text: &str) -> Vec<&'static str> {
    let ids =
        text.lines().filter_map(|line| line.to_ascii_lowercase().split_once("pci\\ven_").map(|(_, id)| id.to_string()));
    ids.filter_map(|id| maker(id.get(..4)?)).collect()
}

/// NVIDIA's version of a driver from Windows' own (31.0.15.2560 is 525.60): the last five digits.
#[cfg(any(all(windows, feature = "cuda"), test))]
fn nvidia_version(windows: &str) -> Option<String> {
    let digits: String = windows.chars().filter(char::is_ascii_digit).collect();
    let last = digits.get(digits.len().checked_sub(5)?..)?;
    Some(format!("{}.{}", &last[..3], &last[3..]))
}

/// The installed NVIDIA driver's version, where the system says.
#[cfg(feature = "cuda")]
fn driver_version() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/sys/module/nvidia/version").ok().map(|v| v.trim().to_string())
    }
    #[cfg(windows)]
    {
        // Each display adapter has a key, with the number of its hardware and the version of its driver. Asked for value by
        // value: NVIDIA's key holds so much more that reading the class whole took 21 s (2026-12-26).
        const CLASS: &str = r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
        let keys = answer("reg", &["query", CLASS]);
        let of_nvidia = keys.lines().map(str::trim).filter(|key| {
            let numbered =
                key.rsplit('\\').next().is_some_and(|k| k.len() == 4 && k.bytes().all(|b| b.is_ascii_digit()));
            numbered && makers_in(&answer("reg", &["query", key, "/v", "MatchingDeviceId"])) == ["NVIDIA"]
        });
        let versions = of_nvidia.filter_map(|key| {
            let version = crate::devices::registry_value(&answer("reg", &["query", key, "/v", "DriverVersion"]))?;
            nvidia_version(&version)
        });
        // A card taken out leaves its key and its old driver's version behind.
        versions.max_by_key(|v| number(v))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    None
}

/// A driver's version ("525.60.13") by its first two numbers.
#[cfg(any(feature = "cuda", test))]
fn number(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.split('.').map(|p| p.parse::<u32>().ok());
    Some((parts.next().flatten()?, parts.next().flatten().unwrap_or(0)))
}

/// Whether the driver version `version` is older than [`DRIVER`]; one that cannot be read is not.
#[cfg(any(feature = "cuda", test))]
fn too_old(version: &str) -> bool {
    number(version).is_some_and(|v| v < DRIVER)
}

/// The bytes free on the disk that holds `path`, or the nearest folder above it that exists.
fn disk_free(path: &Path) -> Option<u64> {
    path.ancestors().find(|p| p.exists()).and_then(|p| fs4::available_space(p).ok())
}

/// The GPU this build can run on, or why it cannot use the one there is.
fn gpu() -> (Option<Gpu>, Option<Unused>) {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        match tenslib::kernels::metal::Gpu::open() {
            Ok(gpu) => (Some(Gpu::Apple { name: gpu.name().to_string(), most: gpu.working_set() as f64 / GIB }), None),
            Err(_) => (None, Some(Unused::Mac)),
        }
    }
    #[cfg(feature = "cuda")]
    {
        // cuda:0, the GPU a chat uses unless told otherwise.
        let first = tensmem::device::list_devices().into_iter().find(|d| !d.id.is_host());
        let version = driver_version();
        let old_driver = version.filter(|v| too_old(v)).map(Unused::OldDriver);
        match first {
            Some(d) if d.compute_capability.is_some_and(|c| c < (7, 5)) => (None, Some(Unused::OldCard(d.name))),
            Some(_) if old_driver.is_some() => (None, old_driver),
            Some(d) => {
                let total = d.total_bytes.unwrap_or(0) as f64 / GIB;
                let free = d.free_bytes.map_or(total, |b| b as f64 / GIB);
                (Some(Gpu::Nvidia { name: d.name, total, free }), None)
            }
            None => {
                let makers = adapters();
                let other = makers.iter().find(|&&m| m == "AMD").or_else(|| makers.first()).copied();
                let why = match other {
                    _ if makers.contains(&"NVIDIA") => Some(old_driver.unwrap_or(Unused::NoDriver)),
                    Some(maker) => Some(Unused::OtherMaker(maker)),
                    None => None,
                };
                (None, why)
            }
        }
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    (None, Some(Unused::Build))
}

/// Looks at this computer.
fn look() -> Machine {
    let (gpu, unused) = gpu();
    let computer = crate::devices::computer();
    let gib = |bytes: Option<u64>| bytes.map(|b| b as f64 / GIB);
    Machine {
        gpu,
        unused,
        cpu: computer.cpu.replace("(R)", "").replace("(TM)", ""),
        memory: gib(computer.total),
        available: gib(computer.available),
        disk: disk_free(&crate::models::download_folder()),
        power: crate::devices::power_note(),
    }
}

/// The computer, what may be in the way, and the models to choose from.
fn report(machine: &Machine, suggested: usize, offered: &[usize], here: &dyn Fn(&File) -> bool) -> String {
    let mut out = format!("Your computer:\n{}", describe(machine));
    let notes = notes(machine, suggested);
    if !notes.is_empty() {
        out.push_str("\nWorth knowing:\n");
        for note in &notes {
            let _ = writeln!(out, "  - {note}");
        }
    }
    out.push_str("\nSuggested model:\n");
    for (n, &place) in std::iter::once(&suggested).chain(offered).enumerate() {
        if n == 1 {
            out.push_str("\nOr:\n");
        }
        let file = &FILES[place];
        let size = if here(file) { "already here".to_string() } else { format!("{:.1} GB", file.bytes as f64 / 1e9) };
        let _ = writeln!(out, "  {}  {}, {size}: {}", n + 1, file.title, file.is);
        let _ = writeln!(out, "     {}", file.name);
    }
    out
}

/// The answer typed at the question: the choice, counted from 0, or `None` to leave. `Err`: ask again.
fn answered(line: &str, choices: usize) -> Result<Option<usize>, ()> {
    match line.trim().to_ascii_lowercase().as_str() {
        "" | "y" | "yes" => Ok(Some(0)),
        "q" | "n" | "no" | "quit" | "exit" => Ok(None),
        other => match other.parse::<usize>() {
            Ok(n) if (1..=choices).contains(&n) => Ok(Some(n - 1)),
            _ => Err(()),
        },
    }
}

/// `tensrun start`: the report and, where there is a person to ask and not `check`, the question. Returns the name of the
/// model to chat with, downloaded, or `None` when nothing is to be started.
///
/// # Errors
///
/// A message for the user: the disk has no room, the download failed, or the terminal cannot be read.
pub fn choose(check: bool) -> Result<Option<String>, String> {
    let machine = look();
    let suggested = suggest(&machine);
    let offered = others(&machine, suggested);
    let here = |file: &File| crate::models::is_here(file.name);
    let width = crate::style::width(crate::style::Stream::Stdout);
    for line in report(&machine, suggested, &offered, &here).lines() {
        // Under the text of a note ("  - ") or of a model ("  1  ").
        let indent = if line.starts_with("  - ") { "    " } else { "     " };
        println!("{}", crate::style::wrap(line, indent, width));
    }
    let first = &FILES[suggested];
    if check || !crate::models::can_ask() {
        println!("\nTo chat with it:\n  tensrun chat -m {} --download", first.name);
        return Ok(None);
    }
    let choices: Vec<usize> = std::iter::once(suggested).chain(offered).collect();
    let mut editor = rustyline::DefaultEditor::new().map_err(|e| format!("cannot open the terminal: {e}"))?;
    let doing = if here(first) { "start chatting" } else { "download it and start chatting" };
    let numbers = if choices.len() > 1 { format!(", 2 to {} for another", choices.len()) } else { String::new() };
    let numbers = if choices.len() == 2 { ", 2 for the other".to_string() } else { numbers };
    let chosen = loop {
        let line = match editor.readline(&format!("\nPress Enter to {doing}{numbers}, or q to leave: ")) {
            Ok(line) => line,
            Err(rustyline::error::ReadlineError::Interrupted | rustyline::error::ReadlineError::Eof) => {
                return Ok(None);
            }
            Err(e) => return Err(format!("cannot read the terminal: {e}")),
        };
        match answered(&line, choices.len()) {
            Ok(Some(n)) => break &FILES[choices[n]],
            Ok(None) => return Ok(None),
            Err(()) => eprintln!("{}", dim("Enter, a number from the list, or q")),
        }
    };
    if !here(chosen) {
        if !has_room(machine.disk, chosen) {
            return Err(format!(
                "there is not enough disk space for this model: it needs {:.1} GB, and {:.1} GB is free in {}",
                chosen.bytes as f64 / 1e9 + 1.0,
                machine.disk.unwrap_or(0) as f64 / 1e9,
                crate::models::download_folder().display()
            ));
        }
        crate::models::pull(chosen.name)?;
    }
    println!("\nNext time, start this model with:\n  tensrun chat -m {}", chosen.name);
    Ok(Some(chosen.name.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nvidia(total: f64, free: f64, available: f64) -> Machine {
        let gpu = Some(Gpu::Nvidia { name: "a card".into(), total, free });
        Machine { gpu, ..plain(available) }
    }

    fn plain(available: f64) -> Machine {
        Machine {
            gpu: None,
            unused: None,
            cpu: "a processor".into(),
            memory: Some(available * 1.3),
            available: Some(available),
            disk: Some(200_000_000_000),
            power: None,
        }
    }

    fn name(machine: &Machine) -> &'static str {
        FILES[suggest(machine)].name.rsplit("gemma-4-").next().unwrap()
    }

    /// The sizes of card people have, with what a desktop leaves free on them, and the memory of the computers they are in.
    #[test]
    fn each_size_of_card_gets_its_model() {
        for (total, free, available, want) in [
            (3.0, 2.4, 12.0, "E2B-it-gnde-GGUF:Q4_K_S"),
            (4.0, 3.4, 12.0, "E2B-it-gnde-GGUF:Q4_K_M"),
            (6.0, 5.2, 12.0, "E4B-it-gnde-GGUF:Q4_K_M"),
            (8.0, 7.0, 12.0, "26B-A4B-it-gnde-GGUF:IQ3_XXS"),
            (8.0, 7.0, 5.0, "E4B-it-gnde-GGUF:Q4_K_M"),
            (10.0, 9.0, 24.0, "26B-A4B-it-gnde-GGUF:IQ3_XXS"),
            (12.0, 11.3, 5.0, "26B-A4B-it-gnde-GGUF:IQ3_XXS"),
            (16.0, 15.0, 24.0, "26B-A4B-it-gnde-GGUF:IQ4_XS"),
            (24.0, 22.5, 24.0, "26B-A4B-it-gnde-GGUF:Q4_K_M"),
            (1.0, 0.4, 4.0, "E2B-it-gnde-GGUF:Q4_K_S"),
        ] {
            assert_eq!(name(&nvidia(total, free, available)), want, "{total} GB, {free} free, {available} of memory");
        }
        assert_eq!(name(&plain(12.0)), "E2B-it-gnde-GGUF:Q4_K_S");
    }

    /// A Mac's GPU may use about two thirds to three quarters of its memory.
    #[test]
    fn a_mac_keeps_room_for_everything_else() {
        for (most, want) in [
            (5.3, "E2B-it-gnde-GGUF:Q4_K_M"),
            (11.8, "E4B-it-gnde-GGUF:Q4_K_M"),
            (17.8, "26B-A4B-it-gnde-GGUF:IQ3_XXS"),
        ] {
            let gpu = Some(Gpu::Apple { name: "Apple M6".into(), most });
            assert_eq!(name(&Machine { gpu, ..plain(8.0) }), want, "{most} GB");
        }
    }

    /// Every file is a repository's name with a tag, larger than the one before, and an answer to some computer.
    #[test]
    fn the_files_are_in_order_and_well_named() {
        for f in &FILES {
            let hub = tenslib::hub::HubRef::parse(f.name).expect(f.name);
            assert!(hub.repo.starts_with("goldnode/") && hub.tag.is_some());
        }
        assert!(FILES.windows(2).all(|w| w[0].bytes < w[1].bytes && w[0].whole < w[1].whole));
        assert!(FILES[COMPACT_26B].name.ends_with("26B-A4B-it-gnde-GGUF:IQ3_XXS"));
    }

    #[test]
    fn what_is_in_the_way_is_said() {
        let said = |m: &Machine| notes(m, suggest(m)).join("\n");
        assert_eq!(said(&nvidia(16.0, 15.0, 24.0)), "");
        assert_eq!(said(&plain(12.0)), "");
        let with = |unused| Machine { unused: Some(unused), ..plain(12.0) };
        assert!(said(&with(Unused::NoDriver)).contains("driver is not installed"));
        assert!(said(&with(Unused::OldDriver("470.10".into()))).contains("version 470.10"));
        assert!(said(&with(Unused::OldCard("GTX 1080".into()))).contains("GTX 1080 is older"));
        assert!(said(&with(Unused::OtherMaker("AMD"))).contains("cannot use AMD"));
        // A 12 GB card holds the compact 26B whole.
        assert_eq!(said(&nvidia(12.0, 11.2, 24.0)), "");
        // A game open on a 16 GB card, and one it was suggested with part in system memory.
        assert!(said(&nvidia(16.0, 5.0, 24.0)).contains("Other programs are using 11.0 of the graphics card's 16 GB"));
        assert!(said(&nvidia(8.0, 7.0, 12.0)).contains("part of it goes in system memory"));
        assert!(said(&nvidia(8.0, 7.0, 5.0)).contains("could run the more capable"));
        assert!(said(&plain(2.0)).contains("Only 2.0 GB of memory is free"));
    }

    /// Beside the suggestion: a smaller one always where there is one, a larger one only where it would still run.
    #[test]
    fn the_others_offered_can_run() {
        let offered = |m: &Machine| others(m, suggest(m));
        assert_eq!(offered(&nvidia(16.0, 15.0, 24.0)), [3, 5]);
        assert_eq!(offered(&nvidia(24.0, 22.5, 24.0)), [4]);
        assert_eq!(offered(&plain(3.0)), [0usize; 0]);
        assert_eq!(offered(&plain(12.0)), [1]);
    }

    #[test]
    fn driver_versions_are_read_and_compared() {
        assert!(
            too_old("470.256.02") && too_old("525.59") && !too_old("525.60.13") && !too_old("610.12") && !too_old("?")
        );
        assert_eq!(nvidia_version("31.0.15.2560").as_deref(), Some("525.60"));
        assert_eq!(nvidia_version("32.0.15.8142").as_deref(), Some("581.42"));
        assert_eq!(nvidia_version("1.2"), None);
        let listed = "Instance ID:   PCI\\VEN_10DE&DEV_2D04&REV_A1\\69D6\n  Status: Started\n\nInstance ID:  PCI\\ven_8086&dev_9bc5\\3\n";
        assert_eq!(makers_in(listed), ["NVIDIA", "Intel"]);
        assert_eq!(makers_in("    MatchingDeviceId    REG_SZ    RdpIdd_IndirectDisplay"), [""; 0]);
    }

    #[test]
    fn answers_are_understood() {
        assert_eq!(answered("", 3), Ok(Some(0)));
        assert_eq!(answered(" 2 ", 3), Ok(Some(1)));
        assert_eq!(answered("q", 3), Ok(None));
        assert_eq!(answered("4", 3), Err(()));
        assert_eq!(answered("0", 3), Err(()));
        assert_eq!(answered("what", 3), Err(()));
    }

    #[test]
    fn a_full_disk_is_noticed() {
        assert!(has_room(None, &FILES[0]) && has_room(Some(4_000_000_000), &FILES[0]));
        assert!(!has_room(Some(3_000_000_000), &FILES[0]));
    }
}
