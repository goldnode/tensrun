//! # Saying why the first run on a GPU waits
//!
//! NVIDIA's driver compiles tensrun's GPU kernels for the card the first time it meets them (a GPU new to this user,
//! or after a driver update) and keeps them, so later runs start at once. Over a model's formats the compiling can
//! take tens of seconds, during which tensrun showed nothing (seen on Windows on 2026-12-14: a first reply took
//! 22 s, the next 1 s). A thread watches tensmath-cuda's `compiling()` while models load and answer, and says once,
//! when compiling has gone on past two seconds, that the kernels are being prepared.
//!
//! The note says what is happening, not how to avoid it (the owner's rule for messages about the user's system).
//!
//! ## Not done here
//!
//! - Knowing beforehand whether the driver has the kernels already: it does not say, so the note waits for the
//!   compiling to be slow rather than guessing.

/// What is said, once, while the kernels are compiled.
#[cfg(feature = "cuda")]
const NOTE: &str = "Preparing the GPU's kernels for this card: done once for a new GPU or a new driver, and kept \
                    for later runs";

/// How long compiling must have taken before the note is said: a run whose kernels the driver kept compiles for
/// milliseconds.
#[cfg(feature = "cuda")]
const AFTER: std::time::Duration = std::time::Duration::from_secs(2);

/// Starts the watching, once in a process: with `show`, the note is a line on standard error (the loading display's
/// line cleared first, on a terminal); without (`-q`, a server), an info message, shown with `-v`.
pub fn watch(show: bool) {
    #[cfg(feature = "cuda")]
    {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let spawned = std::thread::Builder::new().name("kernel-notice".to_string()).spawn(move || {
                let began = std::time::Instant::now();
                // Kernels of a format are compiled when it is first used, which may be well after loading; the
                // watching ends after half an hour, or once the note is said.
                while began.elapsed() < std::time::Duration::from_secs(30 * 60) {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    let compiling = tensmem::tensmath_cuda::compiling();
                    if compiling.under_way && compiling.total >= AFTER {
                        say(show);
                        return;
                    }
                }
            });
            if let Err(e) = spawned {
                log::debug!("the kernel notice's thread did not start: {e}");
            }
        });
    }
    #[cfg(not(feature = "cuda"))]
    let _ = show;
}

/// Says [`NOTE`].
#[cfg(feature = "cuda")]
fn say(show: bool) {
    use std::io::IsTerminal;
    if !show {
        log::info!("{NOTE}");
    } else if std::io::stderr().is_terminal() {
        eprintln!("\r\x1b[K{NOTE}");
    } else {
        eprintln!("{NOTE}");
    }
}
