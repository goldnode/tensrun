//! # Saying why the first run on a GPU waits
//!
//! NVIDIA's driver compiles tensrun's GPU kernels for the card the first time it meets them (a GPU new to this user,
//! or after a driver update) and keeps them, so later runs start at once. Over a model's formats the compiling can
//! take tens of seconds, during which tensrun showed nothing (seen on Windows on 2026-12-14: a first reply took
//! 22 s, the next 1 s). A thread watches tensmath-cuda's `compiling()` while models load and answer, and says, when
//! compiling has gone on past two seconds, that the kernels are being prepared; and says so again where more are compiled
//! later. (The first question to a new card waited 20 s after the chat had opened, in silence: seen on Windows, 2026-12-26.)
//!
//! The note says what is happening, not how to avoid it (the owner's rule for messages about the user's system).
//!
//! ## Not done here
//!
//! - Knowing beforehand whether the driver has the kernels already: it does not say, so the note waits for the
//!   compiling to be slow rather than guessing.

/// What is said while the kernels are compiled.
#[cfg(feature = "cuda")]
const NOTE: &str = "Preparing the GPU's kernels for this card: done once for a new GPU or a new driver, and kept \
                    for later runs";

/// What is said when more are compiled after a pause: when the first question is asked, most often.
#[cfg(feature = "cuda")]
const MORE: &str = "Still preparing the GPU's kernels for this card, also only once";

/// How long compiling must have taken before the note is said: a run whose kernels the driver kept compiles for
/// milliseconds.
#[cfg(feature = "cuda")]
const AFTER: std::time::Duration = std::time::Duration::from_secs(2);

/// How much more compiling without a pause before it is said again.
#[cfg(feature = "cuda")]
const AGAIN: std::time::Duration = std::time::Duration::from_secs(12);

/// Starts the watching, once in a process: with `show`, the note is a line on standard error (the loading display's
/// line cleared first, on a terminal); without (`-q`, a server), an info message, shown with `-v`.
pub fn watch(show: bool) {
    #[cfg(feature = "cuda")]
    {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let spawned = std::thread::Builder::new().name("kernel-notice".to_string()).spawn(move || {
                let began = std::time::Instant::now();
                // Kernels of a format are compiled when it is first used, which may be well after loading: the watching
                // ends after half an hour. `counted`: the compiling up to the last note or pause; `said`: a note since that pause.
                let (mut counted, mut said, mut times) = (std::time::Duration::ZERO, false, 0);
                let mut idle_since = None;
                while began.elapsed() < std::time::Duration::from_secs(30 * 60) {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    let compiling = tensmem::tensmath_cuda::compiling();
                    if !compiling.under_way {
                        // A pause is a second without compiling: modules follow one another more closely than that.
                        let since = *idle_since.get_or_insert_with(std::time::Instant::now);
                        if since.elapsed() >= std::time::Duration::from_secs(1) {
                            (counted, said) = (compiling.total, false);
                        }
                        continue;
                    }
                    idle_since = None;
                    let now = compiling.total.saturating_sub(counted);
                    if now >= if said { AGAIN } else { AFTER } && times < 4 {
                        say(show, if times == 0 { NOTE } else { MORE });
                        (counted, said, times) = (compiling.total, true, times + 1);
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

/// Says `note`.
#[cfg(feature = "cuda")]
fn say(show: bool, note: &str) {
    use std::io::IsTerminal;
    if !show {
        log::info!("{note}");
    } else if std::io::stderr().is_terminal() {
        eprintln!("\r\x1b[K{note}");
    } else {
        eprintln!("{note}");
    }
}
