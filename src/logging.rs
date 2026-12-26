//! # Log messages
//!
//! tenslib reports what it decides and what it recovers from through the `log` crate (tenslib's lib.rs,
//! "Logging"); this logger prints those messages, and tensrun's own, to standard error. Messages of other crates
//! (the line editor's, for example) are not shown, so that -vvv stays about tensrun.
//!
//! ```text
//!   warning: GPU memory was taken by another program: ...     warn, shown by default
//!   info: placed on cuda:0: 14.1 GiB of weights there, ...    -v
//!   debug [tenslib::session]: placement on cuda:0: room ...   -vv
//!   trace [tenslib::model::gpu]: ...                          -vvv
//! ```

use std::sync::atomic::{AtomicBool, Ordering};

use log::{Level, LevelFilter, Log, Metadata, Record};

/// Set by -q: tensrun's own progress and summary lines are not printed (warnings and errors still are).
static QUIET: AtomicBool = AtomicBool::new(false);

/// Whether -q asked for only the replies, warnings and errors.
pub fn quiet() -> bool {
    QUIET.load(Ordering::Relaxed)
}

/// The crates whose messages are shown: tensrun and every tens library it is built from (a crate's name as a log
/// target has `_` for `-`).
const OURS: [&str; 11] = [
    "tenslib",
    "tensmem",
    "tensrun",
    "tensserve",
    "tensapi",
    "tensformats",
    "tenstok",
    "tenschat",
    "tensgrammar",
    "tensmath",
    "tensmath_cuda",
];

struct StderrLogger;

/// The message wrapped for the terminal, to follow `label` and a space on its first line.
fn after(label: &str, record: &Record) -> String {
    let whole = crate::style::wrap(
        &format!("{label} {}", record.args()),
        "",
        crate::style::width(crate::style::Stream::Stderr),
    );
    whole[label.len()..].trim_start().to_string()
}

impl Log for StderrLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        let crate_name = metadata.target().split("::").next().unwrap_or("");
        metadata.level() <= log::max_level() && OURS.contains(&crate_name)
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        match record.level() {
            Level::Error => eprintln!("{} {}", crate::style::error("error:"), after("error:", record)),
            Level::Warn => eprintln!("{} {}", crate::style::warning(), after("warning:", record)),
            Level::Info => eprintln!("{}", crate::style::dim(&format!("info: {}", record.args()))),
            Level::Debug => {
                eprintln!("{}", crate::style::dim(&format!("debug [{}]: {}", record.target(), record.args())))
            }
            Level::Trace => {
                eprintln!("{}", crate::style::dim(&format!("trace [{}]: {}", record.target(), record.args())))
            }
        }
    }

    fn flush(&self) {}
}

static LOGGER: StderrLogger = StderrLogger;

/// Installs the logger at the level the options ask for: `level` by name (from --log-level, else the
/// TENSRUN_LOG environment variable), else warnings and one more level for each -v; and records `quiet` (-q,
/// [`quiet`]), which leaves the level as it is.
///
/// # Errors
///
/// A level name that is not one of off, error, warn, info, debug, trace.
pub fn init(verbose: u8, level: Option<&str>, quiet: bool) -> Result<(), String> {
    QUIET.store(quiet, Ordering::Relaxed);
    let from_env = std::env::var("TENSRUN_LOG").ok();
    let filter = match level.or(from_env.as_deref()) {
        Some(name) => name
            .parse::<LevelFilter>()
            .map_err(|_| format!("log level {name:?}: use off, error, warn, info, debug or trace"))?,
        None => match verbose {
            0 => LevelFilter::Warn,
            1 => LevelFilter::Info,
            2 => LevelFilter::Debug,
            _ => LevelFilter::Trace,
        },
    };
    // A logger is set once; a second call (none in tensrun) keeps the first.
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(filter);
    Ok(())
}
