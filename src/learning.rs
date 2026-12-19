//! # Learning from your chats: off unless you turn it on
//!
//! tensrun can keep two things from your chats on disk to answer faster later: the beginnings of long prompts it
//! has seen twice (so that they are not read again), and a draft table of the phrases each model often writes to you
//! (so that it can propose them). Both are kept on this computer, readable by you alone. Nothing from a chat is
//! written to disk unless learning is on.
//!
//! ```text
//!   --learn / --no-learn       decide for this run
//!     else  config.toml's `learn = true | false`
//!     else  asked once, at a terminal, and the answer saved there
//!     else  off (a script, a server, a background server started by --keep)
//! ```
//!
//! DECISION (the owner, 2026-12-14): one switch for both, off unless turned on, asked about on the first run at a
//! terminal and kept in a config file; `--learn` and `--no-learn` decide for one run. tensrun 0.1.0 kept prompts on
//! disk by default: what it kept is left where it is and no longer used, and the question says how to remove it.
//!
//! ## Not done here
//!
//! - The prompts and tables themselves: tenslib keeps them (`SessionOptions::prompt_cache_dir`, `learn_drafts`);
//!   `open.rs` gives it their places only when [`decide`] says so.
//! - Memory: a server keeps recent conversations in memory (`--prompt-cache`) whatever this says; they go with it.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::cli::SessionArgs;

/// The config file's key.
const KEY: &str = "learn";

/// tensrun's config file: `$XDG_CONFIG_HOME/tensrun/config.toml`, else `~/.config/tensrun/config.toml`; on Windows,
/// which sets no `HOME`, `%APPDATA%\tensrun\config.toml` (the folder for a user's settings).
pub fn config_path() -> PathBuf {
    let set = |name: &str| std::env::var_os(name).filter(|d| !d.is_empty()).map(PathBuf::from);
    let home = set("XDG_CONFIG_HOME").unwrap_or_else(|| {
        if cfg!(windows) {
            set("APPDATA").unwrap_or_else(std::env::temp_dir)
        } else {
            set("HOME").unwrap_or_else(std::env::temp_dir).join(".config")
        }
    });
    home.join("tensrun").join("config.toml")
}

/// The config file's `learn`, if it says `true` or `false`.
fn read(config: &Path) -> Option<bool> {
    let text = std::fs::read_to_string(config).ok()?;
    text.lines().find_map(|line| {
        let (key, value) = line.split_once('=')?;
        if key.trim() != KEY {
            return None;
        }
        match value.split('#').next()?.trim() {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        }
    })
}

/// Writes `learn = <on>` into the config file: its line replaced where there is one, else added; every other line
/// is kept as it is. A new file gets a line saying what it is.
fn write(config: &Path, on: bool) -> std::io::Result<()> {
    let line = format!("{KEY} = {on}");
    let text = std::fs::read_to_string(config).unwrap_or_default();
    let mut replaced = false;
    let mut lines: Vec<String> = text
        .lines()
        .map(|l| match l.split_once('=') {
            Some((key, _)) if key.trim() == KEY && !replaced => {
                replaced = true;
                line.clone()
            }
            _ => l.to_string(),
        })
        .collect();
    if !replaced {
        if text.is_empty() {
            lines.push("# tensrun's settings.".to_string());
            lines.push(
                "# learn: whether tensrun keeps data from your chats on disk to answer faster later (--learn and \
                 --no-learn decide for one run)."
                    .to_string(),
            );
        }
        lines.push(line);
    }
    if let Some(dir) = config.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(config, lines.join("\n") + "\n")
}

/// Whether to learn: the flags, else the config file, else (`interactive`) `ask`'s answer, saved, else off.
/// `ask` gives `None` when there was no answer (the input ended): nothing is saved, and this run does not learn.
fn resolve(on: bool, off: bool, config: &Path, interactive: bool, ask: impl FnOnce() -> Option<bool>) -> bool {
    if off {
        return false;
    }
    if on {
        return true;
    }
    if let Some(saved) = read(config) {
        return saved;
    }
    if !interactive {
        return false;
    }
    match ask() {
        Some(answer) => {
            if let Err(e) = write(config, answer) {
                log::warn!("the answer could not be saved in {}: {e}", config.display());
            }
            answer
        }
        None => false,
    }
}

/// The files and bytes under `dir`, at any depth.
fn kept(dir: &Path) -> (usize, u64) {
    let mut found = (0, 0);
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            let (n, b) = kept(&path);
            found = (found.0 + n, found.1 + b);
        } else {
            found = (found.0 + 1, found.1 + entry.metadata().map_or(0, |m| m.len()));
        }
    }
    found
}

/// Asks at the terminal, on standard error, and says where the answer is kept and how one run decides otherwise.
fn ask_terminal(config: &Path) -> Option<bool> {
    eprintln!(
        "tensrun can learn from your chats, to answer faster later. With learning on, it keeps on this computer, \
         readable by you alone:\n  \
         - the beginnings of long prompts it has seen twice (an agent's instructions, a document), so that they are \
         not read again;\n  \
         - which phrases each model often writes to you, so that it can propose them.\n\
         Nothing from your chats is kept on disk unless learning is on. `tensrun cache` shows what is kept, `tensrun \
         cache clear` removes it."
    );
    eprint!("Turn learning on? [y/N] ");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line).ok()? == 0 {
        eprintln!();
        return None;
    }
    let on = matches!(line.trim(), "y" | "Y" | "yes" | "Yes");
    eprintln!(
        "Learning is {} (saved in {}): {} decides otherwise for one run.",
        if on { "on" } else { "off" },
        config.display(),
        if on { "--no-learn" } else { "--learn" }
    );
    if !on {
        let (n, bytes) = kept(&crate::open::prompt_cache_dir());
        if n > 0 {
            eprintln!(
                "An earlier tensrun kept {n} prompt file(s), {:.1} GiB, in {}: left there and no longer used. `tensrun \
                 cache clear` removes them.",
                bytes as f64 / f64::from(1u32 << 30),
                crate::open::prompt_cache_dir().display()
            );
        }
    }
    Some(on)
}

/// Whether this run learns from chats ([`resolve`]: flags, config file, asked once at a terminal, else off). Decided
/// once in a process, so that a background server started for this run is told the same.
pub fn decide(args: &SessionArgs) -> bool {
    static DECIDED: OnceLock<bool> = OnceLock::new();
    *DECIDED.get_or_init(|| {
        let config = config_path();
        let interactive = std::io::stdin().is_terminal() && std::io::stderr().is_terminal() && !crate::logging::quiet();
        resolve(args.learn || args.learn_drafts, args.no_learn, &config, interactive, || ask_terminal(&config))
    })
}

/// A line for `tensrun cache`: whether learning is on, and where that is set.
pub fn status() -> String {
    let config = config_path();
    match read(&config) {
        Some(true) => format!("learning from chats: on (learn = true in {})", config.display()),
        Some(false) => format!("learning from chats: off (learn = false in {})", config.display()),
        None => {
            format!("learning from chats: off (not set in {}; asked at the first chat at a terminal)", config.display())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tensrun-learning-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // A file left by an earlier run with the same process id (Windows reuses them soon) would answer for the test.
        let config = dir.join("config.toml");
        let _ = std::fs::remove_file(&config);
        config
    }

    /// The flags decide; then the file; then the question, at a terminal alone; else off.
    #[test]
    fn the_flags_then_the_file_then_the_question_decide() {
        let config = temp("order");
        let never = || -> Option<bool> { panic!("asked") };
        assert!(!resolve(false, true, &config, true, never));
        assert!(resolve(true, false, &config, true, never));
        assert!(!resolve(false, false, &config, false, never), "a script is not asked, and does not learn");
        assert!(resolve(false, false, &config, true, || Some(true)));
        assert_eq!(read(&config), Some(true), "the answer is saved");
        assert!(resolve(false, false, &config, true, never), "and not asked again");
        assert!(!resolve(false, true, &config, true, never), "--no-learn wins over the file");
    }

    /// No answer (the input ended) saves nothing and does not learn.
    #[test]
    fn no_answer_saves_nothing() {
        let config = temp("none");
        assert!(!resolve(false, false, &config, true, || None));
        assert_eq!(read(&config), None);
    }

    /// Writing keeps the file's other lines, and replaces the setting's own.
    #[test]
    fn the_file_keeps_its_other_lines() {
        let config = temp("lines");
        std::fs::write(&config, "# mine\nother = 1\nlearn = true # a note\n").unwrap();
        assert_eq!(read(&config), Some(true));
        write(&config, false).unwrap();
        assert_eq!(std::fs::read_to_string(&config).unwrap(), "# mine\nother = 1\nlearn = false\n");
        assert_eq!(read(&config), Some(false));
    }
}
