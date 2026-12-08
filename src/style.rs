//! # Colour
//!
//! tensrun colours what it says on a terminal with ANSI escape codes: warnings yellow, errors red, and the lines
//! about the model and its speed dim, so that the replies stand out. `--color` chooses: `auto` (the default) colours
//! a stream that is a terminal, unless the NO_COLOR environment variable is set and not empty (no-color.org) or
//! TERM is `dumb`; `always` and `never` do as they say. The replies are never coloured; a reply's reasoning is
//! shown dim (repl.rs) where colour is on.

use std::io::IsTerminal;
use std::sync::atomic::{AtomicU8, Ordering};

/// `--color`'s choice: 0 auto, 1 always, 2 never.
static CHOICE: AtomicU8 = AtomicU8::new(0);

/// Records `--color` (auto, always or never).
///
/// # Errors
///
/// Another word.
pub fn init(choice: &str) -> Result<(), String> {
    let n = match choice {
        "auto" => 0,
        "always" => 1,
        "never" => 2,
        other => return Err(format!("--color {other:?}: use auto, always or never")),
    };
    CHOICE.store(n, Ordering::Relaxed);
    Ok(())
}

/// The two streams tensrun writes to.
#[derive(Clone, Copy)]
pub enum Stream {
    Stdout,
    Stderr,
}

/// Whether what goes to `stream` is coloured.
pub fn on(stream: Stream) -> bool {
    match CHOICE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let terminal = match stream {
                Stream::Stdout => std::io::stdout().is_terminal(),
                Stream::Stderr => std::io::stderr().is_terminal(),
            };
            let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
            terminal && !no_color && std::env::var("TERM").is_ok_and(|t| t != "dumb")
        }
    }
}

/// Dim: lines about the model, its loading and its speed.
pub const DIM: &str = "\x1b[2m";
/// Yellow: warnings.
pub const WARNING: &str = "\x1b[33m";
/// Bold red: errors.
pub const ERROR: &str = "\x1b[1;31m";
/// Back to plain text.
pub const PLAIN: &str = "\x1b[0m";

/// `text` in `colour` where `stream` is coloured, else as it is.
pub fn paint(stream: Stream, colour: &str, text: &str) -> String {
    if on(stream) { format!("{colour}{text}{PLAIN}") } else { text.to_string() }
}

/// A line for standard error, dim where coloured.
pub fn dim(text: &str) -> String {
    paint(Stream::Stderr, DIM, text)
}

/// "warning: " for standard error, yellow where coloured.
pub fn warning() -> String {
    paint(Stream::Stderr, WARNING, "warning:")
}

/// `label` for an error line on standard error ("error:", "tensrun:"), red where coloured.
pub fn error(label: &str) -> String {
    paint(Stream::Stderr, ERROR, label)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `never` leaves text as it is, `always` wraps it; another word is refused.
    #[test]
    fn the_choice_decides() {
        init("never").unwrap();
        assert_eq!(paint(Stream::Stderr, WARNING, "x"), "x");
        init("always").unwrap();
        assert_eq!(paint(Stream::Stdout, DIM, "x"), "\x1b[2mx\x1b[0m");
        assert!(init("sometimes").is_err());
        init("auto").unwrap();
    }
}
