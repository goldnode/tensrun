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

/// The columns to write in on `stream`: the terminal's, at most 100 (longer lines are hard to read), or `None` where it is no
/// terminal, whose text is left whole for the program that reads it.
pub fn width(stream: Stream) -> Option<usize> {
    let size = match stream {
        Stream::Stdout => terminal_size::terminal_size_of(std::io::stdout()),
        Stream::Stderr => terminal_size::terminal_size_of(std::io::stderr()),
    };
    // The last column is left free: some terminals begin a new line when it is written.
    size.map(|(terminal_size::Width(columns), _)| usize::from(columns).saturating_sub(1).clamp(20, 100))
}

/// `text` broken between words into lines of at most `width` columns, each line after its first begun with `indent`; a
/// line's own indent is kept. A word longer than a line (a path) stays whole. Terminals break lines inside words.
/// `text` holds no colours: they would count as columns.
pub fn wrap(text: &str, indent: &str, width: Option<usize>) -> String {
    let Some(width) = width else { return text.to_string() };
    let mut out = String::new();
    for (n, line) in text.split('\n').enumerate() {
        if n > 0 {
            out.push('\n');
        }
        let words = line.trim_start();
        out.push_str(&line[..line.len() - words.len()]);
        let mut used = line.len() - words.len();
        for (m, word) in words.split(' ').enumerate() {
            let long = word.chars().count();
            if m > 0 && used + 1 + long > width {
                out.push('\n');
                out.push_str(indent);
                used = indent.len();
            } else if m > 0 {
                out.push(' ');
                used += 1;
            }
            out.push_str(word);
            used += long;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_break_between_words() {
        assert_eq!(wrap("one two three", "", None), "one two three");
        assert_eq!(wrap("one two three", "  ", Some(8)), "one two\n  three");
        assert_eq!(wrap("  - one two three\nfour", "    ", Some(9)), "  - one\n    two\n    three\nfour");
        assert_eq!(wrap("in C:\\a\\very\\long\\path it is", "", Some(10)), "in\nC:\\a\\very\\long\\path\nit is");
        // A table's spaces are kept while the line fits.
        assert_eq!(wrap("  Memory     16 GB", "", Some(40)), "  Memory     16 GB");
    }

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
