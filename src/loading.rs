//! # Loading progress
//!
//! What `tensrun chat` shows while a model loads (tenslib's `SessionOptions::progress`). On a terminal, one line
//! rewritten as loading goes, saying where the weights are going and how far it has got, then a line saying how
//! long it took and how much went where. When standard error is not a terminal, only the first and last lines.
//! `-q` shows none of it. A draft model loads first, under its own lines.
//!
//! ```text
//!   Loading llama-3.1-8b into GPU memory (cuda:0): 45%
//!   Loaded llama-3.1-8b in 4.9 s: 4.3 GiB in GPU memory (cuda:0)
//! ```

use std::io::{IsTerminal, Write};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tenslib::session::LoadProgress;
use tensmem::{DeviceId, DeviceKind};

/// The loading lines of one `Session::open`.
pub struct Display {
    state: Arc<Mutex<State>>,
}

struct State {
    terminal: bool,
    model: String,
    draft: Option<String>,
    /// When the model now loading started: the display's creation, or the end of the draft's loading.
    since: Instant,
    /// The model now loading: whether it is the draft, and the bytes that went to each memory.
    draft_now: bool,
    to: Vec<(DeviceId, u64)>,
    /// What the line shows now, so that it is written again only when that changes.
    shown: Option<(DeviceId, u64)>,
}

impl Display {
    /// Starts the lines for loading `model` (and `draft`, as the user named them), with a first line at once:
    /// reading the file and planning come before any weights load.
    pub fn new(model: &str, draft: Option<&str>) -> Self {
        let terminal = std::io::stderr().is_terminal();
        let mut err = std::io::stderr();
        let first = crate::style::dim(&format!("Loading {model} ..."));
        if terminal {
            let _ = write!(err, "{first}");
            let _ = err.flush();
        } else {
            let _ = writeln!(err, "{first}");
        }
        let state = State {
            terminal,
            model: model.to_string(),
            draft: draft.map(str::to_string),
            since: Instant::now(),
            draft_now: draft.is_some(),
            to: Vec::new(),
            shown: None,
        };
        Display { state: Arc::new(Mutex::new(state)) }
    }

    /// One step of loading, as tenslib's `SessionOptions::progress` gives it.
    pub fn step(&self, p: LoadProgress) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).step(p);
    }

    /// A look at a loading that happens elsewhere (a background server's account of it, keep.rs): which model
    /// (`draft` or not), the memory it is loading into now, the bytes that have gone to each memory so far, and
    /// how far it has got.
    pub fn seen(&self, draft: bool, now: DeviceId, loaded: Vec<(DeviceId, u64)>, done: u64, total: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.model_now(draft);
        state.to = loaded;
        state.show(now, done, total);
    }

    /// Ends the lines once `Session::open` has returned: the last one when it opened the model, else only the
    /// end of the line on a terminal, so that the error is printed on a line of its own.
    pub fn finish(&self, opened: bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if opened {
            state.loaded();
        } else if state.terminal {
            eprintln!();
        }
    }
}

impl State {
    fn step(&mut self, p: LoadProgress) {
        self.model_now(p.draft);
        match self.to.iter_mut().find(|(device, _)| *device == p.to) {
            Some((_, bytes)) => *bytes += p.bytes,
            None => self.to.push((p.to, p.bytes)),
        }
        self.show(p.to, p.done, p.total);
    }

    /// The model whose loading the next figures are of: when it changes, the one before has loaded.
    fn model_now(&mut self, draft: bool) {
        if draft != self.draft_now {
            // The draft has loaded (unless it was refused before loading anything); the model itself follows.
            if !self.to.is_empty() {
                self.loaded();
            }
            self.draft_now = draft;
        }
    }

    /// The line rewritten, on a terminal, when the memory or the percentage has changed.
    fn show(&mut self, to: DeviceId, done: u64, total: u64) {
        let percent = done * 100 / total.max(1);
        if self.terminal && self.shown != Some((to, percent)) {
            self.shown = Some((to, percent));
            // \x1b[K clears what is left of a longer line before.
            let line = crate::style::dim(&format!("Loading {} into {}: {percent}%", self.name(), memory(to)));
            eprint!("\r{line}\x1b[K");
            let _ = std::io::stderr().flush();
        }
    }

    /// The line for a model loaded, and a fresh start for the next.
    fn loaded(&mut self) {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        let mut line = format!("Loaded {} in {:.1} s", self.name(), self.since.elapsed().as_secs_f64());
        let parts: Vec<String> =
            self.to.iter().map(|&(device, bytes)| format!("{:.1} GiB in {}", gib(bytes), memory(device))).collect();
        if !parts.is_empty() {
            line = format!("{line}: {}", parts.join(", "));
        }
        let line = crate::style::dim(&line);
        if self.terminal {
            eprintln!("\r{line}\x1b[K");
        } else {
            eprintln!("{line}");
        }
        self.since = Instant::now();
        self.to.clear();
        self.shown = None;
    }

    fn name(&self) -> String {
        match (&self.draft, self.draft_now) {
            (Some(draft), true) => format!("the draft {draft}"),
            _ => self.model.clone(),
        }
    }
}

/// A device's memory, in words.
fn memory(device: DeviceId) -> String {
    match device.kind() {
        DeviceKind::Cpu => "CPU memory".to_string(),
        _ => format!("GPU memory ({device})"),
    }
}
