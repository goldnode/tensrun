//! # `tensrun chat`: the interactive chat loop
//!
//! Reads a line from the user, sends it to the model through a tenslib [`Session`], and prints the
//! reply as it is generated. Lines starting with `/` are commands (see [`HELP`]).
//!
//! ```text
//!   prompt --user line--> Session::reply --text pieces--> stdout
//!     ^                                                     |
//!     +-------------------- next line <---------------------+
//! ```
//!
//! ## Reasoning
//!
//! Some models write their reasoning before the answer: Qwen3 in a `<think>` block, gpt-oss in its harmony
//! "analysis" channel before the "final" one, K2-Horizon in an `<ifm|think>` block that its chat template opens
//! at the end of the prompt, so that the reply starts inside it (`Session::reply_opens_reasoning`). Where there
//! is colour (a terminal, unless it is turned off), [`ReplyView`] shows the reasoning dimmed and leaves out those
//! markers, which tenslib's `chat::ReplyParts` finds; elsewhere (a pipe, a file) the reply is the model's text as
//! it is. What goes back to the model is decided in tenslib (`chat::Message::assistant_reply`), not here.
//!
//! ## Ctrl-C
//!
//! At the prompt, Ctrl-C clears the line and Ctrl-D (or `/exit`) quits, as in a shell. While the
//! model is replying, Ctrl-C stops the reply and returns to the prompt; what was generated so far is
//! kept in the conversation. A signal handler sets a flag that the session checks between tokens.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use tenslib::chat::{Message, Part, ReplyParts};
use tenslib::session::Session;

use crate::style::{self, DIM, PLAIN, Stream};

/// The help text for `/help`.
pub const HELP: &str = "\\
Commands:
  /help              show this help
  /exit, /quit       leave (Ctrl-D does the same)
  /reset             start a new conversation (keeps the system prompt)
  /system [text]     set the system prompt, or remove it with no text; starts a new conversation
  /params            show the model and sampling settings
  /model             show what the model is: its file, architecture, size, number format and context
  /model <name>      change to another model (a name as for -m), keeping the conversation
  /models [words]    list the models on this machine, or those matching the words
  /memory            show where memory goes: weights, cache, the draft, the GPU and the CPU
  /plan              show how the model was placed: the ways considered and their predicted speeds
  /image <file>      show the model a picture (PNG or JPEG) with your next message; its projector file is found
                     on its own where it lies beside the model, else give it with --mmproj
  /save <file>       save the conversation as JSON (its text; pictures are not saved)
  /load <file>       load a conversation saved with /save
Ctrl-C stops a reply; at the prompt it clears the line.";

/// `bytes` in GiB, to one place.
fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// What `/model` prints.
fn model_report(session: &mut Session, about: &About) -> String {
    use std::fmt::Write as _;
    let c = session.model().config();
    let d = about.description.clone().unwrap_or_default();
    let mut out = String::new();
    let _ = writeln!(out, "model:         {}", about.given);
    let parts = if about.parts > 1 { format!(" (and its other {} parts)", about.parts - 1) } else { String::new() };
    let _ = writeln!(out, "file:          {}{parts}", about.path.display());
    if let Some(name) = &d.name {
        let _ = writeln!(out, "its name:      {name}");
    }
    let _ = writeln!(
        out,
        "architecture:  {}: {} layers, width {}, {} heads / {} KV heads, vocabulary {}{}",
        c.arch.name(),
        c.n_layer,
        c.n_embd,
        c.n_head,
        c.n_head_kv,
        c.n_vocab,
        if c.n_expert > 0 {
            format!(", {} experts ({} used a token)", c.n_expert, c.n_expert_used)
        } else {
            String::new()
        }
    );
    let size = match (d.parameters, &d.quantization) {
        (Some(p), Some(q)) => format!("{:.2} billion parameters, stored as {q}", p as f64 / 1e9),
        (Some(p), None) => format!("{:.2} billion parameters", p as f64 / 1e9),
        (None, Some(q)) => format!("stored as {q}"),
        (None, None) => "unknown".to_string(),
    };
    let _ = writeln!(out, "size:          {size}");
    let _ = writeln!(
        out,
        "context:       {} tokens in this session ({} used); trained for {}",
        session.n_ctx(),
        session.n_cached(),
        c.n_ctx_train
    );
    let template = if about.template_replaced {
        "replaced (--chat-template)"
    } else if d.chat_template {
        "the model's own"
    } else {
        "none in the file"
    };
    let _ = writeln!(out, "chat template: {template}");
    let mode = match session.model().precision() {
        tenslib::model::Precision::Exact => "exact",
        tenslib::model::Precision::Fast => "fast",
    };
    let threads = crate::open::cpu_threads(about.threads);
    let _ = writeln!(out, "runs on:       {}, {mode} mode, {threads}", session.device());
    if let Some(draft) = &about.draft {
        let used = if session.memory().draft.is_some() { "" } else { " (not used; the warning at loading said why)" };
        let _ = writeln!(out, "draft model:   {draft}{used}");
    }
    out
}

/// What `/memory` prints.
fn memory_report(session: &mut Session) -> String {
    use std::fmt::Write as _;
    let m = session.memory();
    let gpu_name = m.gpu.as_ref().map_or("GPU memory".to_string(), |g| format!("GPU memory ({})", g.device));
    let mut out = String::new();
    let mut weights = Vec::new();
    if m.model.weights_gpu > 0 {
        weights.push(format!("{} in {gpu_name}", gib(m.model.weights_gpu)));
    }
    if m.model.weights_cpu > 0 || weights.is_empty() {
        let streamed = if m.model.weights_streamed > 0 {
            format!(" ({} of it copied to the GPU for each prompt)", gib(m.model.weights_streamed))
        } else {
            String::new()
        };
        weights.push(format!("{} in CPU memory{streamed}", gib(m.model.weights_cpu)));
    }
    let _ = writeln!(out, "model weights: {}", weights.join(", "));
    let where_cache = |on_gpu: bool| if on_gpu { gpu_name.clone() } else { "CPU memory".to_string() };
    let _ = writeln!(
        out,
        "KV cache:      {}{} in {} for {} tokens ({} used{})",
        if m.model.cache_on_gpu { "" } else { "up to " },
        gib(m.model.cache),
        where_cache(m.model.cache_on_gpu),
        session.n_ctx(),
        session.n_cached(),
        if m.model.cache_on_gpu { "" } else { "; it grows as they are" }
    );
    if let Some(d) = &m.draft {
        let _ = writeln!(
            out,
            "draft model:   {} of weights in {}, {} of cache in {}",
            gib(d.weights_gpu + d.weights_cpu),
            if d.weights_gpu > 0 { gpu_name.clone() } else { "CPU memory".to_string() },
            gib(d.cache),
            where_cache(d.cache_on_gpu)
        );
    }
    if let Some(g) = &m.gpu {
        let _ = writeln!(
            out,
            "{} ({}): tensrun uses {}: {} lasting (weights, caches, small tensors), {} working memory held, {} \
             working buffers",
            g.device,
            g.name,
            gib(g.lasting + g.held + g.pools),
            gib(g.lasting),
            gib(g.held),
            gib(g.pools)
        );
        if let (Some(total), Some(free)) = (g.total, g.free) {
            let _ = writeln!(out, "               {} of its {} free, to every program", gib(free), gib(total));
        }
    }
    let cpu = tensmem::device::list_devices().into_iter().find(|d| d.id == tensmem::DeviceId::CPU);
    let resident = resident_bytes()
        .map_or(String::new(), |b| format!("tensrun has {} resident (mapped model files included); ", gib(b)));
    if let Some(cpu) = cpu {
        let within = cpu.limit.as_ref().map_or(String::new(), |l| format!(" within {} of {}", l.what, gib(l.bytes)));
        let _ = writeln!(
            out,
            "CPU memory:    {resident}{} of {} available{within}",
            cpu.free_bytes.map_or("?".to_string(), gib),
            cpu.total_bytes.map_or("?".to_string(), gib)
        );
    }
    out
}

/// This process's resident memory (`VmRSS` in /proc/self/status), where the system says.
fn resident_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib: u64 =
        text.lines().find_map(|l| l.strip_prefix("VmRSS:"))?.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kib * 1024)
}

/// A conversation as saved by `/save`: a JSON list of `{role, content}` objects.
#[derive(serde::Serialize, serde::Deserialize)]
struct SavedMessage {
    role: String,
    content: String,
}

/// A model's name resolved: its file or directory, and its parts when a store names them otherwise
/// ([`crate::models::resolve_parts`]).
pub type Resolved = (PathBuf, Vec<PathBuf>);

/// Loads a model with the session's settings: by the name given, or by what that name was resolved to when that
/// is known. Returns the session and what `/model` says of it.
pub type Open<'a> = dyn Fn(&str, Option<Resolved>) -> Result<(Session, About), String> + 'a;

/// What `/model` says beyond what the session knows: how the user named the model, where it was found, what its
/// header says, and the settings it runs with.
pub struct About {
    /// The model as the user gave it (a path or a name), and the file or directory it resolved to.
    pub given: String,
    pub path: PathBuf,
    /// Its parts, for a model split over several files.
    pub parts: usize,
    /// What its header says ([`crate::models::describe_path`]).
    pub description: Option<crate::models::Description>,
    /// Whether --chat-template replaced the model's own.
    pub template_replaced: bool,
    /// The CPU threads the products use.
    pub threads: usize,
    /// The draft model as the user gave it, if any.
    pub draft: Option<String>,
}

/// Runs the chat loop until the user quits.
///
/// `open` loads another model with the session's settings (`/model <name>`): by its name, or by what the name
/// was resolved to when that is known.
///
/// # Errors
///
/// Only for failures of the terminal itself; model errors are printed and the loop continues.
pub fn run(mut session: Session, mut about: About, max_tokens: Option<usize>, open: &Open<'_>) -> Result<(), String> {
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let cancel = Arc::clone(&cancel);
        // Only reached while generating: at the prompt, rustyline reads Ctrl-C as a key press.
        ctrlc::set_handler(move || cancel.store(true, Ordering::Relaxed))
            .map_err(|e| format!("cannot install the Ctrl-C handler: {e}"))?;
    }
    let mut editor = DefaultEditor::new().map_err(|e| format!("cannot open the terminal: {e}"))?;
    if !crate::logging::quiet() {
        println!(
            "{}",
            style::paint(Stream::Stdout, style::DIM, "Type a message and press Enter. /help lists commands.")
        );
    }

    loop {
        let line = match editor.readline("> ") {
            Ok(line) => line,
            Err(ReadlineError::Interrupted) => continue,
            Err(ReadlineError::Eof) => break,
            Err(e) => return Err(format!("terminal error: {e}")),
        };
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        let _ = editor.add_history_entry(text);
        if let Some(command) = text.strip_prefix('/') {
            match command_line(&mut session, command, &about) {
                Flow::Quit => break,
                Flow::Continue => continue,
                Flow::Switch(name, resolved) => {
                    // The conversation goes with the person to the new model; the old model leaves memory first,
                    // so that the new one has the room. If the new one cannot be loaded, the old one comes back.
                    let messages = session.messages().to_vec();
                    let before = about.given.clone();
                    drop(session);
                    let (opened, opened_about) = match open(&name, Some(resolved)) {
                        Ok(opened) => opened,
                        Err(e) => {
                            eprintln!("{} {e}", style::error("error:"));
                            open(&before, None).map_err(|e| format!("{before} could not be loaded again: {e}"))?
                        }
                    };
                    session = opened;
                    about = opened_about;
                    session.set_messages(messages);
                    continue;
                }
            }
        }

        cancel.store(false, Ordering::Relaxed);
        let mut stdout = std::io::stdout();
        // Reasoning is dimmed and its markers left out where there is colour; else the reply is as written.
        let mut view = ReplyView::new(style::on(Stream::Stdout));
        if session.reply_opens_reasoning(text) {
            let (opened, start) = view.in_reasoning();
            view = opened;
            let _ = stdout.write_all(start.as_bytes());
        }
        let result = session.reply(text, max_tokens, &cancel, |piece| {
            let _ = stdout.write_all(view.push(piece).as_bytes());
            let _ = stdout.flush();
        });
        let _ = stdout.write_all(view.finish().as_bytes());
        println!();
        match result {
            Ok(_) if crate::logging::quiet() => {}
            Ok((_, stats)) => {
                if cancel.load(Ordering::Relaxed) {
                    eprintln!("{}", style::paint(Stream::Stderr, style::WARNING, "[stopped]"));
                }
                // With a draft model: how many of its proposals the model kept.
                let drafted = if stats.proposed_tokens > 0 {
                    format!(", {} of {} drafted kept", stats.accepted_tokens, stats.proposed_tokens)
                } else {
                    String::new()
                };
                let line = format!(
                    "[{} prompt tokens {:.1}/s, {} generated {:.1}/s{drafted}, context {}/{}]",
                    stats.prompt_tokens,
                    per_second(stats.prompt_tokens, stats.prompt_seconds),
                    stats.generated_tokens,
                    per_second(stats.generated_tokens, stats.generate_seconds),
                    session.n_cached(),
                    session.n_ctx()
                );
                eprintln!("{}", style::dim(&line));
            }
            Err(e) => eprintln!("{} {e}", style::error("error:")),
        }
    }
    Ok(())
}

/// How a reply is shown: with colour, its reasoning dimmed and the markers around it left out (tenslib's
/// `ReplyParts` tells the parts apart); without, every piece as the model wrote it.
struct ReplyView {
    /// Whether the output is coloured; otherwise every piece is passed on as it is.
    styled: bool,
    parts: ReplyParts,
    /// Whether the text shown last was dimmed.
    dimmed: bool,
}

impl ReplyView {
    fn new(styled: bool) -> Self {
        ReplyView { styled, parts: ReplyParts::default(), dimmed: false }
    }

    /// A view of a reply that starts inside reasoning, its opening marker in the prompt (`prompt` is the rendered
    /// prompt's end, or the marker itself): dimmed from the start.
    fn in_reasoning(mut self) -> (Self, &'static str) {
        if self.styled {
            // K2-Horizon's block is the one a prompt leaves open (tenslib's `chat::OPENED_REASONING`).
            self.parts = ReplyParts::after("<ifm|think>");
            self.dimmed = true;
            (self, DIM)
        } else {
            (self, "")
        }
    }

    /// The text to write for `runs` of the reply: the dimming switched where the part changes.
    fn show(&mut self, runs: Vec<(Part, String)>) -> String {
        let mut out = String::new();
        for (part, text) in runs {
            let dim = part == Part::Reasoning;
            if dim != self.dimmed {
                out.push_str(if dim { DIM } else { PLAIN });
                self.dimmed = dim;
            }
            out.push_str(&text);
        }
        out
    }

    /// The text to write for the next piece of the reply.
    fn push(&mut self, piece: &str) -> String {
        if !self.styled {
            return piece.to_string();
        }
        let runs = self.parts.push(piece);
        self.show(runs)
    }

    /// The text still held back, and the end of the dimming, at the end of a reply.
    fn finish(&mut self) -> String {
        if !self.styled {
            return String::new();
        }
        let runs = self.parts.finish();
        let mut out = self.show(runs);
        if self.dimmed {
            out.push_str(PLAIN);
            self.dimmed = false;
        }
        out
    }
}

/// `count` a second, 0 when no time passed.
fn per_second(count: usize, seconds: f64) -> f64 {
    if seconds > 0.0 { count as f64 / seconds } else { 0.0 }
}

/// What the loop does after a command.
enum Flow {
    Continue,
    Quit,
    /// Load this model (as the person named it, and what the name resolved to) in place of the session's.
    Switch(String, Resolved),
}

/// Runs one `/command`.
fn command_line(session: &mut Session, command: &str, about: &About) -> Flow {
    let (name, argument) = command.split_once(char::is_whitespace).unwrap_or((command, ""));
    let argument = argument.trim();
    match name {
        "help" | "?" => println!("{HELP}"),
        "exit" | "quit" | "q" => return Flow::Quit,
        "reset" => {
            session.reset();
            println!("New conversation.");
        }
        "system" => {
            session.set_system((!argument.is_empty()).then_some(argument));
            session.reset();
            println!("{}", if argument.is_empty() { "System prompt removed." } else { "System prompt set." });
        }
        "params" => {
            let c = session.model().config();
            println!(
                "model: {} ({} layers, width {}, {} heads / {} KV heads, vocabulary {})",
                c.arch.name(),
                c.n_layer,
                c.n_embd,
                c.n_head,
                c.n_head_kv,
                c.n_vocab
            );
            println!("context: {} of {} tokens used", session.n_cached(), session.n_ctx());
            println!("sampling: {:?}", session.sampling());
        }
        "model" if argument.is_empty() => print!("{}", model_report(session, about)),
        // Resolved before anything is unloaded: a name that means no model leaves the session as it is.
        "model" => {
            match crate::models::resolve_parts(argument, false, crate::models::CHAT_FORMATS, crate::models::CHAT_KINDS)
            {
                Ok(resolved) => return Flow::Switch(argument.to_string(), resolved),
                Err(e) => eprintln!("{} {e}", style::error("error:")),
            }
        }
        "models" => {
            let words: Vec<String> = argument.split_whitespace().map(str::to_string).collect();
            match crate::models::list(&words, false) {
                Ok(list) => print!("{list}"),
                Err(e) => eprintln!("{} {e}", style::error("error:")),
            }
        }
        "image" => {
            // The first picture of a chat started without --mmproj: the model's own projector, if at hand.
            let ready = match crate::models::attach_projector(session, &about.path, &[], true) {
                Ok(true) => Ok(()),
                Ok(false) => Err(crate::run::no_projector(&about.path)),
                Err(e) => Err(e),
            };
            let shown = ready
                .and_then(|()| std::fs::read(argument).map_err(|e| format!("{argument}: {e}")))
                .and_then(|bytes| tenslib::vision::image::Image::decode(&bytes).map_err(|e| e.to_string()))
                .and_then(|image| {
                    let size = (image.width(), image.height());
                    session.show(std::sync::Arc::new(image)).map(|()| size).map_err(|e| e.to_string())
                });
            match shown {
                Ok((width, height)) => println!("Your next message shows {argument} ({width} x {height} pixels)."),
                Err(e) => eprintln!("{} {e}", style::error("error:")),
            }
        }
        "memory" => print!("{}", memory_report(session)),
        "plan" => match session.plan() {
            Some(plan) => {
                println!("Ways considered (* taken), predicted for this machine:");
                print!("{plan}");
            }
            None => {
                println!("No placement plan: the model runs on the CPU as asked, or this build has no GPU support.")
            }
        },
        "save" => match save(session, argument) {
            Ok(()) => println!("Saved to {argument}."),
            Err(e) => eprintln!("{} {e}", style::error("error:")),
        },
        "load" => match load(session, argument) {
            Ok(n) => println!("Loaded {n} messages from {argument}."),
            Err(e) => eprintln!("{} {e}", style::error("error:")),
        },
        other => eprintln!("unknown command /{other}; /help lists commands"),
    }
    Flow::Continue
}

fn save(session: &Session, path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("give a file name: /save chat.json".into());
    }
    let messages: Vec<SavedMessage> =
        session.messages().iter().map(|m| SavedMessage { role: m.role.clone(), content: m.content.clone() }).collect();
    let json = serde_json::to_string_pretty(&messages).map_err(|e| e.to_string())?;
    std::fs::write(Path::new(path), json).map_err(|e| format!("{path}: {e}"))
}

fn load(session: &mut Session, path: &str) -> Result<usize, String> {
    if path.is_empty() {
        return Err("give a file name: /load chat.json".into());
    }
    let text = std::fs::read_to_string(Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
    let saved: Vec<SavedMessage> = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let n = saved.len();
    session.set_messages(saved.into_iter().map(|m| Message::new(&m.role, &m.content)).collect());
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole reply shown, pieces split anywhere: reasoning dimmed, markers left out, the answer plain.
    #[test]
    fn reasoning_is_dimmed_and_markers_left_out() {
        let harmony = "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>final<|message|>Paris.";
        let think = "<think>\nhm\n</think>\n\nRome.";
        for (reply, want) in [
            (harmony, format!("{DIM}Think.{PLAIN}Paris.")),
            (think, format!("{DIM}\nhm\n{PLAIN}\n\nRome.")),
            ("<ifm|think>a</ifm|think>b", format!("{DIM}a{PLAIN}b")),
            ("a < b <thin x", "a < b <thin x".to_string()),
        ] {
            for cut in 1..reply.len() {
                if !reply.is_char_boundary(cut) {
                    continue;
                }
                let mut view = ReplyView::new(true);
                let mut shown = view.push(&reply[..cut]);
                shown += &view.push(&reply[cut..]);
                shown += &view.finish();
                assert_eq!(shown, want, "cut at {cut}");
            }
            // Not a terminal: the text as it is.
            let mut plain = ReplyView::new(false);
            assert_eq!(plain.push(reply) + &plain.finish(), reply);
        }
        // K2-Horizon: the prompt opened the block, so the reply is dimmed from its start.
        let (mut view, start) = ReplyView::new(true).in_reasoning();
        let shown = start.to_string() + &view.push("Hm.</ifm|think>Paris.") + &view.finish();
        assert_eq!(shown, format!("{DIM}Hm.{PLAIN}Paris."));
    }
}
