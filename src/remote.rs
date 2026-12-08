//! # `tensrun chat` with a server: `--api` and `--keep`
//!
//! The same chat at the terminal, with the model somewhere else: behind any OpenAI-compatible server (`--api`),
//! or in a background tensrun server that keeps it loaded (`--keep`, keep.rs). The conversation is kept here and
//! sent whole with each message, as the API works; the server's cache makes the next turn cost only what is new.
//!
//! ```text
//!   prompt --user line--> messages + line --ChatRequest--> Target --pieces--> stdout
//!                         (the reply is added to the messages when it has ended)
//! ```
//!
//! What a server says of itself (`/model`, `/memory`) comes from tensrun's own `/tensrun/v1/info`; another
//! server has no such answer, and the commands say so.

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::target::Part;
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use serde_json::Value;
use tensapi::chat::ChatMessage;

use crate::cli::SessionArgs;
use crate::style::{self, DIM, PLAIN, Stream};
use crate::target::{self, Target};

const HELP: &str = "\
Commands:
  /help              show this help
  /exit, /quit       leave (Ctrl-D does the same); a model kept loaded stays for its time
  /reset             start a new conversation (keeps the system prompt)
  /system [text]     set the system prompt, or remove it with no text; starts a new conversation
  /model             show what the server says of its model: where it runs, its context
  /memory            show where the server's memory goes
  /image <file>      show the model a picture (PNG or JPEG) with your next message, if the server's model takes them
  /save <file>       save the conversation as JSON (its text; pictures are not saved)
  /load <file>       load a conversation saved with /save
Ctrl-C stops a reply; at the prompt it clears the line.";

/// A conversation as `/save` writes it and `/load` reads it: the format of the chat without a server (repl.rs).
#[derive(serde::Serialize, serde::Deserialize)]
struct SavedMessage {
    role: String,
    content: String,
}

/// Runs the chat against `target`, naming `model` to it, with `args`' sampling options in each request.
///
/// # Errors
///
/// Only for failures of the terminal itself; a request that fails is printed and the loop continues.
pub fn run(
    target: &Target,
    model: &str,
    args: &SessionArgs,
    system: Option<&str>,
    max_tokens: Option<usize>,
) -> Result<(), String> {
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let cancel = Arc::clone(&cancel);
        // Only reached while a reply comes: at the prompt, rustyline reads Ctrl-C as a key press.
        ctrlc::set_handler(move || cancel.store(true, Ordering::Relaxed))
            .map_err(|e| format!("cannot install the Ctrl-C handler: {e}"))?;
    }
    let mut editor = DefaultEditor::new().map_err(|e| format!("cannot open the terminal: {e}"))?;
    let quiet = crate::logging::quiet();
    if !quiet {
        println!("{}", style::paint(Stream::Stdout, DIM, "Type a message and press Enter. /help lists commands."));
    }
    let mut system = system.map(str::to_string);
    let mut messages: Vec<ChatMessage> = Vec::new();
    // Pictures to show with the next message (`/image`).
    let mut to_show: Vec<std::path::PathBuf> = Vec::new();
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
            let (name, argument) = command.split_once(char::is_whitespace).unwrap_or((command, ""));
            let argument = argument.trim();
            match name {
                "help" | "?" => println!("{HELP}"),
                "exit" | "quit" | "q" => break,
                "reset" => {
                    messages.clear();
                    to_show.clear();
                    println!("New conversation.");
                }
                "image" => match std::fs::metadata(argument) {
                    Ok(file) if file.is_file() => {
                        to_show.push(std::path::PathBuf::from(argument));
                        println!("Your next message shows {argument}.");
                    }
                    Ok(_) => eprintln!("{} {argument}: not a file", style::error("error:")),
                    Err(e) => eprintln!("{} {argument}: {e}", style::error("error:")),
                },
                "system" => {
                    system = (!argument.is_empty()).then(|| argument.to_string());
                    messages.clear();
                    println!("{}", if argument.is_empty() { "System prompt removed." } else { "System prompt set." });
                }
                "model" | "memory" => match target.info() {
                    Some(info) => {
                        print!("{}", if name == "model" { model_report(model, &info) } else { memory_report(&info) })
                    }
                    None => println!("This server does not say (it is not a tensrun server)."),
                },
                "save" => match save(&messages, argument) {
                    Ok(()) => println!("Saved to {argument}."),
                    Err(e) => eprintln!("{} {e}", style::error("error:")),
                },
                "load" => match load(argument) {
                    Ok(loaded) => {
                        println!("Loaded {} messages from {argument}.", loaded.len());
                        messages = loaded;
                    }
                    Err(e) => eprintln!("{} {e}", style::error("error:")),
                },
                other => eprintln!("unknown command /{other}; /help lists commands"),
            }
            continue;
        }

        cancel.store(false, Ordering::Relaxed);
        let mut conversation: Vec<ChatMessage> = system.iter().map(ChatMessage::system).collect();
        conversation.extend(messages.iter().cloned());
        // The message as it is sent and kept: with the pictures waiting for it, where there are any.
        let asked = match to_show.is_empty() {
            true => ChatMessage::user(text),
            false => match crate::run::pictured(&to_show, text.to_string()) {
                Ok(message) => message,
                Err(e) => {
                    eprintln!("{} {e}", style::error("error:"));
                    to_show.clear();
                    continue;
                }
            },
        };
        conversation.push(asked.clone());
        let request = target::request(model, conversation, args, max_tokens);
        let mut stdout = std::io::stdout();
        // The reasoning dimmed where there is colour; without colour, between the markers a model would write.
        let styled = style::on(Stream::Stdout);
        let mut reasoning = false;
        let result = target.chat(&request, &mut |part, piece| {
            let now_reasoning = part == Part::Reasoning;
            if now_reasoning != reasoning {
                let mark = match (now_reasoning, styled) {
                    (true, true) => DIM,
                    (false, true) => PLAIN,
                    (true, false) => "<think>\n",
                    (false, false) => "\n</think>\n\n",
                };
                let _ = stdout.write_all(mark.as_bytes());
                reasoning = now_reasoning;
            }
            let _ = stdout.write_all(piece.as_bytes());
            let _ = stdout.flush();
            !cancel.load(Ordering::Relaxed)
        });
        if reasoning && styled {
            let _ = stdout.write_all(PLAIN.as_bytes());
        }
        println!();
        match result {
            Ok(outcome) => {
                messages.push(asked);
                to_show.clear();
                let mut reply = ChatMessage::assistant(outcome.content.clone());
                reply.reasoning_content = (!outcome.reasoning.is_empty()).then(|| outcome.reasoning.clone());
                messages.push(reply);
                if quiet {
                    continue;
                }
                if cancel.load(Ordering::Relaxed) {
                    eprintln!("{}", style::paint(Stream::Stderr, style::WARNING, "[stopped]"));
                }
                if let Some(line) = stats_line(&outcome) {
                    eprintln!("{}", style::dim(&line));
                }
            }
            Err(e) => eprintln!("{} {e}", style::error("error:")),
        }
    }
    Ok(())
}

/// The line after a reply: the tokens and speeds the server gave, as far as it gave them.
fn stats_line(outcome: &target::Outcome) -> Option<String> {
    let usage = outcome.usage.as_ref()?;
    let cached = usage.prompt_tokens_details.as_ref().map_or(0, |d| d.cached_tokens);
    let speed =
        |key: &str| outcome.timings.get(key).and_then(Value::as_f64).map_or(String::new(), |s| format!(" {s:.1}/s"));
    Some(format!(
        "[{} prompt tokens, {cached} from the cache{}, {} generated{}]",
        usage.prompt_tokens,
        speed("prompt_per_second"),
        usage.completion_tokens,
        speed("predicted_per_second")
    ))
}

fn gib(value: &Value) -> String {
    format!("{:.1} GiB", value.as_u64().unwrap_or(0) as f64 / (1u64 << 30) as f64)
}

/// What `/model` prints: the server's account of its model (`/tensrun/v1/info`).
fn model_report(asked: &str, info: &Value) -> String {
    use std::fmt::Write as _;
    let text = |key: &str| info[key].as_str().unwrap_or("?").to_string();
    let mut out = String::new();
    let _ = writeln!(out, "model:         {} (asked for as {asked:?})", text("model"));
    let _ = writeln!(
        out,
        "architecture:  {}: {} layers, width {}, vocabulary {}",
        text("architecture"),
        info["layers"],
        info["width"],
        info["vocabulary"]
    );
    let _ = writeln!(
        out,
        "context:       {} tokens ({} used); trained for {}",
        info["context"], info["context_used"], info["context_trained"]
    );
    let _ = writeln!(out, "runs on:       {}, {} mode", text("device"), text("mode"));
    let server = &info["server"];
    if let Some(exit) = server["idle_exit_seconds"].as_f64() {
        let _ = writeln!(out, "kept loaded:   until idle for {:.0} s; {} requests answered", exit, server["requests"]);
    }
    for warning in info["warnings"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        let _ = writeln!(out, "warning:       {warning}");
    }
    out
}

/// What `/memory` prints: the server's account of its memory.
fn memory_report(info: &Value) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let memory = &info["memory"];
    let model = &memory["model"];
    let place = |on_gpu: &Value| if on_gpu == true { "GPU memory" } else { "CPU memory" };
    // Each memory that holds some of the weights; the copies made for a prompt only where there are any.
    let size = |key: &str| model[key].as_u64().unwrap_or(0);
    let mut weights = Vec::new();
    if size("weights_gpu") > 0 {
        weights.push(format!("{} in GPU memory", gib(&model["weights_gpu"])));
    }
    if size("weights_cpu") > 0 || weights.is_empty() {
        let streamed = match size("weights_streamed") {
            0 => String::new(),
            _ => format!(" ({} of it copied to the GPU for each prompt)", gib(&model["weights_streamed"])),
        };
        weights.push(format!("{} in CPU memory{streamed}", gib(&model["weights_cpu"])));
    }
    let _ = writeln!(out, "model weights: {}", weights.join(", "));
    let _ = writeln!(
        out,
        "KV cache:      {} in {} for {} tokens ({} used)",
        gib(&model["cache"]),
        place(&model["cache_on_gpu"]),
        info["context"],
        info["context_used"]
    );
    let draft = &memory["draft"];
    if !draft.is_null() {
        let weights = draft["weights_gpu"].as_u64().unwrap_or(0) + draft["weights_cpu"].as_u64().unwrap_or(0);
        let _ = writeln!(
            out,
            "draft model:   {} of weights, {} of cache",
            gib(&Value::from(weights)),
            gib(&draft["cache"])
        );
    }
    let gpu = &memory["gpu"];
    if !gpu.is_null() {
        let used = ["lasting", "held", "pools"].iter().map(|k| gpu[*k].as_u64().unwrap_or(0)).sum::<u64>();
        let _ = writeln!(
            out,
            "{} ({}): the server uses {}; {} of its {} free, to every program",
            gpu["device"].as_str().unwrap_or("GPU"),
            gpu["name"].as_str().unwrap_or("?"),
            gib(&Value::from(used)),
            gib(&gpu["free"]),
            gib(&gpu["total"])
        );
    }
    out
}

fn save(messages: &[ChatMessage], path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("give a file name: /save chat.json".into());
    }
    let saved: Vec<SavedMessage> =
        messages.iter().map(|m| SavedMessage { role: m.role.clone(), content: m.text() }).collect();
    let json = serde_json::to_string_pretty(&saved).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| format!("{path}: {e}"))
}

fn load(path: &str) -> Result<Vec<ChatMessage>, String> {
    if path.is_empty() {
        return Err("give a file name: /load chat.json".into());
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let saved: Vec<SavedMessage> = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    Ok(saved.into_iter().map(|m| ChatMessage::new(&m.role, m.content)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensapi::common::Usage;

    #[test]
    fn the_stats_line_says_what_the_server_gave() {
        let mut outcome = target::Outcome::default();
        assert_eq!(stats_line(&outcome), None);
        outcome.usage = Some(Usage::new(40, 30, 12));
        assert_eq!(stats_line(&outcome).unwrap(), "[40 prompt tokens, 30 from the cache, 12 generated]");
        outcome.timings = serde_json::json!({"prompt_per_second": 2000.0, "predicted_per_second": 71.25});
        assert_eq!(
            stats_line(&outcome).unwrap(),
            "[40 prompt tokens, 30 from the cache 2000.0/s, 12 generated 71.2/s]"
        );
    }

    #[test]
    fn a_servers_account_is_shown() {
        let info = serde_json::json!({
            "model": "qwen3", "architecture": "qwen3", "layers": 28, "width": 1024, "vocabulary": 151936,
            "context": 8192, "context_used": 21, "context_trained": 40960, "device": "cuda:0 (RTX)", "mode": "exact",
            "warnings": ["a warning"], "server": {"idle_exit_seconds": 600.0, "requests": 3},
            "memory": {"model": {"weights_gpu": 1073741824u64, "weights_cpu": 0, "weights_streamed": 0, "cache": 536870912, "cache_on_gpu": true},
                       "draft": null, "gpu": {"device": "cuda:0", "name": "RTX", "lasting": 1610612736u64, "held": 0, "pools": 0, "total": 17179869184u64, "free": 8589934592u64}}
        });
        let model = model_report("q", &info);
        assert!(
            model.contains("qwen3 (asked for as \"q\")") && model.contains("8192 tokens (21 used); trained for 40960"),
            "{model}"
        );
        assert!(
            model.contains("until idle for 600 s; 3 requests") && model.contains("warning:       a warning"),
            "{model}"
        );
        let memory = memory_report(&info);
        assert!(
            memory.contains("model weights: 1.0 GiB in GPU memory\n")
                && memory.contains("0.5 GiB in GPU memory for 8192"),
            "{memory}"
        );
        assert!(memory.contains("the server uses 1.5 GiB; 8.0 GiB of its 16.0 GiB free"), "{memory}");
    }
}
