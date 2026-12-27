//! # `tensrun run`: one prompt, one reply
//!
//! For scripts: the prompt comes from the command line or from standard input, the reply's answer goes to
//! standard output, and nothing else is written there. Loading lines and the speed line are shown only with -v;
//! warnings and errors go to standard error as always; the model's reasoning is left out unless `--reasoning` asks
//! for it (on standard error).
//!
//! ```text
//!   tensrun run -m qwen3 "Name three colours."
//!   git diff | tensrun run -m qwen3 --system "Write a commit message for this diff."
//!   tensrun run -m qwen3 --json-schema person.json "Describe Ada, 36."     the answer is JSON that fits the schema
//!   tensrun run -m qwen3 --grammar 'root ::= "yes" | "no"' "Is water wet?"  the reply is one of the grammar's strings
//!   tensrun run --api http://127.0.0.1:8080/v1 "Hi"        a server answers; no model is loaded here
//!   tensrun run --keep 10m -m qwen3 "Hi"                   the model stays loaded for the next run (keep.rs)
//! ```

use std::io::{Read, Write};

use crate::target::Part;
use tensapi::chat::{ChatMessage, ChatRequest, ToolCall};
use tensapi::common::FinishReason;

use crate::cli::RunArgs;
use crate::target::{self, Target};
use crate::{open, style};

/// The model's name for a server and for an engine's model list: the name as given, or a path's last part
/// without `.gguf`.
pub fn model_id(given: &str) -> String {
    let path = std::path::Path::new(given);
    if !path.exists() {
        return given.to_string();
    }
    let name = path.file_name().map_or(given.to_string(), |n| n.to_string_lossy().into_owned());
    name.strip_suffix(".gguf").unwrap_or(&name).to_string()
}

/// What was given on the command line itself (`inline` says whether it was), or the text of the file it names.
fn text_or_file(given: &str, inline: bool, what: &str) -> Result<String, String> {
    if inline {
        return Ok(given.to_string());
    }
    std::fs::read_to_string(given).map_err(|e| format!("{what} {given}: {e}"))
}

/// Puts what the reply is held to into `request`: `--json-schema` as OpenAI's `response_format` (so that any
/// server of that API takes it), `--grammar` as the `grammar` field that tensrun's server and other local servers
/// read.
fn held(args: &RunArgs, request: &mut ChatRequest) -> Result<(), String> {
    if let Some(given) = &args.json_schema {
        let text = text_or_file(given, given.trim_start().starts_with('{'), "the JSON schema")?;
        let schema: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("the JSON schema is not JSON: {e}"))?;
        let format = match &schema {
            serde_json::Value::Object(members) if members.is_empty() => serde_json::json!({"type": "json_object"}),
            _ => serde_json::json!({"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}),
        };
        request.other.insert("response_format".to_string(), format);
    }
    if let Some(given) = &args.grammar {
        let grammar = text_or_file(given, given.contains("::="), "the grammar")?;
        request.other.insert("grammar".to_string(), grammar.into());
    }
    if let Some(given) = &args.tools {
        let text = text_or_file(given, given.trim_start().starts_with(['{', '[']), "the tools")?;
        let tools: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("the tools are not JSON: {e}"))?;
        // One tool or a list; a function given bare (its name and parameters) is wrapped as the API has it.
        let list = match tools {
            serde_json::Value::Array(list) => list,
            one => vec![one],
        };
        let wrap = |tool: serde_json::Value| match tool.get("function") {
            Some(_) => tool,
            None => serde_json::json!({"type": "function", "function": tool}),
        };
        request.other.insert("tools".to_string(), list.into_iter().map(wrap).collect::<Vec<_>>().into());
        if let Some(choice) = &args.tool_choice {
            let choice = match choice.as_str() {
                "auto" | "required" | "none" => serde_json::json!(choice),
                name => serde_json::json!({"type": "function", "function": {"name": name}}),
            };
            request.other.insert("tool_choice".to_string(), choice);
        }
    }
    Ok(())
}

/// What to say when a picture is given and the model at `path` has no projector at hand.
pub fn no_projector(path: &std::path::Path) -> String {
    format!(
        "a picture needs the model's projector file (its vision tower), and none that fits was found beside {}: \
         give it with --mmproj (it is published with the model, named mmproj-...gguf)",
        path.display()
    )
}

/// A user message of pictures and then text: each picture's file as an image part, in a `data:` URL, the way a
/// request to any OpenAI-compatible server carries one.
pub fn pictured(files: &[std::path::PathBuf], prompt: String) -> Result<ChatMessage, String> {
    use tensapi::chat::{Content, ContentPart, ImageUrl, KnownPart};
    let mut parts = Vec::new();
    for file in files {
        let bytes = std::fs::read(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let kind = match bytes.as_slice() {
            [0x89, b'P', b'N', b'G', ..] => "png",
            [0xff, 0xd8, ..] => "jpeg",
            _ => return Err(format!("{}: not a PNG or JPEG image", file.display())),
        };
        let image_url =
            ImageUrl { url: format!("data:image/{kind};base64,{}", base64(&bytes)), other: Default::default() };
        parts.push(ContentPart::Known(KnownPart::ImageUrl { image_url, other: Default::default() }));
    }
    parts.push(ContentPart::of_text(prompt));
    Ok(ChatMessage { content: Some(Content::Parts(parts)), ..ChatMessage::user("") })
}

/// Bytes as base64 (the standard alphabet, padded).
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let bits = group.iter().fold(0u32, |bits, &byte| bits << 8 | u32::from(byte)) << (8 * (3 - group.len()));
        for i in 0..4 {
            match i <= group.len() {
                true => out.push(ALPHABET[(bits >> (18 - 6 * i) & 63) as usize] as char),
                false => out.push('='),
            }
        }
    }
    out
}

/// A tool call as a line of JSON: its function's name and its arguments, as a JSON value where they are JSON.
fn call_line(call: &ToolCall) -> String {
    let arguments = match &call.function.arguments {
        serde_json::Value::String(text) => serde_json::from_str(text).unwrap_or_else(|_| serde_json::json!(text)),
        other => other.clone(),
    };
    serde_json::json!({"name": call.function.name, "arguments": arguments}).to_string()
}

/// Runs `tensrun run`.
///
/// # Errors
///
/// A message for the user: no prompt, no model, a model that cannot be opened, a server that cannot be reached, a
/// request that fails.
pub fn run(args: &RunArgs, verbose: bool) -> Result<(), String> {
    let prompt = if args.prompt.is_empty() {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text).map_err(|e| format!("standard input: {e}"))?;
        text.trim_end_matches(['\n', '\r']).to_string()
    } else {
        args.prompt.join(" ")
    };
    if prompt.trim().is_empty() {
        return Err("no prompt: give one after the options, or on standard input".to_string());
    }
    let (target, model) = match (&args.api.api, &args.api.keep) {
        (Some(url), _) => (
            Target::Remote(target::client(url, args.api.api_key.as_deref())),
            args.session.model.clone().unwrap_or_default(),
        ),
        // A background server holds the model, started now if none does.
        (None, Some(keep)) => {
            let name = args.session.model.as_deref().ok_or("no model given: name one with -m")?;
            let keep = crate::serve::parse_duration(keep)?;
            let (client, model) = crate::keep::connect(name, &args.session, keep, verbose)?;
            (Target::Remote(client), model)
        }
        (None, None) => {
            let name =
                args.session.model.as_deref().ok_or("no model given: name one with -m (or a server with --api)")?;
            let opener = open::Opener::new(&args.session)?;
            let (mut session, about) = opener.open(name, None, verbose)?;
            // A picture and no --mmproj: the model's own projector, where one is at hand.
            if !args.image.is_empty() && !crate::models::attach_projector(&mut session, &about.path, &[], true)? {
                return Err(no_projector(&about.path));
            }
            let id = model_id(&about.given);
            (Target::Local(Box::new(tensserve::Engine::new(session, &id))), id)
        }
    };
    let mut messages: Vec<ChatMessage> = args.system.iter().map(ChatMessage::system).collect();
    messages.push(match args.image.is_empty() {
        true => ChatMessage::user(prompt),
        false => pictured(&args.image, prompt)?,
    });
    let mut request = target::request(&model, messages, &args.session, args.max_tokens);
    held(args, &mut request)?;

    let mut stdout = std::io::stdout().lock();
    let mut last = '\n';
    let mut reasoned = false;
    let outcome = target.chat(&request, &mut |part, text| {
        match part {
            Part::Answer => {
                if reasoned {
                    // The reasoning shown on standard error ends before the answer begins.
                    eprintln!();
                    reasoned = false;
                }
                last = text.chars().last().unwrap_or(last);
                let _ = stdout.write_all(text.as_bytes());
                let _ = stdout.flush();
            }
            Part::Reasoning if args.reasoning => {
                reasoned = true;
                eprint!("{}", style::dim(text));
            }
            Part::Reasoning => {}
        }
        true
    })?;
    // An answer of no text (a reply that only calls tools) is no line.
    if last != '\n' && !(outcome.content.is_empty() && !outcome.tool_calls.is_empty()) {
        let _ = stdout.write_all(b"\n");
    }
    for call in &outcome.tool_calls {
        let _ = writeln!(stdout, "{}", call_line(call));
    }
    let _ = stdout.flush();
    if let Some(note) = cut_short(&outcome, args.reasoning) {
        eprintln!("{}", style::wrap(&note, "", style::width(style::Stream::Stderr)));
    }
    if verbose && let Some(usage) = &outcome.usage {
        let cached = usage.prompt_tokens_details.as_ref().map_or(0, |d| d.cached_tokens);
        let speed = outcome.timings.get("predicted_per_second").and_then(serde_json::Value::as_f64);
        let speed = speed.map_or(String::new(), |s| format!(" {s:.1}/s"));
        // A drafter's proposals, as the chat shows them (llama.cpp's timings: draft_n, draft_n_accepted).
        let count = |key: &str| outcome.timings.get(key).and_then(serde_json::Value::as_u64).unwrap_or(0);
        let drafted = match (count("draft_n"), count("draft_n_accepted")) {
            (0, _) => String::new(),
            (proposed, kept) => format!(", {kept} of {proposed} drafted kept"),
        };
        let line = format!(
            "[{} prompt tokens ({cached} cached), {} generated{speed}{drafted}]",
            usage.prompt_tokens, usage.completion_tokens
        );
        eprintln!("{}", style::dim(&line));
    }
    Ok(())
}

/// What to say of a reply that ended at its limit before the model had answered, which would otherwise be no output at all.
fn cut_short(outcome: &target::Outcome, reasoning_shown: bool) -> Option<String> {
    let cut = outcome.finish_reason == Some(FinishReason::Length);
    if !cut || !outcome.content.trim().is_empty() || !outcome.tool_calls.is_empty() {
        return None;
    }
    let tokens = outcome.usage.as_ref().map_or(String::new(), |u| format!(" after {} tokens", u.completion_tokens));
    let mut note = match outcome.reasoning.is_empty() {
        true => format!("The reply was cut off{tokens}, before any answer."),
        false => format!("The reply was cut off{tokens}, while the model was still thinking, so there is no answer."),
    };
    note.push_str(" A larger --max-tokens (or --ctx) leaves room for one");
    note.push_str(if outcome.reasoning.is_empty() || reasoning_shown {
        "."
    } else {
        ", and --reasoning shows the thinking."
    });
    Some(note)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reply that ends at its limit inside the thinking says so; one with any answer, or that ended by itself, does not.
    #[test]
    fn a_reply_cut_off_before_its_answer_says_so() {
        let outcome = |reasoning: &str, content: &str, finish| target::Outcome {
            reasoning: reasoning.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            finish_reason: Some(finish),
            usage: None,
            timings: serde_json::Value::Null,
        };
        let thinking = cut_short(&outcome("Let me see", "", FinishReason::Length), false).unwrap();
        assert!(thinking.contains("still thinking") && thinking.contains("--max-tokens"), "{thinking}");
        assert!(thinking.contains("--reasoning"), "{thinking}");
        assert!(!cut_short(&outcome("Let me see", "", FinishReason::Length), true).unwrap().contains("--reasoning"));
        assert!(!cut_short(&outcome("", "", FinishReason::Length), false).unwrap().contains("thinking"));
        assert!(cut_short(&outcome("Let me see", "Hel", FinishReason::Length), false).is_none());
        assert!(cut_short(&outcome("", "", FinishReason::Stop), false).is_none());
    }

    /// A picture goes to a server as base64 in a `data:` URL, before the prompt.
    #[test]
    fn a_picture_is_sent_as_a_data_url() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"h"), "aA==");
        assert_eq!(base64(b"hi"), "aGk=");
        assert_eq!(base64(b"hi!"), "aGkh");
        assert_eq!(base64(&[0xfb, 0xff, 0xfe, 0x00]), "+//+AA==");
        let file = std::env::temp_dir().join(format!("tensrun-picture-{}.png", std::process::id()));
        std::fs::write(&file, [0x89, b'P', b'N', b'G', 1, 2]).unwrap();
        let message = pictured(std::slice::from_ref(&file), "What is this?".to_string()).unwrap();
        let _ = std::fs::remove_file(&file);
        let sent = serde_json::to_value(&message).unwrap();
        assert_eq!(sent["content"][0]["image_url"]["url"], "data:image/png;base64,iVBORwEC");
        assert_eq!(sent["content"][1], serde_json::json!({"type": "text", "text": "What is this?"}));
        assert!(pictured(&["/nonexistent/picture.png".into()], String::new()).is_err());
    }
}
