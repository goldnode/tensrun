//! # What answers: a model here, or a server
//!
//! `run` (and `chat --api`) put a chat request to a [`Target`] and get the reply's pieces back as they are made:
//! from a model loaded in this process, through the same engine a `tensrun serve` answers with (so the reply is
//! the same either way), or from a server over the OpenAI-compatible API.
//!
//! ```text
//!   ChatRequest --> Target::Local  --> tensserve::Engine --> tenslib (this process)
//!               --> Target::Remote --> tensapi::client::Client --HTTP--> any OpenAI-compatible server
//! ```

use serde_json::Value;
use tensapi::chat::{ChatMessage, ChatRequest, ToolCall};
use tensapi::client::Client;
use tensapi::common::{FinishReason, Sampling, Usage};
use tensserve::Backend;
use tensserve::backend::Piece;

use crate::cli::SessionArgs;

/// Which part of a reply a piece of text belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// The reasoning before the answer.
    Reasoning,
    /// The answer.
    Answer,
}

/// Where a chat request is answered.
pub enum Target {
    /// A model loaded in this process (boxed: an engine is much larger than a client).
    Local(Box<tensserve::Engine>),
    /// A server.
    Remote(Client),
}

/// A request's whole answer.
#[derive(Debug, Default)]
pub struct Outcome {
    /// The reasoning, apart from the answer.
    pub reasoning: String,
    /// The answer.
    pub content: String,
    /// The tool calls the model made, for a request that gave it tools.
    pub tool_calls: Vec<ToolCall>,
    /// Why it ended, when the target said.
    pub finish_reason: Option<FinishReason>,
    /// Token counts, when the target gave them.
    pub usage: Option<Usage>,
    /// Times and speeds as local servers give them (`timings`); `Null` when the target gave none.
    // llama.cpp's server's `timings` object.
    pub timings: Value,
}

/// The client for the server at `url`, with its key: `api_key` (`--api-key`), else TENSRUN_API_KEY, else
/// OPENAI_API_KEY when the server is OpenAI's own (`https://api.openai.com`). That key is OpenAI's, so it goes to
/// OpenAI alone, never to another server, which could keep it.
pub fn client(url: &str, api_key: Option<&str>) -> Client {
    let env = |name: &str| std::env::var(name).ok().filter(|k| !k.is_empty());
    let from_env = || env("TENSRUN_API_KEY").or_else(|| if is_openai(url) { env("OPENAI_API_KEY") } else { None });
    let client = Client::new(url);
    match api_key.map(str::to_string).or_else(from_env) {
        Some(key) => client.api_key(&key),
        None => client,
    }
}

/// Whether `url` is OpenAI's own API: https, and the host `api.openai.com` (any case; a port of 443 or none).
fn is_openai(url: &str) -> bool {
    let Some(rest) = url.get(..8).filter(|scheme| scheme.eq_ignore_ascii_case("https://")).map(|_| &url[8..]) else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    // A user name in the address (`user@host`) would make the host what follows the `@`: such an address is not
    // OpenAI's.
    if authority.contains('@') {
        return false;
    }
    let host = authority.strip_suffix(":443").unwrap_or(authority);
    host.eq_ignore_ascii_case("api.openai.com")
}

/// The sampling options given on the command line, as a request's fields. Options left out are left out: the
/// target's defaults apply (the model file's, for a model here or behind a tensrun server). `--top-n-sigma` and
/// `--dynatemp-range` have no field in the API: they reach a model loaded here through its session's settings,
/// and a server not at all.
pub fn sampling(args: &SessionArgs) -> Sampling {
    let f = |value: Option<f32>| value.map(f64::from);
    Sampling {
        temperature: f(args.temp),
        top_p: f(args.top_p),
        seed: args.seed.map(|seed| seed as i64),
        top_k: args.top_k,
        min_p: f(args.min_p),
        typical_p: f(args.typical_p),
        repeat_penalty: f(args.repeat_penalty),
        repeat_last_n: args.repeat_last_n,
        mirostat: args.mirostat,
        mirostat_tau: f(args.mirostat_tau),
        mirostat_eta: f(args.mirostat_eta),
        ..Sampling::default()
    }
}

/// A chat request for `model` to answer `messages`, with the command line's sampling options and limit.
pub fn request(model: &str, messages: Vec<ChatMessage>, args: &SessionArgs, max_tokens: Option<usize>) -> ChatRequest {
    let mut request = ChatRequest::new(model, messages);
    request.sampling = sampling(args);
    request.max_tokens = max_tokens.and_then(|n| i64::try_from(n).ok());
    request
}

impl Target {
    /// What the target says of itself, as a tensrun server does (`/tensrun/v1/info`): the model, where it runs,
    /// its memory. `None` from a server that is not tensrun's.
    pub fn info(&self) -> Option<Value> {
        match self {
            Target::Local(engine) => Some(engine.info()),
            Target::Remote(client) => client.get("/tensrun/v1/info").ok(),
        }
    }

    /// Answers `request`, calling `event` with each piece of the reply as it is made and the part it belongs to;
    /// `event` returns false to stop the generation (what was made so far is the outcome).
    ///
    /// # Errors
    ///
    /// A message for the user: the request refused, the server not reached, the generation failed.
    pub fn chat(&self, request: &ChatRequest, event: &mut dyn FnMut(Part, &str) -> bool) -> Result<Outcome, String> {
        match self {
            Target::Local(engine) => {
                // The calls of a reply are given whole at its end, not as they come.
                let mut pieces = |piece: Piece| match piece {
                    Piece::Reasoning(text) => event(Part::Reasoning, text),
                    Piece::Answer(text) => event(Part::Answer, text),
                    // Tool calls, and any piece a later tensserve adds: not shown as they come.
                    _ => true,
                };
                let reply = engine.chat(request, &mut pieces).map_err(|failure| failure.error.message.clone())?;
                Ok(Outcome {
                    reasoning: reply.reasoning,
                    content: reply.content,
                    tool_calls: reply.tool_calls,
                    finish_reason: reply.finish_reason,
                    usage: Some(reply.usage),
                    timings: reply.timings,
                })
            }
            Target::Remote(client) => {
                let mut outcome = Outcome::default();
                for chunk in client.chat_stream(request).map_err(|e| e.to_string())? {
                    let chunk = chunk.map_err(|e| e.to_string())?;
                    let mut go_on = true;
                    if !chunk.reasoning().is_empty() {
                        outcome.reasoning.push_str(chunk.reasoning());
                        go_on = event(Part::Reasoning, chunk.reasoning());
                    }
                    if !chunk.text().is_empty() {
                        outcome.content.push_str(chunk.text());
                        go_on = event(Part::Answer, chunk.text()) && go_on;
                    }
                    // A call's pieces: it opens with its id and name, and its arguments follow.
                    for piece in chunk.choices.iter().filter_map(|choice| choice.delta.tool_calls.as_ref()).flatten() {
                        let index = piece.index as usize;
                        if index == outcome.tool_calls.len() {
                            outcome.tool_calls.push(ToolCall::new(piece.id.clone().unwrap_or_default(), "", ""));
                        }
                        let (Some(call), Some(function)) = (outcome.tool_calls.get_mut(index), &piece.function) else {
                            continue;
                        };
                        if let Some(name) = &function.name {
                            call.function.name.push_str(name);
                        }
                        if let (Value::String(arguments), Some(more)) =
                            (&mut call.function.arguments, &function.arguments)
                        {
                            arguments.push_str(more);
                        }
                    }
                    outcome.finish_reason = chunk.finish_reason().or(outcome.finish_reason);
                    if let Some(timings) = chunk.other.get("timings") {
                        outcome.timings = timings.clone();
                    }
                    if let Some(counts) = chunk.counts() {
                        outcome.usage = Some(counts.clone());
                    }
                    if !go_on {
                        // Leaving the stream closes the connection: the server stops generating.
                        break;
                    }
                }
                Ok(outcome)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_openai;

    #[test]
    fn openais_key_goes_to_openai_alone() {
        for url in [
            "https://api.openai.com/v1",
            "https://API.OpenAI.com/v1/",
            "https://api.openai.com:443/v1",
            "https://api.openai.com",
        ] {
            assert!(is_openai(url), "{url}");
        }
        for url in [
            "http://api.openai.com/v1",
            "https://api.openai.com.example.net/v1",
            "https://example.net/api.openai.com/v1",
            "https://api.openai.com@example.net/v1",
            "https://api.openai.com:8443/v1",
            "http://127.0.0.1:8080/v1",
            "unix:/tmp/socket",
            "https:/",
        ] {
            assert!(!is_openai(url), "{url}");
        }
    }
}
