//! # `tensrun embed`: the embeddings of texts
//!
//! Each text, or each line of standard input, becomes one line of JSON on standard output: the vector as an array
//! of numbers. Loading lines and warnings stay on standard error. For retrieval scripts, with a model made for
//! embeddings (Qwen3-Embedding: its file says how it pools, `{arch}.pooling_type`).
//!
//! ```text
//!   tensrun embed -m Qwen3-Embedding-0.6B "The capital of France is Paris." "Berlin is in Germany."
//!   cat sentences.txt | tensrun embed -m Qwen3-Embedding-0.6B --dimensions 256
//!   tensrun embed --api http://127.0.0.1:8080/v1 "Hi"       a server answers (it was started with --embeddings)
//! ```

use std::io::Read;

use tensapi::embeddings::{EmbeddingInput, EmbeddingRequest, EmbeddingResponse};
use tenslib::embedding::{Embedder, Pooling};

use crate::cli::EmbedArgs;
use crate::{open, run, target};

/// Runs `tensrun embed`.
///
/// # Errors
///
/// A message for the user: no text, no model, a model that cannot be opened or does not make embeddings, a server
/// that cannot be reached, a request that fails.
pub fn embed(args: &EmbedArgs, verbose: bool) -> Result<(), String> {
    let texts: Vec<String> = if args.text.is_empty() {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text).map_err(|e| format!("standard input: {e}"))?;
        text.lines().filter(|line| !line.trim().is_empty()).map(str::to_string).collect()
    } else {
        args.text.clone()
    };
    if texts.is_empty() {
        return Err("nothing to embed: give texts after the options, or one on each line of standard input".into());
    }
    let mut request = EmbeddingRequest::new(args.model.model.as_deref().unwrap_or(""), EmbeddingInput::Texts(texts));
    request.dimensions = args.dimensions;
    request.embd_normalize = args.normalize;
    let answer: EmbeddingResponse = match &args.api.api {
        Some(url) => {
            target::client(url, args.api.api_key.as_deref()).embeddings(&request).map_err(|e| e.to_string())?
        }
        None => {
            let name =
                args.model.model.as_deref().ok_or("no model given: name one with -m (or a server with --api)")?;
            let opener = open::Opener::new(&args.model.session())?.for_kinds(crate::models::EMBED_KINDS);
            // The name is resolved once, so that a person asked to choose among models is asked once.
            let resolved = opener.resolve(name)?;
            // A BERT model is an encoder; any other model is a session, which must pool its hidden states.
            let pooling = args.pooling.as_deref().and_then(Pooling::from_name);
            match opener.open_encoder(name, Some(resolved.clone()))? {
                Some((mut encoder, about)) => {
                    pooling.into_iter().for_each(|p| encoder.set_pooling(p));
                    tensserve::embedder::answer(&mut encoder, &run::model_id(&about.given), &request)
                }
                None => {
                    let (mut session, about) = opener.open(name, Some(resolved), verbose)?;
                    pooling.into_iter().for_each(|p| session.set_pooling(p));
                    tensserve::embedder::answer(&mut session, &run::model_id(&about.given), &request)
                }
            }
            .map_err(|f| match f.error.message.contains("Pooling type 'none'") {
                // A model file that does not say how it pools (a plain BERT): the way to say it.
                true => format!("{} (--pooling mean, cls or last says how)", f.error.message),
                false => f.error.message,
            })?
        }
    };
    for item in answer.data {
        let values = item.embedding.values().ok_or("the server's vector is not numbers")?;
        println!("{}", serde_json::to_string(&values).map_err(|e| e.to_string())?);
    }
    Ok(())
}
