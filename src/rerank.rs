//! # `tensrun rerank`: documents scored against a query
//!
//! One line of JSON for each document, best first: `{"index": 2, "score": -2.89}`, with the document's place among those given.
//! For a reranking model (a cross-encoder): its file has a classification head.
//!
//! ```text
//!   tensrun rerank -m bge-reranker-v2-m3 "How many people live in Berlin?" "Berlin has 3.5 million people." "Paris is in France."
//!   tensrun rerank --api http://127.0.0.1:8080/v1 --top-n 1 "query" "a document" "another"
//! ```

use tensapi::rerank::{RerankAnswer, RerankRequest};

use crate::cli::RerankArgs;
use crate::{open, target};

/// Runs `tensrun rerank`.
///
/// # Errors
///
/// A message for the user: no model, a model that cannot be opened or does not rerank (or whose scores would not be the
/// published model's), a server that cannot be reached.
pub fn rerank(args: &RerankArgs, verbose: bool) -> Result<(), String> {
    let mut request =
        RerankRequest::new(args.model.model.as_deref().unwrap_or(""), &args.query, args.documents.clone());
    request.top_n = args.top_n.map(|n| n as i64);
    let answer = match &args.api.api {
        Some(url) => target::client(url, args.api.api_key.as_deref()).rerank(&request).map_err(|e| e.to_string())?,
        None => {
            let name =
                args.model.model.as_deref().ok_or("no model given: name one with -m (or a server with --api)")?;
            let opener = open::Opener::new(&args.model.session())?.for_kinds(crate::models::RERANK_KINDS);
            // The name is resolved once, so that a person asked to choose among models is asked once.
            let resolved = opener.resolve(name)?;
            match opener.open_encoder(name, Some(resolved.clone()))? {
                Some((mut encoder, _)) => {
                    encoder.allow_unpublished_scores(args.allow_unpublished_scores);
                    tensserve::embedder::rerank_answer(&mut encoder, &request)
                }
                // A decoder that reranks (a Qwen3 reranker) is a session.
                None => {
                    let (mut session, _) = opener.open(name, Some(resolved), verbose)?;
                    tensserve::embedder::rerank_answer(&mut session, &request)
                }
            }
            .map_err(|f| f.error.message)?
        }
    };
    match answer {
        RerankAnswer::Jina(jina) => {
            for r in jina.results {
                println!("{}", serde_json::json!({"index": r.index, "score": r.relevance_score}));
            }
        }
        RerankAnswer::Tei(results) => {
            for r in results {
                println!("{}", serde_json::json!({"index": r.index, "score": r.score}));
            }
        }
        // A form a later tensapi reads and this program does not yet.
        _ => return Err("the answer is in a form this version of tensrun does not read".to_string()),
    }
    Ok(())
}
