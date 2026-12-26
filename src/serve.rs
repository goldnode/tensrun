//! # `tensrun serve`: models for other programs
//!
//! Serves the models on this machine over the OpenAI-compatible API with the tensserve library, until Ctrl-C or, with
//! `--idle-exit`, until no request has come for that long. `GET /v1/models` lists every model tensrun can serve that
//! tenstag finds (language models, and models for embeddings and reranking: [`models::SERVE_KINDS`]), and a
//! request's `model` names one by any name tenstag takes (its id as listed, a nickname, a repository the Hugging Face
//! cache holds, or a few words). The model asked for is loaded then, beside the models in memory where it fits: the
//! least recently used leave first where it does not, or where `--max-models` (3) are in memory ([`Gate`]). With
//! `-m`, that model is loaded at the start, and answers a request that names no model or names none on this machine
//! (as a server of one model answers whatever a request names with it), where it is of a kind that answers the
//! endpoint. Without `-m`, a request that names no model goes to the only model in memory that answers the
//! endpoint, and is refused (400) where there is not exactly one.
//!
//! A model leaves memory when no request has used it for `--unload-after` (5 minutes by default for a model a request
//! loaded; the -m model stays unless the option is given), and is loaded again by the next request that names it.
//!
//! The server listens before a model has loaded: a port in use is known at once. A request for a model that is
//! loading waits for it; `/tensrun/v1/info` says how far the loading has got. That is how `--keep` shows the loading
//! of a model in a background server.
//!
//! ```text
//!   tensrun serve                                       every model, loaded when asked for: http://127.0.0.1:8080/v1
//!   tensrun serve -m qwen3                              qwen3 loaded first; this machine only
//!   tensrun serve -m qwen3 --socket /tmp/qwen3.sock     a Unix socket, this user only
//!   tensrun serve --host 0.0.0.0 --api-key K            every address: give a key
//! ```

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tensapi::chat::ChatRequest;
use tensapi::completion::CompletionRequest;
use tensapi::embeddings::{EmbeddingRequest, EmbeddingResponse};
use tensapi::models::Model;
use tensapi::rerank::{RerankAnswer, RerankRequest};
use tenslib::embedding::Embedder;
use tenslib::session::LoadProgress;
use tensserve::backend::{Completed, Piece, Reply};
use tensserve::{Backend, Engine, Failure, Listener, Options, Server, Stopped};

use crate::cli::ServeArgs;
use crate::models::{self, Kind, Lookup, Served};
use crate::{logging, open, run, style};

/// The longest time the options take: a year, far beyond any idle time anyone means, and far within what the
/// clock can count.
const LONGEST: Duration = Duration::from_secs(365 * 24 * 3600);

/// A time as the options take it: `90s`, `10m`, `2h`, or a number alone for seconds; a year at most.
///
/// # Errors
///
/// A message saying what a time looks like, or that it is longer than a year.
pub fn parse_duration(text: &str) -> Result<Duration, String> {
    let text = text.trim();
    let (number, unit) = match text.char_indices().find(|(_, c)| !c.is_ascii_digit() && *c != '.') {
        Some((at, _)) => text.split_at(at),
        None => (text, "s"),
    };
    let seconds = match unit.trim() {
        "s" => 1.0,
        "m" => 60.0,
        "h" => 3600.0,
        _ => return Err(format!("{text:?} is not a time: use 90s, 10m or 2h")),
    };
    let time = match number.parse::<f64>() {
        Ok(n) if n.is_finite() && n >= 0.0 => Duration::try_from_secs_f64(n * seconds).ok(),
        _ => return Err(format!("{text:?} is not a time: use 90s, 10m or 2h")),
    };
    match time {
        Some(time) if time <= LONGEST => Ok(time),
        _ => Err(format!("{text:?} is too long: a year (8760h) is the most")),
    }
}

/// A model a request can be answered by: how it is named and opened.
#[derive(Clone, Debug)]
struct Target {
    /// What requests and `GET /v1/models` name it by.
    id: String,
    /// What is opened, and the parts of a split model a store names otherwise.
    resolved: crate::repl::Resolved,
    /// What it is for, where tensrun could read it.
    kind: Option<Kind>,
    /// Whether it is the model `-m` named, which is opened with the command line's own files for it (its draft,
    /// projector and chat template).
    named: bool,
}

/// A model loaded, answering requests.
struct Loaded {
    target: Target,
    backend: Arc<dyn Backend>,
    /// The requests using it, and when the last one ended (or it loaded).
    busy: AtomicUsize,
    last_used: Mutex<Instant>,
}

/// A request's use of a loaded model: counted while it lives, the time marked when it ends.
struct Use<'a>(&'a Loaded);

impl<'a> Use<'a> {
    fn new(loaded: &'a Loaded) -> Self {
        loaded.busy.fetch_add(1, Ordering::SeqCst);
        Use(loaded)
    }
}

impl Drop for Use<'_> {
    fn drop(&mut self) {
        *unpoisoned(self.0.last_used.lock()) = Instant::now();
        self.0.busy.fetch_sub(1, Ordering::SeqCst);
    }
}

/// How many models stay in memory at most, by default: Ollama's (`OLLAMA_MAX_LOADED_MODELS`, 3 a GPU). Fewer stay
/// where the next does not fit beside them.
pub const MAX_MODELS: usize = 3;

/// How far the loading of a model has got: which model, of the draft or the model, into which memory now, the bytes
/// that have gone to each memory, and the bytes done of all. `model` is empty when nothing is loading.
#[derive(Default)]
struct Loading {
    model: String,
    draft: bool,
    now: String,
    loaded: Vec<(String, u64)>,
    done: u64,
    total: u64,
}

impl Loading {
    /// One step of the loading.
    fn step(&mut self, p: LoadProgress) {
        if p.draft != self.draft {
            // The draft loads first; the model's figures start afresh.
            self.loaded.clear();
            self.draft = p.draft;
        }
        let to = p.to.to_string();
        match self.loaded.iter_mut().find(|(device, _)| *device == to) {
            Some((_, bytes)) => *bytes += p.bytes,
            None => self.loaded.push((to.clone(), p.bytes)),
        }
        (self.now, self.done, self.total) = (to, p.done, p.total);
    }
}

/// What a request asks of a model.
#[derive(Clone, Copy, Debug)]
enum Endpoint {
    /// Chat or plain completions.
    Text,
    Embeddings,
    Rerank,
}

/// How long a model loaded for a request stays in memory with no request using it, by default: Ollama's default
/// (`keep_alive`, 5 minutes), so that a client's next question finds it, and a model left alone gives its memory back.
const UNLOAD_AFTER: Duration = Duration::from_secs(5 * 60);

/// The time `--unload-after` gives: `never` for none.
///
/// # Errors
///
/// A message saying what a time looks like.
fn parse_unload(text: &str) -> Result<Option<Duration>, String> {
    if text.trim().eq_ignore_ascii_case("never") {
        return Ok(None);
    }
    parse_duration(text).map(Some).map_err(|e| format!("{e}, or never"))
}

/// How long the list of models (`GET /v1/models`) is kept before the machine's models are listed again.
const LIST_FOR: Duration = Duration::from_secs(30);

/// How long a name that found no model (or could not be answered) is remembered: requests that repeat a bad name
/// do not look through the machine's stores each time, and a model added since is found soon after.
const MISS_FOR: Duration = Duration::from_secs(10);

/// The most names remembered at once ([`Names`]).
const NAMES_KEPT: usize = 256;

/// What a name a request used was found to mean, for the kinds of model its endpoint takes.
#[derive(Clone, Debug)]
enum Named {
    /// A model: remembered until it fails to load (it may have been moved or deleted since).
    Found(Target),
    /// No model on this machine, looked for at that time: remembered for [`MISS_FOR`].
    Missing(Instant),
    /// A name that cannot be answered (several models match it, it is a path, the stores could not be read), at
    /// that time: remembered for [`MISS_FOR`].
    Failed(Instant, Failure),
}

impl Named {
    /// Whether it still stands: a model found does until it fails to load; anything else for [`MISS_FOR`].
    fn fresh(&self) -> bool {
        match self {
            Named::Found(_) => true,
            Named::Missing(at) | Named::Failed(at, _) => at.elapsed() < MISS_FOR,
        }
    }
}

/// The names requests have used, with the kinds of model the endpoint takes, and what each was found to mean: at
/// most [`NAMES_KEPT`]. When it is full, the names that found no model go first, then all of them (they are found
/// again by the next request that uses them).
#[derive(Default)]
struct Names(HashMap<(String, &'static [Kind]), Named>);

impl Names {
    /// What `name` was found to mean, where that still stands.
    fn get(&self, name: &str, kinds: &'static [Kind]) -> Option<Named> {
        self.0.get(&(name.to_string(), kinds)).filter(|n| n.fresh()).cloned()
    }

    fn remember(&mut self, name: &str, kinds: &'static [Kind], named: Named) {
        if self.0.len() >= NAMES_KEPT {
            self.0.retain(|_, n| matches!(n, Named::Found(_)));
        }
        if self.0.len() >= NAMES_KEPT {
            self.0.clear();
        }
        self.0.insert((name.to_string(), kinds), named);
    }

    /// Forgets every name found to mean the model `id`: it failed to load, and the next request looks again.
    fn forget(&mut self, id: &str) {
        self.0.retain(|_, n| !matches!(n, Named::Found(t) if t.id == id));
    }
}

/// Whether a model of `kind` answers an endpoint that takes `kinds`; a model whose kind tensrun could not read is
/// tried (it refuses what it cannot answer).
fn answers(kind: Option<Kind>, kinds: &[Kind]) -> bool {
    kind.is_none_or(|k| kinds.contains(&k))
}

/// The model that answers a request naming none, for an endpoint that takes `kinds`: the `-m` model (`default`)
/// where there is one, else the only model in memory (`in_memory`) that answers the endpoint.
///
/// # Errors
///
/// 400 where the `-m` model does not answer the endpoint, or there is no `-m` model and not exactly one model in
/// memory that does: the request must name one.
fn unnamed(default: Option<&Target>, in_memory: &[&Target], kinds: &[Kind]) -> Result<Target, Failure> {
    let list = "name one in `model` (GET /v1/models lists them)";
    if let Some(d) = default {
        return match answers(d.kind, kinds) {
            true => Ok(d.clone()),
            false => Err(Failure::invalid(
                Some("model"),
                format!(
                    "the request names no model, and this server's own model, {}, is a model for {}, which does \
                     not answer this endpoint: {list}",
                    d.id,
                    d.kind.map_or("something else", Kind::name)
                ),
            )),
        };
    }
    let fit: Vec<&&Target> = in_memory.iter().filter(|t| answers(t.kind, kinds)).collect();
    match fit.as_slice() {
        [only] => Ok((**only).clone()),
        [] => Err(Failure::invalid(
            Some("model"),
            format!("the request names no model, and this server serves the models on its machine: {list}"),
        )),
        several => Err(Failure::invalid(
            Some("model"),
            format!("the request names no model, and {} models in memory could answer it: {list}", several.len()),
        )),
    }
}

/// What answers the requests: the model each names, loaded when it is asked for. Models stay in memory while they fit:
/// before one is loaded, the least recently used leave until it is expected to fit beside the rest, and at most
/// `max_models` are kept. A request for a model being loaded waits for it, and so does a request for another model
/// not in memory (one model loads at a time); requests for models in memory are answered meanwhile. A model that
/// leaves while a request uses it is freed when that request ends.
struct Gate {
    /// The model `-m` named: what a request that names no model gets, and one that names none on this machine, where
    /// it answers the endpoint.
    default: Option<Target>,
    /// The names it is also asked for by: as given to `-m`, and as tensrun's own clients name it (`run::model_id`).
    default_names: Vec<String>,
    /// The models in memory, in the order they were loaded.
    loaded: RwLock<Vec<Arc<Loaded>>>,
    /// Held while a model is loaded, or leaves.
    switching: Mutex<()>,
    /// The most models kept in memory (`--max-models`).
    max_models: usize,
    /// The GPU the models run on (`--device`), whose free memory says whether one more fits; `None` for the CPU.
    gpu: Option<tensmem::DeviceId>,
    loading: Arc<Mutex<Loading>>,
    /// The names requests have used, and what they were found to mean.
    names: Mutex<Names>,
    /// The machine's models, and when they were listed.
    list: Mutex<Option<(Instant, Vec<Served>)>>,
    /// The command line's settings, for the model `-m` named; and the same without that model's own files, for any
    /// other.
    opener: open::Opener,
    plain: open::Opener,
    embeddings: bool,
    reranking: bool,
    pooling: Option<tenslib::embedding::Pooling>,
    allow_unpublished_scores: bool,
    show: bool,
    /// How long a model stays in memory with no request using it: the -m model, and any other.
    unload_named: Option<Duration>,
    unload_others: Option<Duration>,
}

/// A lock's contents, whatever a panic left of them.
fn unpoisoned<T>(result: std::sync::LockResult<T>) -> T {
    result.unwrap_or_else(|e| e.into_inner())
}

impl Gate {
    /// The models a request can name, listed again when the list is older than [`LIST_FOR`]; the model `-m` named
    /// first where tenstag does not list it (a path outside its places).
    fn models(&self) -> Vec<Served> {
        let mut list = unpoisoned(self.list.lock());
        if list.as_ref().is_none_or(|(at, _)| at.elapsed() > LIST_FOR) {
            let found = models::served(models::SERVE_KINDS).unwrap_or_else(|e| {
                log::warn!("the models on this machine could not be listed: {e}");
                Vec::new()
            });
            *list = Some((Instant::now(), found));
        }
        let mut models = list.as_ref().map(|(_, m)| m.clone()).unwrap_or_default();
        if let Some(d) = &self.default
            && !models.iter().any(|m| m.id == d.id)
        {
            let (path, parts) = d.resolved.clone();
            let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
            models.insert(
                0,
                Served { id: d.id.clone(), path, parts, kind: d.kind, parameters: None, context: None, bytes },
            );
        }
        models
    }

    /// The model a request's `model` names, among those of `kinds` (the endpoint's: [`Gate::kinds`]); the model in
    /// memory and the `-m` model by their names whatever their kind. A request that names no model goes to the `-m`
    /// model, else to the only model in memory that answers the endpoint ([`unnamed`]); one that names no model on
    /// this machine goes to the `-m` model where it answers the endpoint.
    ///
    /// # Errors
    ///
    /// 400 for no name with no model to answer it, a path, or a name several models match; 404 for a name no model
    /// on this machine has, where no `-m` model answers such names.
    fn choose(&self, name: &str, kinds: &'static [Kind]) -> Result<Target, Failure> {
        let name = name.trim();
        if name.is_empty() {
            let in_memory = self.in_memory();
            let targets: Vec<&Target> = in_memory.iter().map(|l| &l.target).collect();
            return unnamed(self.default.as_ref(), &targets, kinds);
        }
        if let Some(loaded) = self.in_memory().into_iter().find(|l| name == l.target.id) {
            return Ok(loaded.target.clone());
        }
        if let Some(d) = &self.default
            && (name == d.id || self.default_names.iter().any(|n| n == name))
        {
            return Ok(d.clone());
        }
        let known = unpoisoned(self.names.lock()).get(name, kinds);
        let named = match known {
            Some(named) => named,
            None => {
                let named = match models::find(name, kinds) {
                    Lookup::Found(found) => {
                        let named = self.default.as_ref().is_some_and(|d| d.resolved.0 == found.path);
                        Named::Found(Target {
                            id: found.id,
                            resolved: (found.path, found.parts),
                            kind: found.kind,
                            named,
                        })
                    }
                    Lookup::NotFound => Named::Missing(Instant::now()),
                    Lookup::Ambiguous(ids) => {
                        let message =
                            format!("{name:?} names {} models; name one of them: {}", ids.len(), ids.join(", "));
                        Named::Failed(Instant::now(), Failure::invalid(Some("model"), message))
                    }
                    Lookup::Refused(why) => Named::Failed(Instant::now(), Failure::invalid(Some("model"), why)),
                };
                unpoisoned(self.names.lock()).remember(name, kinds, named.clone());
                named
            }
        };
        match named {
            Named::Found(target) => Ok(target),
            Named::Failed(_, failure) => Err(failure),
            Named::Missing(_) => match &self.default {
                Some(d) if answers(d.kind, kinds) => {
                    log::info!("a request names {name:?}, no model on this machine: {} answers it", d.id);
                    Ok(d.clone())
                }
                _ => {
                    let message = format!("no model {name:?} on this machine (GET /v1/models lists them)");
                    Err(Failure::new(404, tensapi::common::kinds::NOT_FOUND, message))
                }
            },
        }
    }

    /// The kinds of model that answer an endpoint: language models chat and complete; models for embeddings embed
    /// (and language models too with `--embeddings`, which pool their hidden states); rerankers rerank.
    fn kinds(&self, endpoint: Endpoint) -> &'static [Kind] {
        match endpoint {
            Endpoint::Text => models::CHAT_KINDS,
            Endpoint::Embeddings if self.embeddings => &[Kind::Embedding, Kind::Chat, Kind::Text],
            Endpoint::Embeddings => models::EMBED_KINDS,
            Endpoint::Rerank => models::RERANK_KINDS,
        }
    }

    /// Answers a request to `endpoint` with the model `name` names, loading it first where another is in memory.
    fn answer<R>(
        &self,
        name: &str,
        endpoint: Endpoint,
        f: impl FnOnce(&dyn Backend) -> Result<R, Failure>,
    ) -> Result<R, Failure> {
        let target = self.choose(name, self.kinds(endpoint))?;
        let mut f = Some(f);
        loop {
            let found = unpoisoned(self.loaded.read()).iter().find(|l| l.target.id == target.id).cloned();
            if let Some(loaded) = found {
                let _use = Use::new(&loaded);
                let f = f.take().expect("answered once");
                return f(loaded.backend.as_ref());
            }
            self.switch(&target)?;
        }
    }

    /// The models in memory, the one used last first.
    fn in_memory(&self) -> Vec<Arc<Loaded>> {
        let mut all = unpoisoned(self.loaded.read()).clone();
        all.sort_by_key(|l| std::cmp::Reverse(*unpoisoned(l.last_used.lock())));
        all
    }

    /// Takes `loaded` out of memory: it answers no new request, and is freed once the requests using it have ended
    /// (waited for, so that its memory is free on return).
    fn leave(&self, loaded: &Arc<Loaded>, why: &str) {
        unpoisoned(self.loaded.write()).retain(|l| !Arc::ptr_eq(l, loaded));
        while Arc::strong_count(loaded) > 1 {
            std::thread::sleep(Duration::from_millis(50));
        }
        if self.show {
            eprintln!("{}", style::dim(&format!("{} left memory: {why}", loaded.target.id)));
        }
    }

    /// The memory `target` is expected to take where it runs: its files, a tenth more and 1 GiB for its cache and
    /// working memory (the listing's rule, `models::gpu_fit`).
    fn need(target: &Target) -> u64 {
        let (path, parts) = &target.resolved;
        let files: Vec<&std::path::Path> =
            if parts.is_empty() { vec![path.as_path()] } else { parts.iter().map(|p| p.as_path()).collect() };
        let bytes: u64 = files.iter().map(|f| models::bytes_on_disk(f)).sum();
        bytes + bytes / 10 + (1 << 30)
    }

    /// The free memory of the device the models run on: the GPU's, else the CPU's (within the process's limit).
    fn free_memory(&self) -> Option<u64> {
        let want = self.gpu.unwrap_or(tensmem::DeviceId::CPU);
        tensmem::device::list_devices().into_iter().find(|d| d.id == want).and_then(|d| d.free_bytes)
    }

    /// Loads `target` beside the models in memory: before it, the least recently used leave (an idle one before one
    /// answering a request) until there are fewer than `max_models` and it is expected to fit in the free memory.
    ///
    /// # Errors
    ///
    /// 500 where the model cannot be opened.
    fn switch(&self, target: &Target) -> Result<(), Failure> {
        let _one = unpoisoned(self.switching.lock());
        if unpoisoned(self.loaded.read()).iter().any(|l| l.target.id == target.id) {
            return Ok(());
        }
        let need = Self::need(target);
        loop {
            let mut kept = self.in_memory();
            if kept.is_empty() {
                break;
            }
            let full = kept.len() >= self.max_models;
            let short = self.free_memory().is_some_and(|free| free < need);
            if !full && !short {
                break;
            }
            // The least recently used, idle ones first.
            kept.sort_by_key(|l| (l.busy.load(Ordering::SeqCst) > 0, *unpoisoned(l.last_used.lock())));
            let why = if full {
                format!("{} models are kept at most (--max-models), and {} was asked for", self.max_models, target.id)
            } else {
                format!("{} needs its memory", target.id)
            };
            self.leave(&kept[0], &why);
        }
        *unpoisoned(self.loading.lock()) = Loading { model: target.id.clone(), ..Loading::default() };
        let loaded = self.load(target);
        *unpoisoned(self.loading.lock()) = Loading::default();
        let backend = match loaded {
            Ok(backend) => backend,
            Err(e) => {
                // It may have been moved or deleted: the next request that names it looks for it again.
                unpoisoned(self.names.lock()).forget(&target.id);
                *unpoisoned(self.list.lock()) = None;
                return Err(Failure::server(format!("{}: {e}", target.id)));
            }
        };
        if self.show {
            eprintln!("serving {}", target.id);
        }
        let loaded = Loaded {
            target: target.clone(),
            backend,
            busy: AtomicUsize::new(0),
            last_used: Mutex::new(Instant::now()),
        };
        unpoisoned(self.loaded.write()).push(Arc::new(loaded));
        Ok(())
    }

    /// Lets each model in memory go where no request has used it for its time (`--unload-after`): its memory is free
    /// then, and the next request that names it loads it again.
    fn unload_if_idle(&self) {
        let _one = unpoisoned(self.switching.lock());
        for loaded in self.in_memory() {
            let after = if loaded.target.named { self.unload_named } else { self.unload_others };
            let Some(after) = after else { continue };
            let idle = unpoisoned(loaded.last_used.lock()).elapsed();
            if loaded.busy.load(Ordering::SeqCst) == 0 && idle >= after {
                let minutes = idle.as_secs_f64() / 60.0;
                self.leave(&loaded, &format!("no request for {minutes:.1} minutes"));
            }
        }
    }

    /// The shortest time a model stays unused, which the watch for idle models wakes at a quarter of.
    fn unload_check_every(&self) -> Option<Duration> {
        let shortest = [self.unload_named, self.unload_others].into_iter().flatten().min()?;
        Some((shortest / 4).clamp(Duration::from_millis(250), Duration::from_secs(15)))
    }

    /// Opens `target`: an encoder (a BERT model makes embeddings and does not chat) as that, any other model as a
    /// session. Embeddings and reranking are answered where the command line asks for them, and by a model made for
    /// them.
    fn load(&self, target: &Target) -> Result<Arc<dyn Backend>, String> {
        let opener = if target.named { &self.opener } else { &self.plain };
        let (embeddings, reranking) = (
            self.embeddings || target.kind == Some(Kind::Embedding),
            self.reranking || target.kind == Some(Kind::Reranker),
        );
        if let Some((mut encoder, _)) = opener.open_encoder(&target.id, Some(target.resolved.clone()))? {
            self.pooling.into_iter().for_each(|p| encoder.set_pooling(p));
            if self.show {
                let width = encoder.embedding_width();
                eprintln!("{}", style::dim(&format!("bert: an encoder for embeddings, {width} values a vector")));
            }
            encoder.allow_unpublished_scores(self.allow_unpublished_scores);
            let reranking = reranking || encoder.can_rerank();
            return Ok(Arc::new(tensserve::EmbeddingEngine::new(encoder, &target.id).reranking(reranking)));
        }
        let tell: open::Tell = {
            let loading = Arc::clone(&self.loading);
            Arc::new(move |p| unpoisoned(loading.lock()).step(p))
        };
        // A model made for embeddings or scores keeps the F16 cache unless one was asked for: its vectors as the
        // model gives them.
        let vectors;
        let opener = if matches!(target.kind, Some(Kind::Embedding | Kind::Reranker)) {
            vectors = opener.for_vectors();
            &vectors
        } else {
            opener
        };
        let (mut session, about) =
            opener.open_telling(&target.id, Some(target.resolved.clone()), self.show, Some(tell))?;
        self.pooling.into_iter().for_each(|p| session.set_pooling(p));
        // A server cannot know whether pictures will come: where the model's own projector is at hand, and surely its
        // own, it is loaded now. Nothing is asked, and an uncertain one is not taken.
        match models::projector_for(&about.path, &[], false) {
            Ok(Some(_)) => {
                if let Err(e) = models::attach_projector(&mut session, &about.path, &[], false) {
                    log::warn!("the model's projector file could not be used, so it takes no pictures: {e}");
                }
            }
            Ok(None) => {}
            Err(e) => log::info!("pictures: {e}"),
        }
        Ok(Arc::new(Engine::new(session, &target.id).embeddings(embeddings).reranking(reranking)))
    }
}

impl Backend for Gate {
    fn models(&self) -> Vec<Model> {
        let loaded: Vec<String> = self.in_memory().iter().map(|l| l.target.id.clone()).collect();
        // The model that answers a request naming none at the top (the -m model, else the models in memory, the one
        // used last first): the server names its answer to such a request after the first.
        let first = match &self.default {
            Some(d) => vec![d.id.clone()],
            None => loaded.clone(),
        };
        let mut all = Gate::models(self);
        for id in first.iter().rev() {
            if let Some(at) = all.iter().position(|m| &m.id == id) {
                let model = all.remove(at);
                all.insert(0, model);
            }
        }
        all.into_iter()
            .map(|m| {
                let mut model = Model::new(&m.id, "tensrun");
                // llama.cpp's server describes its model in `meta`; here each model, and which is in memory.
                let meta = json!({
                    "kind": m.kind.map(Kind::name),
                    "n_params": m.parameters,
                    "n_ctx_train": m.context,
                    "size": m.bytes,
                    "loaded": loaded.contains(&m.id),
                });
                model.other.insert("meta".to_string(), meta);
                model
            })
            .collect()
    }

    fn chat(&self, request: &ChatRequest, event: &mut dyn FnMut(Piece) -> bool) -> Result<Reply, Failure> {
        self.answer(&request.model, Endpoint::Text, |b| b.chat(request, event))
    }

    fn complete(&self, request: &CompletionRequest, event: &mut dyn FnMut(&str) -> bool) -> Result<Completed, Failure> {
        self.answer(&request.model, Endpoint::Text, |b| b.complete(request, event))
    }

    fn chat_while(
        &self,
        request: &ChatRequest,
        wanted: &(dyn Fn() -> bool + Sync),
        event: &mut dyn FnMut(Piece) -> bool,
    ) -> Result<Reply, Failure> {
        self.answer(&request.model, Endpoint::Text, |b| b.chat_while(request, wanted, event))
    }

    fn complete_while(
        &self,
        request: &CompletionRequest,
        wanted: &(dyn Fn() -> bool + Sync),
        event: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Completed, Failure> {
        self.answer(&request.model, Endpoint::Text, |b| b.complete_while(request, wanted, event))
    }

    fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse, Failure> {
        self.answer(&request.model, Endpoint::Embeddings, |b| b.embed(request))
    }

    fn rerank(&self, request: &RerankRequest) -> Result<RerankAnswer, Failure> {
        self.answer(&request.model, Endpoint::Rerank, |b| b.rerank(request))
    }

    fn info(&self) -> Value {
        let loading = unpoisoned(self.loading.lock());
        if !loading.model.is_empty() {
            return json!({
                "model": loading.model,
                "loading": {
                    "draft": loading.draft, "now": loading.now, "loaded": loading.loaded,
                    "done": loading.done, "total": loading.total,
                },
            });
        }
        drop(loading);
        // The model used last, and which are in memory.
        let in_memory = self.in_memory();
        let ids: Vec<&str> = in_memory.iter().map(|l| l.target.id.as_str()).collect();
        match in_memory.first() {
            Some(loaded) => {
                let mut info = loaded.backend.info();
                if let Value::Object(fields) = &mut info {
                    fields.insert("models_in_memory".to_string(), json!(ids));
                }
                info
            }
            None => json!({"model": null, "models": Gate::models(self).len(), "models_in_memory": ids}),
        }
    }
}

/// Runs `tensrun serve`.
///
/// # Errors
///
/// A message for the user: a model that cannot be found or opened, an address that cannot be listened on.
pub fn serve(args: &ServeArgs) -> Result<(), String> {
    let idle_exit = args.idle_exit.as_deref().map(parse_duration).transpose()?;
    // A model loaded for a request leaves after UNLOAD_AFTER unused; the -m model stays, unless the option is given.
    let (unload_named, unload_others) = match args.unload_after.as_deref() {
        Some(text) => {
            let after = parse_unload(text)?;
            (after, after)
        }
        None => (None, Some(UNLOAD_AFTER)),
    };
    let api_key = args.api_key.clone().or_else(|| std::env::var("TENSRUN_API_KEY").ok().filter(|k| !k.is_empty()));
    // The address first: a port in use is known before a model has taken its time to load.
    let listener = match &args.socket {
        Some(path) => listen_unix(path)?,
        None => {
            let address = format!("{}:{}", args.host, args.port);
            Listener::tcp(&address).map_err(|e| format!("cannot listen on {address}: {e}"))?
        }
    };
    let local = args.socket.is_some() || matches!(args.host.as_str(), "127.0.0.1" | "localhost" | "::1");
    if !local && api_key.is_none() {
        eprintln!(
            "{} listening on {} with no API key: any machine that can reach this one can use the models (--api-key \
             asks for one)",
            style::warning(),
            args.host
        );
    }
    let show = !logging::quiet();
    // DECISION: a prompt cache of 4 GiB of the computer's memory a model by default: ten conversations of 10,000
    // tokens of an 8B model with the Q8_0 cache (0.7 GB each), without taking much of a machine of 16 to 64 GB.
    // Llama-3.1-8B, two conversations of 2,800-token instructions in turn: their prompts 29 times faster from the
    // second round (fast mode; 61 in the exact mode, the same replies there).
    if !(args.prompt_cache.is_finite() && args.prompt_cache >= 0.0) {
        return Err(format!("--prompt-cache {}: a size in GiB, 0 or more", args.prompt_cache));
    }
    let cache_bytes = (args.prompt_cache * f64::from(1u32 << 30)) as usize;
    let opener = open::Opener::new(&args.session)?.for_kinds(models::SERVE_KINDS).with_prompt_cache(cache_bytes);
    // Any other model is opened with the command line's settings but the -m model's own files.
    let mut others = args.session.clone();
    (others.draft, others.mmproj, others.chat_template, others.mtp) = (None, None, None, None);
    let plain = open::Opener::new(&others)?.for_kinds(models::SERVE_KINDS).with_prompt_cache(cache_bytes);
    // The -m model, named as tenstag lists it where it does (so that a client's choice from GET /v1/models is it).
    let default = match args.session.model.as_deref() {
        Some(name) => {
            // A language model where the name means one, else a model for embeddings or reranking.
            let chat = open::Opener::new(&args.session)?;
            let resolved = chat.resolve(name).or_else(|_| opener.resolve(name))?;
            let listed =
                models::served(models::SERVE_KINDS).ok().and_then(|all| all.into_iter().find(|m| m.path == resolved.0));
            let (id, kind) = match listed {
                Some(m) => (m.id, m.kind),
                None => (run::model_id(name), None),
            };
            Some(Target { id, resolved, kind, named: true })
        }
        None => None,
    };
    let default_names = match args.session.model.as_deref() {
        Some(name) => vec![name.to_string(), run::model_id(name)],
        None => Vec::new(),
    };
    let gate = Arc::new(Gate {
        default: default.clone(),
        default_names,
        switching: Mutex::new(()),
        loading: Arc::new(Mutex::new(Loading::default())),
        names: Mutex::new(Names::default()),
        list: Mutex::new(None),
        opener,
        plain,
        embeddings: args.embeddings,
        reranking: args.reranking,
        pooling: args.pooling.as_deref().and_then(tenslib::embedding::Pooling::from_name),
        allow_unpublished_scores: args.allow_unpublished_scores,
        show,
        unload_named,
        unload_others,
        loaded: RwLock::new(Vec::new()),
        max_models: args.max_models.max(1),
        gpu: serving_gpu(&args.session.device),
    });
    // The watch for an idle model: it ends with the server (it holds the gate weakly).
    if let Some(every) = gate.unload_check_every() {
        let weak = Arc::downgrade(&gate);
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(every);
                match weak.upgrade() {
                    Some(gate) => gate.unload_if_idle(),
                    None => break,
                }
            }
        });
    }
    // The server's name in every answer's Server header and in /tensrun/v1/info, as `tensrun -V` gives it
    // (`<name> <version> (goldnode)`), in the header's form.
    let mut options = Options::default()
        .with_allow_stop(args.allow_stop)
        .with_server(format!("tensrun/{} (goldnode)", env!("CARGO_PKG_VERSION")));
    options.api_key = api_key;
    options.idle_exit = idle_exit;
    // A browser cannot open a Unix socket.
    options.chat_page = args.socket.is_none() && !args.no_chat_page;
    let chat_page = options.chat_page;
    let server = Server::new(Arc::clone(&gate) as Arc<dyn Backend>, options);
    let stop = server.stopper();
    {
        let stop = Arc::clone(&stop);
        ctrlc::set_handler(move || stop.store(true, Ordering::Relaxed))
            .map_err(|e| format!("cannot install the Ctrl-C handler: {e}"))?;
    }
    let address = listener.address();
    let loading = server.busy();
    let serving = std::thread::spawn(move || server.serve(listener));
    // The -m model loads now, the server listening; the idle time does not run until it has loaded.
    if let Some(target) = &default
        && let Err(failure) = gate.switch(target)
    {
        // Nothing to serve: the server ends, and the error is the command's.
        stop.store(true, Ordering::Relaxed);
        drop(loading);
        let _ = serving.join();
        return Err(failure.error.message.clone());
    }
    drop(loading);
    if show {
        let page = chat_page.then(|| format!("to chat in a browser, open {}/", openable(&address)));
        let base = if address.starts_with("unix:") { address } else { format!("{address}/v1") };
        match &default {
            Some(d) => eprintln!(
                "serving {} at {base}, and any other model on this machine a request names (Ctrl-C stops)",
                d.id
            ),
            None => eprintln!(
                "serving the {} models on this machine at {base}, each loaded when a request names it (Ctrl-C stops)",
                gate.models().len()
            ),
        }
        if let Some(page) = page {
            eprintln!("{page}");
        }
        if let Some(after) = gate.unload_others {
            let minutes = after.as_secs_f64() / 60.0;
            eprintln!("{}", style::dim(&format!("a model no request has used for {minutes:.1} minutes leaves memory")));
        }
    }
    let why = match serving.join() {
        Ok(served) => served.map_err(|e| format!("the server stopped: {e}"))?,
        Err(_) => return Err("the server stopped: its thread failed".to_string()),
    };
    if show && why == Stopped::Idle {
        eprintln!("{}", style::dim("no requests for the idle time: stopped"));
    }
    Ok(())
}

/// `address` (`http://<address>:<port>`) as a browser on this machine opens it: a server that listens on every address
/// is at this machine's own.
fn openable(address: &str) -> String {
    address.replacen("//0.0.0.0:", "//127.0.0.1:", 1).replacen("//[::]:", "//[::1]:", 1)
}

/// The GPU `--device` runs the models on: the first for `auto` where this build and the machine have one, the one
/// named, `None` for the CPU.
fn serving_gpu(device: &str) -> Option<tensmem::DeviceId> {
    let gpus: Vec<tensmem::DeviceId> =
        tensmem::device::list_devices().into_iter().map(|d| d.id).filter(|id| *id != tensmem::DeviceId::CPU).collect();
    match device.parse::<tenslib::session::DeviceChoice>().unwrap_or_default() {
        tenslib::session::DeviceChoice::Cpu => None,
        tenslib::session::DeviceChoice::Auto => gpus.first().copied(),
        tenslib::session::DeviceChoice::Cuda(n) => gpus.into_iter().find(|id| id.to_string() == format!("cuda:{n}")),
        // A Mac's GPU uses the Mac's own memory: the CPU's free memory is the one to count.
        tenslib::session::DeviceChoice::Metal => None,
    }
}

#[cfg(unix)]
fn listen_unix(path: &std::path::Path) -> Result<Listener, String> {
    Listener::unix(path).map_err(|e| format!("cannot listen on {}: {e}", path.display()))
}

#[cfg(not(unix))]
fn listen_unix(path: &std::path::Path) -> Result<Listener, String> {
    Err(format!("{}: Unix sockets are not available on this system", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(id: &str, kind: Option<Kind>) -> Target {
        Target { id: id.to_string(), resolved: (format!("/m/{id}.gguf").into(), Vec::new()), kind, named: false }
    }

    /// A request that names no model goes to the -m model where it answers the endpoint; without one, to the only
    /// model in memory that does; anything else asks for a name.
    #[test]
    fn a_page_is_opened_at_this_machine_s_own_address() {
        assert_eq!(openable("http://0.0.0.0:8080"), "http://127.0.0.1:8080");
        assert_eq!(openable("http://[::]:80"), "http://[::1]:80");
        assert_eq!(openable("http://192.168.0.0:8080"), "http://192.168.0.0:8080");
    }

    #[test]
    fn a_request_naming_no_model_goes_to_the_servers_own() {
        let chat = target("chat", Some(Kind::Chat));
        let embedding = target("embedding", Some(Kind::Embedding));
        let unknown = target("unknown", None);
        let id = |r: Result<Target, Failure>| r.map(|t| t.id).map_err(|f| (f.status, f.error.message));
        // The -m model, not the one used last.
        assert_eq!(id(unnamed(Some(&chat), &[&embedding, &chat], models::CHAT_KINDS)).unwrap(), "chat");
        let (status, message) = id(unnamed(Some(&chat), &[&embedding], models::EMBED_KINDS)).unwrap_err();
        assert_eq!(status, 400);
        assert!(message.contains("chat, is a model for chat"), "{message}");
        assert_eq!(id(unnamed(Some(&unknown), &[], models::EMBED_KINDS)).unwrap(), "unknown");
        // No -m model: the only one in memory that answers.
        assert_eq!(id(unnamed(None, &[&embedding, &chat], models::CHAT_KINDS)).unwrap(), "chat");
        assert_eq!(id(unnamed(None, &[&embedding, &chat], models::EMBED_KINDS)).unwrap(), "embedding");
        assert_eq!(id(unnamed(None, &[], models::CHAT_KINDS)).unwrap_err().0, 400);
        let two = target("two", Some(Kind::Text));
        assert!(id(unnamed(None, &[&chat, &two], models::CHAT_KINDS)).unwrap_err().1.contains("2 models"));
    }

    /// A name that found a model is remembered until the model fails to load; one that found none for a short time;
    /// and no more than NAMES_KEPT are.
    #[test]
    fn names_are_remembered_for_a_time() {
        let mut names = Names::default();
        let kinds = models::CHAT_KINDS;
        names.remember("a", kinds, Named::Found(target("a-id", None)));
        names.remember("b", kinds, Named::Missing(Instant::now()));
        names.remember("old", kinds, Named::Missing(Instant::now() - MISS_FOR - Duration::from_secs(1)));
        assert!(matches!(names.get("a", kinds), Some(Named::Found(t)) if t.id == "a-id"));
        assert!(names.get("a", models::EMBED_KINDS).is_none(), "another endpoint's kinds look again");
        assert!(matches!(names.get("b", kinds), Some(Named::Missing(_))));
        assert!(names.get("old", kinds).is_none(), "a miss is forgotten after MISS_FOR");
        names.forget("a-id");
        assert!(names.get("a", kinds).is_none(), "a model that failed to load is looked for again");
        for i in 0..NAMES_KEPT * 2 {
            names.remember(&format!("n{i}"), kinds, Named::Missing(Instant::now()));
            assert!(names.0.len() <= NAMES_KEPT);
        }
        names.remember("kept", kinds, Named::Found(target("kept", None)));
        for i in 0..NAMES_KEPT {
            names.remember(&format!("m{i}"), kinds, Named::Missing(Instant::now()));
        }
        assert!(names.get("kept", kinds).is_some(), "the misses leave first");
    }

    #[test]
    fn an_unload_time_may_be_never() {
        assert_eq!(parse_unload("never").unwrap(), None);
        assert_eq!(parse_unload(" Never ").unwrap(), None);
        assert_eq!(parse_unload("10m").unwrap(), Some(Duration::from_secs(600)));
        assert!(parse_unload("soon").unwrap_err().ends_with("or never"));
    }

    #[test]
    fn times_are_read_with_their_units() {
        assert_eq!(parse_duration("90").unwrap(), Duration::from_secs(90));
        assert_eq!(parse_duration("90s").unwrap(), Duration::from_secs(90));
        assert_eq!(parse_duration("10m").unwrap(), Duration::from_secs(600));
        assert_eq!(parse_duration(" 1.5h ").unwrap(), Duration::from_secs(5400));
        assert_eq!(parse_duration("0").unwrap(), Duration::ZERO);
        for bad in ["", "m", "10d", "-5s", "ten"] {
            assert!(parse_duration(bad).is_err(), "{bad}");
        }
        // A time too long for the clock, or longer than a year, is refused rather than a panic.
        assert_eq!(parse_duration("8760h").unwrap(), LONGEST);
        for long in ["8761h", "99999999999999999999999h", "9".repeat(300).as_str()] {
            assert!(parse_duration(long).unwrap_err().contains("too long"), "{long}");
        }
    }
}
