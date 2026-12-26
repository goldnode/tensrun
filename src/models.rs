//! # Models by name: `--model`, `tensrun models` and `tensrun pull`
//!
//! tensrun takes a model as a path, or as a name: a nickname from tenstag's configuration file, an id from
//! `tensrun models`, a Hugging Face repository (`org/name[:quant]`), or a few words of any of these. tenstag looks in
//! the Hugging Face cache (shared with huggingface-cli, transformers and other local tools), the LLAMA_CACHE folder,
//! LM Studio's folders, Ollama's store and the user's own directories; tensrun's own `hub` module downloads into the
//! Hugging Face cache.
//!
//! ```text
//!   --model <name>  ->  a Hugging Face repository (after nicknames; not a path or another store's id):
//!                         hub::locate asks the Hub which file it means (the cache when offline); if that file is
//!                         not here it is downloaded with --download, else an error says `tensrun pull -m <repo>`
//!                   ->  anything else: tenstag::Library::resolve, a model on this machine: its path, for tenslib
//! ```
//!
//! What a model *is* (for listings and searches) is read with tenslib and kept as tenstag tags on the model,
//! `<field>=<value>` owned by tensrun ([`OWNER`], [`Description`]); tenstag itself reads no model's meaning.
//!
//! `tensrun models --add`, `--remove` and `--defaults` change tenstag's configuration file, which every program
//! using tenstag reads ([`change_stores`]).

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use tenstag::{AddedToConfig, Entry, Format, Library, Location, Locations, Source};

use tenslib::formats::hf_dir::HfDirectory;
use tenslib::formats::policy::{ReadOptions, ReadPolicy};
use tenslib::hub::{self, Environment, HubRef, Located, Plan, Progress};

/// The owner of tensrun's tags, and of the model folders it adds to tenstag's configuration: its repository, a name no
/// other program will choose, as tenstag asks of an owner. tensrun writes and removes only its own tags; other
/// programs' are read, by the search, never written.
pub const OWNER: &str = "goldnode/tensrun";

/// The version of tensrun's tags: raise it when tensrun describes models differently, and tenstag gives the tags
/// of an earlier version as missing, so those models are described again. 4: `kind`.
const VERSION: u32 = 4;

/// What a model is for, as tensrun reads it from the model itself (its tag `kind`). tenstag decides nothing of the
/// kind; each command considers only the kinds it can use, so that a name means the model the command wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A language model with a chat template.
    Chat,
    /// A language model without one (a base model): it continues text (`run`, the completions endpoint).
    Text,
    /// A model that makes embeddings (an encoder such as BERT, or a language model whose file says how it pools).
    Embedding,
    /// A model that scores a query and a document (a cross-encoder with a classification head).
    Reranker,
    /// A drafter that runs beside its model (`--draft`): a Gemma 4 assistant, a DSpark draft, or a file of a model's
    /// MTP block alone.
    Draft,
}

impl Kind {
    /// The tag's value.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Chat => "chat",
            Kind::Text => "text",
            Kind::Embedding => "embedding",
            Kind::Reranker => "reranker",
            Kind::Draft => "draft",
        }
    }

    fn parse(text: &str) -> Option<Kind> {
        [Kind::Chat, Kind::Text, Kind::Embedding, Kind::Reranker, Kind::Draft].into_iter().find(|k| k.name() == text)
    }
}

/// The kinds `chat` and `run` open.
pub const CHAT_KINDS: &[Kind] = &[Kind::Chat, Kind::Text];
/// The kinds `serve` serves: language models, and models for embeddings and reranking.
pub const SERVE_KINDS: &[Kind] = &[Kind::Chat, Kind::Text, Kind::Embedding, Kind::Reranker];
/// The kinds `embed` opens.
pub const EMBED_KINDS: &[Kind] = &[Kind::Embedding];
/// The kinds `rerank` opens.
pub const RERANK_KINDS: &[Kind] = &[Kind::Reranker];
/// The kinds `--draft` takes: a smaller model, or a drafter made for its model.
pub const DRAFT_KINDS: &[Kind] = &[Kind::Chat, Kind::Text, Kind::Draft];
/// Every kind (`inspect`).
pub const ANY_KIND: &[Kind] = &[Kind::Chat, Kind::Text, Kind::Embedding, Kind::Reranker, Kind::Draft];

/// The tag written last, so that a description cut short is made again.
const DESCRIBED: &str = "described";

/// What tensrun records about a model, as tags `tensrun/<field>=<value>`: read with tenslib from a GGUF file's
/// metadata, or from a model directory's config.json and its weights' headers (weights are mapped, not loaded).
/// Every field is optional: what could be read.
#[derive(Clone, Debug, Default)]
pub struct Description {
    /// The model's own name (GGUF `general.name`).
    pub name: Option<String>,
    /// The architecture (`qwen3`; a directory's config.json `model_type`).
    pub architecture: Option<String>,
    /// How many parameters it has.
    pub parameters: Option<u64>,
    /// How its weights are stored (`Q4_K_M`, `BF16`).
    pub quantization: Option<String>,
    /// The context length it was trained for, in tokens.
    pub context: Option<u64>,
    /// Whether it carries a chat template.
    pub chat_template: bool,
    /// A GGUF file's `general.type`: `model`, or `mmproj` for a projector, which is not listed as a model.
    general_type: Option<String>,
    /// The width of the model's embeddings; for a projector, of the embeddings it gives a model.
    pub width: Option<u64>,
    /// A projector's kind of vision tower (`qwen3vl_merger`, `gemma4v`).
    pub projector: Option<String>,
    /// What the model is for.
    pub kind: Option<Kind>,
}

impl Description {
    /// The description as `(field, value)` pairs, the fields with no value left out.
    fn fields(&self) -> Vec<(&'static str, String)> {
        let mut fields = vec![("chat_template", self.chat_template.to_string())];
        let text = [("name", &self.name), ("architecture", &self.architecture), ("quantization", &self.quantization)];
        fields.extend(text.into_iter().filter_map(|(k, v)| v.clone().map(|v| (k, v))));
        let text = [("projector", &self.projector)];
        fields.extend(text.into_iter().filter_map(|(k, v)| v.clone().map(|v| (k, v))));
        fields.extend(self.kind.map(|k| ("kind", k.name().to_string())));
        let numbers = [("parameters", self.parameters), ("context", self.context), ("width", self.width)];
        fields.extend(numbers.into_iter().filter_map(|(k, v)| v.map(|v| (k, v.to_string()))));
        fields.extend(self.general_type.clone().map(|v| ("general_type", v)));
        fields
    }

    /// The description `tags` hold, when they hold one of this version.
    fn from_tags(tags: &tenstag::Tags) -> Option<Description> {
        let value = |field: &str| tags.value(field).map(str::to_string);
        tags.has(DESCRIBED).then(|| Description {
            name: value("name"),
            architecture: value("architecture"),
            parameters: value("parameters").and_then(|v| v.parse().ok()),
            quantization: value("quantization"),
            context: value("context").and_then(|v| v.parse().ok()),
            chat_template: value("chat_template").as_deref() == Some("true"),
            general_type: value("general_type"),
            width: value("width").and_then(|v| v.parse().ok()),
            projector: value("projector"),
            kind: value("kind").as_deref().and_then(Kind::parse),
        })
    }
}

/// tensrun's description of `entry`, from its tags, when it has one of this version.
fn description(library: &mut Library, entry: &Entry) -> Option<Description> {
    Description::from_tags(&library.tags(entry).ok()?)
}

/// Describes, with tenslib, every model that has no description of this version, and tags it with what it read. Only
/// the first run after a model appears or changes reads it (tags follow the model's contents, by tenstag's
/// fingerprint).
fn describe_all(library: &mut Library) {
    for entry in library.entries().to_vec() {
        if description(library, &entry).is_some() {
            continue;
        }
        let Some(description) = describe(&entry) else { continue };
        let mut tags: Vec<String> = description.fields().into_iter().map(|(k, v)| format!("{k}={v}")).collect();
        tags.push(DESCRIBED.to_string());
        for tag in tags {
            // A value tenstag refuses (a control character in a model's name, say) is left out; the rest is kept.
            if let Err(e) = library.tag(&entry, &tag) {
                log::info!("{}: {tag}: not kept ({e})", entry.id);
            }
        }
    }
}

/// What tenslib reads of `entry`; leniently, as a listing shows what can be read (loading a model still applies
/// the strict rules).
fn describe(entry: &Entry) -> Option<Description> {
    let options = ReadOptions { policy: ReadPolicy::Lenient, ..ReadOptions::default() };
    match entry.format {
        Format::Gguf => describe_gguf(&entry.files(), &options),
        Format::HfDirectory => describe_directory(&entry.path, &options),
        // Other formats (Ollama's safetensors models, single safetensors files, checkpoints, diffusers pipelines,
        // adapters) are not models tensrun opens, so it describes none of them.
        _ => None,
    }
}

fn elements(shape: &[u64]) -> u64 {
    shape.iter().product()
}

/// What `path` (a model resolved by [`resolve_parts`], with its `parts`) is, read from its header as for the tags:
/// for `/model`.
pub fn describe_path(path: &Path, parts: &[PathBuf]) -> Option<Description> {
    let options = ReadOptions { policy: ReadPolicy::Lenient, ..ReadOptions::default() };
    if path.is_dir() {
        return describe_directory(path, &options);
    }
    let files = if parts.is_empty() { split_parts(path) } else { parts.to_vec() };
    describe_gguf(&files, &options)
}

/// A GGUF file's parts, by the names of a split set (`-00001-of-00003.gguf`: five digits each, as split files are
/// named), else the file alone. A count of any other width is not a split set's, so a name cannot ask for more than
/// 99999 parts.
fn split_parts(path: &Path) -> Vec<PathBuf> {
    let name = path.to_string_lossy();
    let Some(stem) = name.strip_suffix(".gguf") else { return vec![path.to_path_buf()] };
    let Some((prefix, of)) = stem.rsplit_once("-of-") else { return vec![path.to_path_buf()] };
    let five = of.len() == 5 && of.bytes().all(|b| b.is_ascii_digit());
    let (Some(head), Ok(count @ 1..)) = (prefix.strip_suffix("-00001").filter(|_| five), of.parse::<u32>()) else {
        return vec![path.to_path_buf()];
    };
    (1..=count).map(|i| PathBuf::from(format!("{head}-{i:05}-of-{of}.gguf"))).collect()
}

/// `files` are a GGUF model's parts in order (one for a file that is not split).
fn describe_gguf(files: &[PathBuf], options: &ReadOptions) -> Option<Description> {
    let file = tenslib::formats::read_file(files.first()?, options).ok()?;
    let meta = &file.metadata;
    let text = |key: &str| meta.get(key).and_then(|v| v.as_str()).map(str::to_string);
    let architecture = text("general.architecture");
    let context = architecture.as_ref().and_then(|a| meta.get(&format!("{a}.context_length"))).and_then(|v| v.as_u64());
    // general.file_type is a code; it is kept by its usual name (Q4_K_M, ...), without "MOSTLY_".
    let quantization = meta
        .get("general.file_type")
        .and_then(|v| v.as_u64())
        .and_then(tenslib::model::file_type_name)
        .map(str::to_string);
    // A split model's tensors are spread over its parts.
    let mut parameters: u64 = file.tensors.iter().map(|t| elements(&t.shape)).sum();
    for part in files.iter().skip(1) {
        let part = tenslib::formats::read_file(part, options).ok()?;
        parameters += part.tensors.iter().map(|t| elements(&t.shape)).sum::<u64>();
    }
    // A projector file says what it gives a model (its clip.vision.projection_dim is the language model's width) and
    // what kind of tower it is.
    let width = (architecture.as_ref().and_then(|a| meta.get(&format!("{a}.embedding_length"))))
        .or_else(|| meta.get("clip.vision.projection_dim"))
        .and_then(|v| v.as_u64());
    let chat_template = meta.get("tokenizer.chat_template").is_some();
    // What it is for, from what the file holds: a drafter's own form, an encoder (a reranker with its classification
    // head), a language model whose file says how it pools (`pooling_type`, 4 being rank), else a language model.
    let pooling = architecture.as_ref().and_then(|a| meta.get(&format!("{a}.pooling_type"))).and_then(|v| v.as_u64());
    let kind = if tenslib::model::MtpHead::is_head_file(&file)
        || tenslib::model::Assistant::is_assistant(&file)
        || tenslib::model::Dspark::is_dflash(&file)
    {
        Kind::Draft
    } else if tenslib::encoder::Encoder::is_encoder(&file) {
        if file.tensor("cls.output.weight").is_some() { Kind::Reranker } else { Kind::Embedding }
    } else if let Some(pooling) = pooling {
        if pooling == 4 { Kind::Reranker } else { Kind::Embedding }
    } else if chat_template {
        Kind::Chat
    } else {
        Kind::Text
    };
    Some(Description {
        name: text("general.name"),
        architecture,
        parameters: Some(parameters),
        quantization,
        context,
        chat_template,
        general_type: text("general.type"),
        width,
        projector: text("clip.vision.projector_type").or_else(|| text("clip.projector_type")),
        kind: Some(kind),
    })
}

fn describe_directory(path: &Path, options: &ReadOptions) -> Option<Description> {
    let dir = HfDirectory::open(path).ok()?;
    let config = &dir.config;
    // Multimodal configs keep the language model's settings under text_config.
    let field = |key: &str| config.get(key).or_else(|| config.get("text_config").and_then(|t| t.get(key)));
    // model_type ("qwen3", "gemma3_text") reads like a GGUF file's general.architecture; the class name is the
    // fallback.
    let architecture =
        config["model_type"].as_str().or_else(|| config["architectures"][0].as_str()).map(str::to_string);
    let dtype = field("torch_dtype").or_else(|| field("dtype")).and_then(|v| v.as_str()).map(|d| match d {
        "bfloat16" => "BF16".to_string(),
        "float16" => "F16".to_string(),
        "float32" => "F32".to_string(),
        other => other.to_string(),
    });
    let mut parameters = 0;
    for weights in &dir.weight_files {
        parameters +=
            tenslib::formats::read_file(weights, options).ok()?.tensors.iter().map(|t| elements(&t.shape)).sum::<u64>();
    }
    let template = path.join("chat_template.jinja").is_file()
        || dir
            .tokenizer_config
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .is_some_and(|t| t.contains("\"chat_template\""));
    // What it is for: a drafter (a Gemma 4 assistant), an encoder (a sequence classifier reranks), a sentence-transformers
    // model (`config_sentence_transformers.json`: a CrossEncoder scores pairs, any other pools into embeddings), else a
    // language model.
    let class = config["architectures"][0].as_str().unwrap_or_default();
    let sentence_transformers = std::fs::read_to_string(path.join("config_sentence_transformers.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    let kind = if config["model_type"].as_str() == Some("gemma4_assistant") {
        Kind::Draft
    } else if tenslib::encoder::is_directory_encoder(path) {
        if class.ends_with("ForSequenceClassification") { Kind::Reranker } else { Kind::Embedding }
    } else if let Some(st) = sentence_transformers {
        if st["model_type"].as_str() == Some("CrossEncoder") { Kind::Reranker } else { Kind::Embedding }
    } else if path.join("modules.json").is_file() {
        Kind::Embedding
    } else if template {
        Kind::Chat
    } else {
        Kind::Text
    };
    Some(Description {
        name: None,
        architecture,
        parameters: Some(parameters),
        quantization: dtype,
        context: field("max_position_embeddings").and_then(|v| v.as_u64()),
        chat_template: template,
        general_type: None,
        width: field("hidden_size").and_then(|v| v.as_u64()),
        projector: None,
        kind: Some(kind),
    })
}

/// Leaves out of what the library lists the files that are not models: tenstag lists every GGUF file (projectors,
/// draft models and importance matrices too, as it does not decide from a name what a file is), and what a file is,
/// tensrun reads in its header (`general.type`) and keeps as a tag; where a store's own records give a file a role
/// (a model's projector, in the manifests of Ollama, Docker, Jan and other stores) that says it too.
/// So a name like "gemma" means the model and not its projector, and a listing shows models.
///
/// Only models of `kinds` are kept (a model whose kind could not be read is kept: asking for it says what is wrong).
///
/// Returns the projector files found, with their descriptions, which a model's projector is looked for among.
fn models_only(library: &mut Library, kinds: &[Kind]) -> Vec<(PathBuf, Description)> {
    describe_all(library);
    let (mut excluded, mut projectors) = (std::collections::HashSet::new(), Vec::new());
    for e in library.entries().to_vec() {
        let d = description(library, &e);
        let other = d.as_ref().is_some_and(|d| d.general_type.as_deref().is_some_and(|t| t != "model"));
        let unwanted = d.as_ref().and_then(|d| d.kind).is_some_and(|k| !kinds.contains(&k));
        if e.role.is_some() || other || unwanted {
            excluded.insert(e.id.clone());
        }
        if let Some(d) = d.filter(|d| d.general_type.as_deref() == Some("mmproj")) {
            projectors.push((e.path.clone(), d));
        }
    }
    library.only(move |e| {
        matches!(e.format, Format::Gguf | Format::HfDirectory | Format::Safetensors | Format::Other)
            && !excluded.contains(&e.id)
    });
    projectors
}

/// How surely a projector file is a model's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// It names the model as the model names itself, and its kind and width fit.
    Certain,
    /// Its kind and width fit, and it names another model, or none: it may be this model's (converters do not
    /// all write the same name) or another model's of the same family and width.
    Compatible,
}

/// A projector file that fits a model.
#[derive(Clone, Debug)]
pub struct Projector {
    /// The file.
    pub path: PathBuf,
    /// The model it names, and its number format.
    pub names: String,
    pub quantization: String,
    /// How surely it is the model's.
    pub fit: Fit,
}

/// The kind of vision tower that goes with a language model's architecture (a GGUF file's `general.architecture`,
/// or a directory's `model_type`).
fn tower_of(architecture: &str) -> Option<&'static str> {
    match architecture {
        "qwen35" | "qwen35moe" | "qwen3_5" | "qwen3_5_moe" | "qwen3vl" | "qwen3_vl" | "qwen4exp" => {
            Some("qwen3vl_merger")
        }
        "qwen2vl" | "qwen2_5_vl" => Some("qwen2.5vl_merger"),
        "gemma4" => Some("gemma4v"),
        "nemochonk" => Some("pixtral"),
        _ => None,
    }
}

/// A model's name for comparing: as written, whatever the case.
fn same_name(a: &str, b: &str) -> bool {
    !a.is_empty() && a.eq_ignore_ascii_case(b)
}

/// Number formats from the most precise: a tower is small beside its model, so the most precise at hand is used.
fn precision(quantization: &str) -> usize {
    // (A file all of 32-bit floats is labelled ALL_F32.)
    let label = quantization.to_ascii_uppercase();
    let label = label.strip_prefix("ALL_").unwrap_or(&label);
    ["F32", "BF16", "F16", "Q8_0"].iter().position(|q| label == *q).unwrap_or(4)
}

/// The projector files in `folder` with what their headers say: GGUF files whose name starts with `mmproj`,
/// in any case, the name tenstag knows a projector by (and leaves out of its models for).
///
/// For a model outside every store tenstag reads (a path given to `-m`): its folder, where publishers put a
/// model's projector. Where tenstag lists the file, [`models_only`] has it already.
fn projectors_in(folder: &Path) -> Vec<(PathBuf, Description)> {
    let options = ReadOptions { policy: ReadPolicy::Lenient, ..ReadOptions::default() };
    let mut files: Vec<PathBuf> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| {
            let name = path.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            name.starts_with("mmproj") && name.ends_with(".gguf")
        })
        .collect();
    files.sort();
    files
        .into_iter()
        .filter_map(|path| describe_gguf(std::slice::from_ref(&path), &options).map(|d| (path, d)))
        .filter(|(_, d)| d.general_type.as_deref() == Some("mmproj"))
        .collect()
}

/// Of `candidates` (projector files and their descriptions), those that fit `model` (its description, and the
/// name of its folder for a model that names itself nowhere; `at` is where the model is): the ones surely its own
/// first, those in its own folder before others, each group from the most precise number format.
fn fitting(
    model: &Description,
    fallback_name: &str,
    candidates: &[(PathBuf, Description)],
    at: &Path,
) -> Vec<Projector> {
    let Some(tower) = model.architecture.as_deref().and_then(tower_of) else { return Vec::new() };
    let name = model.name.as_deref().unwrap_or(fallback_name);
    let mut found: Vec<Projector> = candidates
        .iter()
        .filter(|(_, d)| d.projector.as_deref() == Some(tower) && d.width.is_some() && d.width == model.width)
        .map(|(path, d)| {
            let names = d.name.clone().unwrap_or_default();
            let quantization = d.quantization.clone().unwrap_or_default();
            let fit = if same_name(&names, name) { Fit::Certain } else { Fit::Compatible };
            Projector { path: path.clone(), names, quantization, fit }
        })
        .collect();
    let home = if at.is_dir() { Some(at) } else { at.parent() };
    found.sort_by_key(|p| (p.fit != Fit::Certain, p.path.parent() != home, precision(&p.quantization), p.path.clone()));
    found
}

/// The folder a model's projector files are looked for in, and the model's name where it names itself nowhere:
/// a GGUF file's folder; for a model directory the directory itself, named `Qwen3.5-0.8B@<revision>` or so.
fn projector_folder(path: &Path) -> (PathBuf, String) {
    if !path.is_dir() {
        return (path.parent().map(Path::to_path_buf).unwrap_or_default(), String::new());
    }
    let folder = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    (path.to_path_buf(), folder.split('@').next().unwrap_or_default().to_string())
}

/// Every projector file tenstag lists, with what its header says (kept as tags, so each is read once), and those
/// in `folder`, which a store tenstag does not scan may hold; and in the one above it for a model in several files
/// (`parted`).
fn known_projectors(folder: &Path, parted: bool) -> Vec<(PathBuf, Description)> {
    let mut found = match library() {
        Ok(mut library) => models_only(&mut library, ANY_KIND),
        Err(_) => Vec::new(),
    };
    // A model in several files is often in a folder of its own, and its projector one above it, with the other formats'
    // folders (unsloth's repositories on Hugging Face).
    let above = if parted { folder.parent() } else { None };
    for (path, d) in [Some(folder), above].into_iter().flatten().flat_map(projectors_in) {
        if !found.iter().any(|(known, _)| known == &path) {
            found.push((path, d));
        }
    }
    found
}

/// The projector of a model directory that holds its own vision tower (Qwen3.5, Gemma 4 as Hugging Face publishes
/// them): the directory itself, whose weights tenslib makes a projector of in memory.
fn own_tower(path: &Path) -> Option<Projector> {
    tenslib::vision::has_tower(path).then(|| Projector {
        path: path.to_path_buf(),
        names: describe_path(path, &[]).and_then(|d| d.name).unwrap_or_default(),
        quantization: "the model's own directory".to_string(),
        fit: Fit::Certain,
    })
}

/// The projectors that fit the model at `path`: its own directory's tower where it has one, then the projector files
/// ([`fitting`]) among those tenstag lists in any store (a model's own store keeps its projector with it, and one
/// stored apart is found as well) and in the model's folder.
pub fn projectors(path: &Path, parts: &[PathBuf]) -> Vec<Projector> {
    let Some(model) = describe_path(path, parts) else { return Vec::new() };
    let (folder, name) = projector_folder(path);
    let mut found =
        fitting(&model, &name, &known_projectors(&folder, parts.len() > 1 || split_parts(path).len() > 1), path);
    if let Some(own) = own_tower(path) {
        found.insert(0, own);
    }
    found
}

/// The projector file to use for the model at `path` when none was given: the best of those surely its own
/// (`Ok(Some)`), or none where no file fits (`Ok(None)`). Where files fit but none surely, nothing is guessed: with
/// `ask`, at a terminal, the person chooses among them; else the error lists them for `--mmproj`.
///
/// # Errors
///
/// A message for the user: only uncertain projectors and nobody to ask (or nobody chose).
pub fn projector_for(path: &Path, parts: &[PathBuf], ask: bool) -> Result<Option<Projector>, String> {
    let found = projectors(path, parts);
    match found.first() {
        None => Ok(None),
        Some(best) if best.fit == Fit::Certain => Ok(Some(best.clone())),
        Some(_) => {
            let mut list = String::new();
            for (i, p) in found.iter().enumerate() {
                let names = if p.names.is_empty() { "no model".to_string() } else { p.names.clone() };
                let _ = writeln!(list, "  {}  {} ({}, made for {names})", i + 1, p.path.display(), p.quantization);
            }
            if !(ask && can_ask()) {
                return Err(format!(
                    "no projector file here is surely this model's; these fit its kind and width and may be:\n{list}\
                     give the right one with --mmproj"
                ));
            }
            eprint!("No projector file here is surely this model's. These fit its kind and width:\n{list}");
            let mut editor = rustyline::DefaultEditor::new().map_err(|e| format!("cannot open the terminal: {e}"))?;
            match editor.readline("projector (a number; Enter for none): ") {
                Ok(line) => match line.trim().parse::<usize>() {
                    Ok(n) if (1..=found.len()).contains(&n) => Ok(Some(found[n - 1].clone())),
                    _ => Err("no projector chosen: give one with --mmproj".to_string()),
                },
                Err(_) => Err("no projector chosen: give one with --mmproj".to_string()),
            }
        }
    }
}

/// Gives `session` the projector of the model at `path` where it has none and one is surely the model's (or, with
/// `ask`, the person chooses one): for a picture given without `--mmproj`. Says which file it took. Returns whether
/// the session takes pictures now.
///
/// # Errors
///
/// As [`projector_for`], and the projector file's own errors.
pub fn attach_projector(
    session: &mut tenslib::session::Session,
    path: &Path,
    parts: &[PathBuf],
    ask: bool,
) -> Result<bool, String> {
    if session.takes_pictures() {
        return Ok(true);
    }
    let Some(projector) = projector_for(path, parts, ask)? else { return Ok(false) };
    session.attach_projector(&projector.path).map_err(|e| e.to_string())?;
    if !crate::logging::quiet() {
        eprintln!(
            "{}",
            crate::style::dim(&format!(
                "pictures: using the projector {} ({})",
                projector.path.display(),
                projector.quantization
            ))
        );
    }
    Ok(true)
}

/// The library over tenstag's locations.
fn library() -> Result<Library, String> {
    let mut library = Library::open_as(OWNER, VERSION).map_err(|e| e.to_string())?;
    // tenstag lists every model it finds and leaves what each is for to the program. tensrun runs
    // language models: its listings, searches and names cover the forms those come in, and leave out an image
    // tool's checkpoints, pipelines and adapters. (`Other` is a model a store keeps in a form tensrun cannot
    // open, such as Ollama's safetensors models: listed, so that asking for one says why.)
    library.only(|e| matches!(e.format, Format::Gguf | Format::HfDirectory | Format::Safetensors | Format::Other));
    Ok(library)
}

/// What `chat` opens: GGUF files and Hugging Face model directories.
pub const CHAT_FORMATS: &[Format] = &[Format::Gguf, Format::HfDirectory];

/// What `inspect` reads: those, and single safetensors files.
pub const INSPECT_FORMATS: &[Format] = &[Format::Gguf, Format::HfDirectory, Format::Safetensors];

/// The path of the model `name` names, in one of the `accepted` formats and of the `kinds` the command uses (a name of
/// words, a nickname or an id means none of the others; a path is taken as given), downloading a Hugging Face
/// repository that is not on this machine when `download` allows it.
///
/// # Errors
///
/// A message for the user: nothing found, several models found, a format the command does not read, a repository
/// not downloaded, a failed download.
pub fn resolve(name: &str, download: bool, accepted: &[Format], kinds: &[Kind]) -> Result<PathBuf, String> {
    resolve_parts(name, download, accepted, kinds).map(|(path, _)| path)
}

/// As [`resolve`], with the files of a split GGUF model whose parts its store does not name by the split suffix
/// (`-00001-of-00003`; Ollama's blobs, in order; tenslib reads them as one model: `SessionOptions::parts`); empty for any other model, whose
/// parts, if any, tenslib finds by their names.
///
/// # Errors
///
/// As for [`resolve`].
pub fn resolve_parts(
    name: &str,
    download: bool,
    accepted: &[Format],
    kinds: &[Kind],
) -> Result<(PathBuf, Vec<PathBuf>), String> {
    resolve_found(name, download, accepted, kinds).map(|(_, path, parts)| (path, parts))
}

/// As [`resolve_parts`], with the id of the model found where tenstag lists it (`None` for a Hugging Face repository,
/// which names its file itself): a name that means that model alone, also where the person chose it from a list.
///
/// # Errors
///
/// As for [`resolve`].
pub fn resolve_found(
    name: &str,
    download: bool,
    accepted: &[Format],
    kinds: &[Kind],
) -> Result<(Option<String>, PathBuf, Vec<PathBuf>), String> {
    let mut library = library()?;
    // A Hugging Face repository is looked up and fetched by tenslib's hub module: a copy already downloaded is
    // used as it is (the owner's choice: a model here opens without a network), else the Hub is asked which file
    // the name means. `tensrun pull` asks the Hub first, to bring a copy up to date.
    if let Some(hub) = repository(&mut library, name) {
        let env = Environment::from_process();
        return match hub::locate(&hub, &env, true).map_err(|e| e.to_string())? {
            Located::Here(path) => Ok((None, path, Vec::new())),
            Located::Fetch(plan) if download => fetch(&hub, &plan, &env).map(|path| (None, path, Vec::new())),
            _ => Err(format!(
                "{hub} is not on this machine: download it with `tensrun pull -m {hub}`, or add --download"
            )),
        };
    }
    // A name of a few words is searched for in tensrun's descriptions too, which are made the first time; and
    // tenstag lists every GGUF file, a projector among them, so that a name means the model and not its projector.
    if !Path::new(name).exists() {
        models_only(&mut library, kinds);
    }
    let entry = match library.resolve(name) {
        // Several models match: the person chooses among them at a terminal; elsewhere the error lists them.
        Err(tenstag::Error::Ambiguous { candidates, .. }) if can_ask() => match pick("", Some(&candidates), kinds)? {
            Some(id) => library.resolve(&id).map_err(|e| e.to_string())?,
            None => return Err("no model chosen".to_string()),
        },
        other => other.map_err(|e| e.to_string())?,
    };
    if !accepted.contains(&entry.format) {
        let what = if entry.note.is_empty() { format!("a {:?} model", entry.format) } else { entry.note.clone() };
        let reads = if accepted.contains(&Format::Safetensors) {
            "GGUF files, safetensors files and Hugging Face model directories"
        } else {
            "GGUF files and Hugging Face model directories"
        };
        return Err(format!("{}: {what}; this command reads {reads}", entry.id));
    }

    if entry.id != name && Path::new(name) != entry.path && !crate::logging::quiet() {
        eprintln!("{}", crate::style::dim(&format!("{name}: {} ({})", entry.id, entry.path.display())));
    }
    Ok((Some(entry.id), entry.path, entry.parts))
}

/// A model on this machine that `tensrun serve` can be asked for ([`served`], [`find`]).
#[derive(Clone, Debug)]
pub struct Served {
    /// Its id, what a request names it by and `GET /v1/models` lists.
    pub id: String,
    /// What is opened, and the parts of a split model a store names otherwise ([`resolve_parts`]).
    pub path: PathBuf,
    pub parts: Vec<PathBuf>,
    /// What tensrun read of it, where it could.
    pub kind: Option<Kind>,
    pub parameters: Option<u64>,
    pub context: Option<u64>,
    /// Its size on disk.
    pub bytes: u64,
}

impl Served {
    fn of(library: &mut Library, entry: &Entry) -> Served {
        let d = description(library, entry).unwrap_or_default();
        Served {
            id: entry.id.clone(),
            path: entry.path.clone(),
            parts: entry.parts.clone(),
            kind: d.kind,
            parameters: d.parameters,
            context: d.context,
            bytes: entry.bytes,
        }
    }
}

/// What a server's request for a model by name finds ([`find`]).
#[derive(Debug)]
pub enum Lookup {
    /// The model.
    Found(Served),
    /// No model of the kinds asked for has the name.
    NotFound,
    /// Several do: their ids.
    Ambiguous(Vec<String>),
    /// The name cannot be taken (a path), or the models could not be listed.
    Refused(String),
}

/// Every model on this machine of `kinds` that tensrun opens, for a server's list of what it can be asked for.
///
/// # Errors
///
/// A message when the configuration cannot be read.
pub fn served(kinds: &[Kind]) -> Result<Vec<Served>, String> {
    let mut library = library()?;
    models_only(&mut library, kinds);
    let entries: Vec<Entry> = library.entries().iter().filter(|e| CHAT_FORMATS.contains(&e.format)).cloned().collect();
    Ok(entries.iter().map(|e| Served::of(&mut library, e)).collect())
}

/// The model of `kinds` that `name` names, for a server's request: a nickname, an id, a repository the Hugging Face
/// cache holds, or words. It never asks and never downloads, and a path is not taken (a request may come from another
/// machine, and is not given this one's files).
pub fn find(name: &str, kinds: &[Kind]) -> Lookup {
    if Path::new(name).is_absolute() || Path::new(name).exists() {
        return Lookup::Refused(format!("{name:?} is a path: a request names a model as GET /v1/models lists it"));
    }
    let mut library = match library() {
        Ok(library) => library,
        Err(e) => return Lookup::Refused(e),
    };
    models_only(&mut library, kinds);
    match library.resolve(name) {
        Ok(entry) if CHAT_FORMATS.contains(&entry.format) => Lookup::Found(Served::of(&mut library, &entry)),
        Ok(entry) => Lookup::Refused(format!("{}: not a model tensrun opens ({})", entry.id, entry.note)),
        Err(tenstag::Error::NotFound { .. }) => Lookup::NotFound,
        Err(tenstag::Error::Ambiguous { candidates, .. }) => Lookup::Ambiguous(candidates),
        Err(e) => Lookup::Refused(e.to_string()),
    }
}

/// The Hugging Face repository `name` means, if it means one: after its nicknames (tenstag's configuration), a name
/// that is not an existing path, not the exact id of a model in another store, and reads as
/// `org/name[:quant | :path/file][@revision]`. The order is tenstag's for its names (paths, nicknames and other
/// stores' ids first), so that every other name means what it meant before tensrun took the downloads over.
fn repository(library: &mut Library, name: &str) -> Option<HubRef> {
    let mut target = name.to_string();
    for _ in 0..4 {
        match library.locations().names.get(&target) {
            Some(next) => target = next.clone(),
            None => break,
        }
    }
    if Path::new(&target).exists()
        || library.entries().iter().any(|e| e.hub.is_none() && e.id.eq_ignore_ascii_case(&target))
    {
        return None;
    }
    HubRef::parse(&target)
}

/// Where a model is downloaded to: the Hugging Face cache.
pub fn download_folder() -> PathBuf {
    hub::hub_cache(&Environment::from_process()).0
}

/// Whether the Hugging Face repository `name` is already on this machine. Asks no server.
pub fn is_here(name: &str) -> bool {
    HubRef::parse(name).is_some_and(|hub| hub::cached(&hub, &Environment::from_process()).is_some())
}

/// Runs `tensrun pull`: downloads a Hugging Face repository's model into the cache, and prints where it is.
///
/// # Errors
///
/// A message for the user when `name` is not a repository id or the download fails.
pub fn pull(name: &str) -> Result<String, String> {
    let hub = HubRef::parse(name).ok_or_else(|| {
        format!("{name:?} is not a Hugging Face repository id (organisation/name[:quant][@revision])")
    })?;
    let env = Environment::from_process();
    let path = match hub::locate(&hub, &env, false).map_err(|e| e.to_string())? {
        Located::Here(path) => {
            if !crate::logging::quiet() {
                eprintln!("{hub} is already on this machine");
            }
            path
        }
        Located::Fetch(plan) => fetch(&hub, &plan, &env)?,
        _ => return Err(format!("{hub}: tenslib found it in a way this tensrun does not know")),
    };
    Ok(format!("{}\n", path.display()))
}

fn fetch(hub: &HubRef, plan: &Plan, env: &Environment) -> Result<PathBuf, String> {
    let quiet = crate::logging::quiet();
    if !quiet {
        eprintln!("Downloading {hub}\n  into {}", hub::hub_cache(env).0.display());
    }
    let mut shown = Instant::now();
    let mut progress = |p: Progress<'_>| match p {
        _ if quiet => {}
        Progress::Have { file } => eprintln!("  {file}: already downloaded"),
        Progress::Receiving { file, done, total } => {
            if shown.elapsed().as_millis() >= 250 {
                shown = Instant::now();
                let total =
                    total.map_or(String::new(), |t| format!(" of {} MiB ({}%)", t >> 20, done * 100 / t.max(1)));
                eprint!("\r  {file}: {} MiB{total}   ", done >> 20);
                let _ = std::io::stderr().flush();
            }
        }
        Progress::Checking { file, done, total } => {
            if shown.elapsed().as_millis() >= 250 {
                shown = Instant::now();
                eprint!("\r  {file}: checking it arrived undamaged, {}%   ", done * 100 / total.max(1));
                let _ = std::io::stderr().flush();
            }
        }
        Progress::Received { file } => eprintln!("\r  {file}: done{}", " ".repeat(30)),
        _ => {}
    };
    hub::Hub::with_user_agent(env, &format!("tensrun/{}", env!("CARGO_PKG_VERSION")))
        .fetch(plan, &mut progress)
        .map_err(|e| e.to_string())
}

/// Who added a configuration's location and when, in words: "added by tensrun, 2026-11-24".
fn added(location: &Location) -> String {
    let who = match location.added_by.as_deref() {
        Some(OWNER) => "added by tensrun".to_string(),
        Some(other) => format!("added by {other}"),
        None => "in the configuration file, added by hand".to_string(),
    };
    // The day is enough for a person; tenstag gives a date or a date and time in UTC.
    match &location.added {
        Some(when) => format!("{who}, {}", when.split('T').next().unwrap_or(when)),
        None => who,
    }
}

/// The places models are looked for, a line each, for `tensrun models -v`: where each comes from, who added those of
/// the configuration file and when, and how to change them.
fn places(locations: &Locations) -> String {
    let mut out = String::new();
    let config = locations.config_path();
    let exists = if config.is_file() { "" } else { " (not written yet)" };
    let _ = writeln!(out, "configuration: {}{exists}", config.display());
    let _ = writeln!(out, "fingerprints and tags are cached in {}", locations.cache.display());
    for l in &locations.read {
        let absent = if l.path.is_dir() { "" } else { " (absent)" };
        // A folder of the person's own is "a folder"; a store is named by tenstag (`what`).
        let own = l.kind == tenstag::Kind::Directory && l.source != Source::Default;
        let what = if own { "a folder" } else { l.what.as_str() };
        let source = match l.source {
            Source::Config => added(l),
            Source::Environment if own => "from TENSTAG_PATH".to_string(),
            Source::Environment => "from the environment".to_string(),
            Source::Program => "tensrun's own".to_string(),
            _ => "built in".to_string(),
        };
        let _ = writeln!(out, "reads {what} [{source}]: {}{absent}", l.path.display());
    }
    if locations.read.iter().any(|l| l.source == Source::Default) {
        let _ = writeln!(out, "change with `tensrun models --add <dir>`, `--remove <dir>` or `--defaults off`");
    } else {
        let off: Vec<String> = locations.default_locations().iter().map(|l| l.what.clone()).collect();
        let _ = writeln!(out, "the built-in places are off; `tensrun models --defaults on` would also read:");
        let _ = writeln!(out, "  {}", off.join(", "));
    }
    out
}

/// `path` as people write it. On Windows `canonicalize` gives the verbatim form (`\\?\C:\models`,
/// `\\?\UNC\server\share\models`), which works but is not what anyone types and is what the configuration file and the
/// messages would then show: the ordinary form (`C:\models`, `\\server\share\models`) where it names the same folder.
/// A path longer than the ordinary form allows (260 characters) keeps the verbatim form, which it needs.
fn plain(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if text.len() < 260 {
            if let Some(share) = text.strip_prefix(r"\\?\UNC\") {
                return PathBuf::from(format!(r"\\{share}"));
            }
            if let Some(rest) = text.strip_prefix(r"\\?\")
                && let [letter, b':', b'\\', ..] = rest.as_bytes()
                && letter.is_ascii_alphabetic()
            {
                return PathBuf::from(rest);
            }
        }
    }
    path
}

/// Whether two paths name one folder: the same after links are resolved, or as written when they cannot be.
fn same_folder(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Runs `tensrun models --add`, `--remove` and `--defaults`: changes tenstag's configuration file, which keeps
/// every other line as the person wrote it. A folder that
/// tensrun did not add is removed only after the person says so (`yes`, or an answer at the terminal).
///
/// # Errors
///
/// A message for the user: a folder that is not one, a configuration tenstag refuses to change, a removal not
/// confirmed.
pub fn change_stores(args: &crate::cli::ModelsArgs) -> Result<String, String> {
    let locations = Locations::load().map_err(|e| e.to_string())?;
    // Asked at the terminal; with none, nothing is removed without -y.
    let ask = |whose: &str, config: &Path| {
        if !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
            return Err(format!("{whose}: not removed without being asked; -y removes it"));
        }
        eprint!("{whose}. Remove it from {}? [y/N] ", config.display());
        let _ = std::io::stderr().flush();
        let mut answer = String::new();
        let _ = std::io::stdin().read_line(&mut answer);
        Ok(matches!(answer.trim(), "y" | "Y" | "yes"))
    };
    change(&locations, args, ask)
}

/// [`change_stores`] on `locations`, asking `ask` (who added the folder, the configuration file) before a folder
/// that tensrun did not add is removed.
fn change(
    locations: &Locations,
    args: &crate::cli::ModelsArgs,
    ask: impl FnOnce(&str, &Path) -> Result<bool, String>,
) -> Result<String, String> {
    let config = locations.config_path();
    let mut out = String::new();
    if let Some(dir) = &args.add {
        if !dir.is_dir() {
            return Err(format!("{} is not a folder", dir.display()));
        }
        let dir = plain(dir.canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?);
        match locations.add_to_config(&Location::folder(&dir), Some(OWNER)).map_err(|e| e.to_string())? {
            AddedToConfig::Added(_) => {
                let _ = writeln!(out, "added {} to {}", dir.display(), config.display());
            }
            AddedToConfig::AlreadyListed(l) => {
                let _ = writeln!(out, "{} is already listed in {} ({})", dir.display(), config.display(), added(&l));
            }
        }
    }
    if let Some(dir) = &args.remove {
        let listed = locations.read.iter().find(|l| l.source == Source::Config && same_folder(&l.path, dir));
        let Some(listed) = listed else {
            let other = locations.read.iter().find(|l| same_folder(&l.path, dir));
            let dir = dir.display();
            return Err(match other.map(|l| l.source) {
                Some(Source::Environment) => format!(
                    "{dir} is not in the configuration file: it comes from the environment (TENSTAG_PATH, or a \
                     store's own variable)"
                ),
                Some(Source::Default) => format!(
                    "{dir} is a built-in place, not in the configuration file: `tensrun models --defaults off` \
                     turns those off"
                ),
                _ => format!("{dir} is not in the configuration file ({})", config.display()),
            });
        };
        if listed.added_by.as_deref() != Some(OWNER) && !args.yes {
            // Another program's, or the person's own line: theirs to lose.
            let whose = format!("{} was not added by tensrun ({})", listed.path.display(), added(listed));
            if !ask(&whose, &config)? {
                return Err("not removed".to_string());
            }
        }
        match locations.remove_from_config(&listed.path).map_err(|e| e.to_string())? {
            Some(l) => {
                let _ = writeln!(out, "removed {} from {}", l.path.display(), config.display());
            }
            None => {
                return Err(format!("{} could not be found in {} to remove", listed.path.display(), config.display()));
            }
        }
    }
    if let Some(word) = &args.defaults {
        let on = match word.as_str() {
            "on" => true,
            "off" => false,
            other => return Err(format!("--defaults {other:?}: use on or off")),
        };
        let changed = locations.set_defaults(on).map_err(|e| e.to_string())?;
        let state = if on { "on" } else { "off" };
        let _ = writeln!(
            out,
            "the built-in places are {state}{} ({})",
            if changed { "" } else { ", as they were" },
            config.display()
        );
    }
    Ok(out)
}

/// A model of a listing: the entry, and what the table shows of it (id, architecture, parameters, number format,
/// size).
struct Row {
    /// The model's id, which names it exactly, and what a reader opens.
    id: String,
    path: PathBuf,
    /// The cells under [`HEADINGS`].
    cells: [String; 8],
}

/// A listing's columns, and whether each is a number (to the right).
const HEADINGS: [(&str, bool); 8] = [
    ("model", false),
    ("kind", false),
    ("architecture", false),
    ("params", true),
    ("quant", false),
    ("size", true),
    ("GPU", false),
    ("pictures", false),
];

/// The memory of the GPU a model runs on by default (cuda:0), where there is one this build can use.
fn gpu_memory() -> Option<u64> {
    #[cfg(feature = "cuda")]
    if tensmem::backend::cuda::unavailable_reason().is_none() {
        return tensmem::device::list_devices()
            .into_iter()
            .find(|d| d.multiprocessors.is_some())
            .and_then(|d| d.total_bytes);
    }
    None
}

/// The bytes of a model's file, or of every file in a model directory (its weights, mostly).
pub fn bytes_on_disk(path: &Path) -> u64 {
    match std::fs::metadata(path) {
        Ok(m) if m.is_dir() => std::fs::read_dir(path)
            .map(|entries| entries.flatten().map(|e| bytes_on_disk(&e.path())).sum())
            .unwrap_or(0),
        Ok(m) => m.len(),
        Err(_) => 0,
    }
}

/// Whether a model of `bytes` fits wholly on a GPU of `memory`, as a hint for a listing: its weights, and about a
/// tenth more and 1 GiB for a cache and working memory. Where it does not, it runs partly on the CPU.
fn gpu_fit(bytes: u64, memory: Option<u64>) -> &'static str {
    match memory {
        Some(memory) if bytes + bytes / 10 + (1 << 30) <= memory => "fits",
        Some(_) => "partly",
        None => "",
    }
}

/// The models matching `query` (all for an empty one), described, for a listing. A projector (GGUF general.type
/// other than model) is a side file of a model, not one to list (tenstag lists it, and leaves that to the programs
/// that read models).
fn rows(library: &mut Library, query: &str, kinds: &[Kind]) -> Vec<Row> {
    let projectors = models_only(library, kinds);
    let memory = gpu_memory();
    let mut rows = Vec::new();
    for e in library.search(query) {
        let d = description(library, &e).unwrap_or_default();
        if d.general_type.as_deref().is_some_and(|t| t != "model") {
            continue;
        }
        let params = d.parameters.map_or(String::new(), |p| format!("{:.1}B", p as f64 / 1e9));
        let quant = d.quantization.clone().unwrap_or_else(|| e.quant.clone());
        let size = format!("{:.1} GiB", e.bytes as f64 / (1u64 << 30) as f64);
        // Whether it can be shown pictures with what is on this machine: a projector file surely its own
        // ("yes"), or only ones that fit and may be ("--mmproj": the person says which).
        let (_, name) = projector_folder(&e.path);
        let own = tenslib::vision::has_tower(&e.path).then_some(Fit::Certain);
        let pictures = match own.or_else(|| fitting(&d, &name, &projectors, &e.path).first().map(|p| p.fit)) {
            Some(Fit::Certain) => "yes",
            Some(Fit::Compatible) => "--mmproj",
            None => "",
        };
        let kind = d.kind.map_or("", Kind::name).to_string();
        let gpu = gpu_fit(e.bytes, memory).to_string();
        let architecture = d.architecture.unwrap_or_default();
        let cells = [e.id.clone(), kind, architecture, params, quant, size, gpu, pictures.to_string()];
        rows.push(Row { id: e.id, path: e.path, cells });
    }
    rows
}

/// `rows` as a table with a heading: numbered from 1 for a choice (`numbered`), with each model's path (`paths`).
fn table(rows: &[&Row], numbered: bool, paths: bool) -> String {
    // A column that is empty in every row (GPU on a machine without one, pictures where none can) is left out.
    let shown: Vec<usize> =
        (0..HEADINGS.len()).filter(|&i| i == 0 || rows.iter().any(|r| !r.cells[i].is_empty())).collect();
    let w: Vec<usize> = (0..HEADINGS.len())
        .map(|i| rows.iter().map(|r| r.cells[i].len()).max().unwrap_or(0).max(HEADINGS[i].0.len()))
        .collect();
    let digits = rows.len().to_string().len();
    let line = |number: &str, c: &[&str]| {
        let mut out = if numbered { format!("{number:>digits$}  ") } else { String::new() };
        for (n, &i) in shown.iter().enumerate() {
            if n > 0 {
                out.push_str("  ");
            }
            let width = w[i];
            if HEADINGS[i].1 {
                let _ = write!(out, "{:>width$}", c[i]);
            } else {
                let _ = write!(out, "{:width$}", c[i]);
            }
        }
        out
    };
    let headings: Vec<&str> = HEADINGS.iter().map(|(h, _)| *h).collect();
    let mut out = line("", &headings).trim_end().to_string();
    out.push('\n');
    for (n, r) in rows.iter().enumerate() {
        let cells: Vec<&str> = r.cells.iter().map(String::as_str).collect();
        out.push_str(line(&(n + 1).to_string(), &cells).trim_end());
        if paths {
            let _ = write!(out, "  {}", r.path.display());
        }
        out.push('\n');
    }
    out
}

/// Runs `tensrun models`: every model found (or those matching `query`), with what it is and where; with
/// `verbose`, the locations and why each is read.
///
/// # Errors
///
/// A message for the user when the configuration cannot be read.
pub fn list(query: &[String], verbose: bool) -> Result<String, String> {
    let mut library = library()?;
    let mut out = String::new();
    if verbose {
        out.push_str(&places(library.locations()));
        out.push('\n');
    }
    let rows = rows(&mut library, &query.join(" "), ANY_KIND);
    if rows.is_empty() {
        let _ = writeln!(
            out,
            "no models found{}",
            if query.is_empty() { " (tensrun models -v lists where it looked)" } else { "" }
        );
        return Ok(out);
    }
    out.push_str(&table(&rows.iter().collect::<Vec<_>>(), false, verbose));
    Ok(out)
}

/// What a line typed at a choice of models means.
#[derive(Debug, PartialEq, Eq)]
enum Typed {
    /// This model (its place in the list shown).
    Chosen(usize),
    /// Fewer models: those the words all match (their places in the list shown).
    Narrowed(Vec<usize>),
    /// A number outside the list, or words that match none.
    Nothing,
}

/// What `line` chooses among `rows`: the model of that number (from 1), else the models whose row holds every
/// word of it, whatever the case; one such model is chosen.
fn typed(rows: &[&Row], line: &str) -> Typed {
    if let Ok(n) = line.trim().parse::<usize>() {
        return if (1..=rows.len()).contains(&n) { Typed::Chosen(n - 1) } else { Typed::Nothing };
    }
    let words: Vec<String> = line.split_whitespace().map(str::to_lowercase).collect();
    let matches: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            let text = r.cells.join(" ").to_lowercase();
            words.iter().all(|w| text.contains(w))
        })
        .map(|(i, _)| i)
        .collect();
    match matches.len() {
        0 => Typed::Nothing,
        1 => Typed::Chosen(matches[0]),
        _ => Typed::Narrowed(matches),
    }
}

/// Whether a person can be asked to choose: a terminal on both sides, and not `-q`.
pub fn can_ask() -> bool {
    use std::io::IsTerminal;
    std::io::stdin().is_terminal() && std::io::stderr().is_terminal() && !crate::logging::quiet()
}

/// The model for a `tensrun chat` given none: chosen from the list at a terminal ([`pick`]); `None` when the
/// person left the list.
///
/// # Errors
///
/// Without a terminal (or with -q): a message asking for `-m`.
pub fn pick_for_chat() -> Result<Option<String>, String> {
    if !can_ask() {
        return Err("no model given: name one with -m (`tensrun models` lists those on this machine)".to_string());
    }
    // Nothing to choose from: a first run, most likely.
    if rows(&mut library()?, "", CHAT_KINDS).is_empty() {
        return crate::start::choose(false);
    }
    pick("", None, CHAT_KINDS)
}

/// Asks the person at the terminal to choose one of the models matching `query` (all for an empty one), or of
/// `ids` when given: the list numbered, a number or words to narrow it typed, an empty line or Ctrl-C to leave.
/// Returns the id of the model chosen, `None` when the person left.
///
/// # Errors
///
/// A message for the user when no model is found, or the terminal cannot be read.
pub fn pick(query: &str, ids: Option<&[String]>, kinds: &[Kind]) -> Result<Option<String>, String> {
    let mut library = library()?;
    let mut all = rows(&mut library, query, kinds);
    if let Some(ids) = ids {
        all.retain(|r| ids.contains(&r.id));
    }
    if all.is_empty() {
        return Err("no models found (tensrun models -v lists where it looked)".to_string());
    }
    let mut editor = rustyline::DefaultEditor::new().map_err(|e| format!("cannot open the terminal: {e}"))?;
    let mut shown: Vec<&Row> = all.iter().collect();
    loop {
        eprint!("{}", table(&shown, true, false));
        let line = match editor.readline("model (a number, or words to narrow the list; Enter to leave): ") {
            Ok(line) => line,
            Err(rustyline::error::ReadlineError::Interrupted | rustyline::error::ReadlineError::Eof) => {
                return Ok(None);
            }
            Err(e) => return Err(format!("terminal error: {e}")),
        };
        if line.trim().is_empty() {
            return Ok(None);
        }
        match typed(&shown, &line) {
            Typed::Chosen(i) => return Ok(Some(shown[i].id.clone())),
            Typed::Narrowed(places) => shown = places.into_iter().map(|i| shown[i]).collect(),
            Typed::Nothing => {
                eprintln!("{}", crate::style::dim(&format!("no model in the list matches {:?}", line.trim())))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::ModelsArgs;

    /// A split set's parts are named by five-digit numbers; a count of another width is not a split set's, so a name
    /// cannot ask for a vast number of parts.
    #[test]
    fn a_split_files_parts_follow_its_name() {
        let parts =
            |name: &str| split_parts(Path::new(name)).iter().map(|p| p.display().to_string()).collect::<Vec<_>>();
        assert_eq!(
            parts("/m/x-00001-of-00003.gguf"),
            ["/m/x-00001-of-00003.gguf", "/m/x-00002-of-00003.gguf", "/m/x-00003-of-00003.gguf"]
        );
        assert_eq!(parts("/m/x.gguf"), ["/m/x.gguf"]);
        assert_eq!(parts("/m/x-00002-of-00003.gguf"), ["/m/x-00002-of-00003.gguf"]);
        for alone in [
            "/m/x-00001-of-99999999999.gguf",
            "/m/x-00001-of-3.gguf",
            "/m/x-00001-of-00000.gguf",
            "/m/x-00001-of-0x003.gguf",
        ] {
            assert_eq!(parts(alone), [alone], "{alone}");
        }
        assert_eq!(parts("/m/x-00001-of-99999.gguf").len(), 99999);
    }

    /// A new folder with `hand/` and `mine/` in it, and locations whose configuration file is `config.toml` there
    /// with `text` in it; no defaults of the machine's are read (HOME is the folder).
    /// Windows' verbatim paths are shown and written in the ordinary form where it names the same folder.
    #[cfg(windows)]
    #[test]
    fn verbatim_paths_are_written_plain() {
        assert_eq!(plain(PathBuf::from(r"\\?\C:\models")), PathBuf::from(r"C:\models"));
        assert_eq!(plain(PathBuf::from(r"\\?\UNC\server\share\m")), PathBuf::from(r"\\server\share\m"));
        assert_eq!(plain(PathBuf::from(r"C:\models")), PathBuf::from(r"C:\models"));
        let long = format!(r"\\?\C:\{}", "a".repeat(300));
        assert_eq!(plain(PathBuf::from(&long)), PathBuf::from(&long));
    }

    fn locations(text: &str) -> (PathBuf, impl Fn() -> Locations) {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("tensrun-stores-{}-{n}", std::process::id()));
        std::fs::create_dir_all(dir.join("hand")).unwrap();
        std::fs::create_dir_all(dir.join("mine")).unwrap();
        // The ordinary form, as `--add` writes folders: in Windows' verbatim form (\\?\C:\...) / is not a separator, so
        // that the configuration's DIR/hand would name one folder called "<dir>/hand".
        let dir = plain(dir.canonicalize().unwrap());
        // DIR inside a TOML string, escaped as tenstag writes one: a Windows path's backslashes would otherwise be read
        // as escapes (C:\Users is not one), and the file would not parse.
        let escaped = dir.to_string_lossy().replace('\\', "\\\\").replace('"', "\\\"");
        std::fs::write(dir.join("config.toml"), text.replace("DIR", &escaped)).unwrap();
        let vars = [
            ("HOME", dir.clone()),
            ("TENSTAG_CONFIG", dir.join("config.toml")),
            ("TENSTAG_CACHE_DIR", dir.join("cache")),
        ];
        let env = tenstag::Environment::from_map(
            vars.into_iter().map(|(k, v)| (k.to_string(), v.to_string_lossy().into_owned())).collect(),
        );
        (dir, move || Locations::load_from(env.clone()).unwrap())
    }

    fn args(add: Option<&Path>, remove: Option<&Path>, defaults: Option<&str>, yes: bool) -> ModelsArgs {
        ModelsArgs {
            words: Vec::new(),
            add: add.map(Path::to_path_buf),
            remove: remove.map(Path::to_path_buf),
            defaults: defaults.map(str::to_string),
            yes,
        }
    }

    fn never(_: &str, _: &Path) -> Result<bool, String> {
        panic!("asked")
    }

    /// At a choice of models: a number chooses, words narrow (whatever their case, in any column), one match is
    /// chosen, none says so; and the table numbers the rows it shows.
    #[test]
    fn a_line_typed_at_the_list_chooses_or_narrows() {
        let row = |id: &str, arch: &str, quant: &str| Row {
            id: id.to_string(),
            path: PathBuf::from(id),
            cells: [
                id.to_string(),
                "chat".to_string(),
                arch.to_string(),
                "0.6B".to_string(),
                quant.to_string(),
                "0.6 GiB".to_string(),
                String::new(),
                String::new(),
            ],
        };
        let all = [
            row("qwen3-0.6b-q8_0", "qwen3", "Q8_0"),
            row("qwen3.5-0.8b-q8_0", "qwen35", "Q8_0"),
            row("smollm2", "llama", "Q4_K_M"),
        ];
        let rows: Vec<&Row> = all.iter().collect();
        assert_eq!(typed(&rows, " 2 "), Typed::Chosen(1));
        assert_eq!(typed(&rows, "0"), Typed::Nothing);
        assert_eq!(typed(&rows, "4"), Typed::Nothing);
        assert_eq!(typed(&rows, "QWEN q8"), Typed::Narrowed(vec![0, 1]));
        assert_eq!(typed(&rows, "llama"), Typed::Chosen(2));
        assert_eq!(typed(&rows, "qwen35"), Typed::Chosen(1));
        assert_eq!(typed(&rows, "gemma"), Typed::Nothing);
        let shown = table(&rows[..2], true, false);
        let lines: Vec<&str> = shown.lines().collect();
        assert!(
            lines[0].starts_with("   model")
                && lines[1].starts_with("1  qwen3-0.6b-q8_0")
                && lines[2].starts_with("2  qwen3.5"),
            "{shown}"
        );
        assert!(table(&rows, false, false).starts_with("model"));
    }

    /// A folder is added as tensrun's with a date, listed as such, added once, and removed without a question; the
    /// person's own lines and comments stay.
    #[test]
    fn a_folder_is_added_as_tensruns_and_removed_without_asking() {
        let (dir, load) = locations("# notes\ndefaults = false\n\n[names]\nq = \"x\"\n");
        let mine = dir.join("mine");
        let out = change(&load(), &args(Some(&mine), None, None, false), never).unwrap();
        assert!(out.starts_with("added "), "{out}");
        let l = load();
        let listed = l.read.iter().find(|l| l.path == mine).expect("listed");
        assert_eq!((listed.source, listed.added_by.as_deref()), (Source::Config, Some(OWNER)));
        assert!(added(listed).starts_with("added by tensrun, 2"), "{}", added(listed));
        assert!(places(&l).contains("reads a folder [added by tensrun, 2"), "{}", places(&l));
        assert!(places(&l).contains("the built-in places are off"));
        let again = change(&l, &args(Some(&mine), None, None, false), never).unwrap();
        assert!(again.contains("already listed") && again.contains("added by tensrun"), "{again}");
        assert!(
            change(&l, &args(Some(&dir.join("absent")), None, None, false), never)
                .unwrap_err()
                .ends_with("is not a folder")
        );
        let out = change(&l, &args(None, Some(&mine), None, false), never).unwrap();
        assert!(out.starts_with("removed "), "{out}");
        let text = std::fs::read_to_string(dir.join("config.toml")).unwrap();
        assert!(
            text.starts_with("# notes\ndefaults = false\n")
                && text.contains("[names]\nq = \"x\"")
                && !text.contains("mine"),
            "{text}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A folder the person wrote in is removed only after a yes: asked (no keeps it), or -y; a folder that is not in
    /// the file says so; the defaults go off and on.
    #[test]
    fn a_folder_tensrun_did_not_add_is_asked_about() {
        let (dir, load) = locations("[[location]]\npath = \"DIR/hand\"\n");
        let hand = dir.join("hand");
        let no = |whose: &str, _: &Path| {
            assert!(whose.contains("was not added by tensrun (in the configuration file, added by hand)"), "{whose}");
            Ok(false)
        };
        assert_eq!(change(&load(), &args(None, Some(&hand), None, false), no).unwrap_err(), "not removed");
        assert!(load().read.iter().any(|l| l.path == hand), "kept");
        let refused = |_: &str, _: &Path| Err("no terminal".to_string());
        assert_eq!(change(&load(), &args(None, Some(&hand), None, false), refused).unwrap_err(), "no terminal");
        let out = change(&load(), &args(None, Some(&hand), None, true), never).unwrap();
        assert!(out.starts_with("removed "), "{out}");
        assert!(!load().read.iter().any(|l| l.path == hand));
        let gone = change(&load(), &args(None, Some(&hand), None, true), never).unwrap_err();
        assert!(gone.contains("is not in the configuration file"), "{gone}");

        assert!(
            change(&load(), &args(None, None, Some("off"), false), never)
                .unwrap()
                .starts_with("the built-in places are off (")
        );
        assert!(change(&load(), &args(None, None, Some("off"), false), never).unwrap().contains("off, as they were"));
        assert!(
            change(&load(), &args(None, None, Some("on"), false), never)
                .unwrap()
                .starts_with("the built-in places are on (")
        );
        assert!(change(&load(), &args(None, None, Some("maybe"), false), never).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod projector_tests {
    use super::*;

    fn model(name: &str, architecture: &str, width: u64) -> Description {
        Description {
            name: Some(name.to_string()),
            architecture: Some(architecture.to_string()),
            width: Some(width),
            ..Description::default()
        }
    }

    fn projector(file: &str, names: &str, kind: &str, width: u64, quantization: &str) -> (PathBuf, Description) {
        let d = Description {
            name: Some(names.to_string()),
            projector: Some(kind.to_string()),
            width: Some(width),
            quantization: Some(quantization.to_string()),
            general_type: Some("mmproj".to_string()),
            ..Description::default()
        };
        (PathBuf::from(file), d)
    }

    /// A projector is a model's when its kind goes with the model's architecture and its width is the model's;
    /// surely so when it names the model as the model names itself. The surely fitting come first, and of those
    /// the most precise.
    #[test]
    fn projectors_are_matched_by_kind_width_and_name() {
        let here = [
            projector("mmproj-F16.gguf", "Qwen3.5-0.8B", "qwen3vl_merger", 1024, "F16"),
            projector("mmproj-F32.gguf", "qwen3.5-0.8b", "qwen3vl_merger", 1024, "ALL_F32"),
            projector("mmproj-other.gguf", "Another 1024", "qwen3vl_merger", 1024, "F32"),
            projector("mmproj-4b.gguf", "Qwen3.5-4B", "qwen3vl_merger", 2560, "F32"),
            projector("mmproj-gemma.gguf", "Qwen3.5-0.8B", "gemma4v", 1024, "F32"),
        ];
        let found = fitting(&model("Qwen3.5-0.8B", "qwen35", 1024), "", &here, Path::new("/m/q.gguf"));
        let files: Vec<(String, Fit)> = found.iter().map(|p| (p.path.display().to_string(), p.fit)).collect();
        assert_eq!(
            files,
            [
                ("mmproj-F32.gguf".to_string(), Fit::Certain),
                ("mmproj-F16.gguf".to_string(), Fit::Certain),
                ("mmproj-other.gguf".to_string(), Fit::Compatible),
            ]
        );
        // A model that names itself nowhere (a directory) goes by its folder's name.
        let mut unnamed = model("", "qwen3_5", 1024);
        unnamed.name = None;
        assert_eq!(fitting(&unnamed, "Qwen3.5-0.8B", &here, Path::new("/m/q.gguf"))[0].fit, Fit::Certain);
        assert_eq!(fitting(&unnamed, "", &here, Path::new("/m/q.gguf"))[0].fit, Fit::Compatible);
        // A model without a vision tower's architecture, and one of another width, have none.
        assert!(fitting(&model("Qwen3.5-0.8B", "qwen3", 1024), "", &here, Path::new("/m/q.gguf")).is_empty());
        assert!(fitting(&model("Qwen3.5-0.8B", "qwen35", 1536), "", &here, Path::new("/m/q.gguf")).is_empty());
        // Qwen3-VL's projector is the same kind (its rows also carry the DeepStack features; `projection_dim` is
        // still the model's width).
        let vl =
            [projector("mmproj-Qwen3VL-8B-Instruct-F16.gguf", "Qwen3-VL-8B-Instruct", "qwen3vl_merger", 4096, "F16")];
        let found = fitting(&model("Qwen3-VL-8B-Instruct", "qwen3vl", 4096), "", &vl, Path::new("/m/q.gguf"));
        assert_eq!(found.len(), 1);
        // Qwen4's too.
        let qwen4 = [projector("mmproj-F16.gguf", "Qwen4-35B-A3B", "qwen3vl_merger", 2048, "F16")];
        let found = fitting(&model("Qwen4-35B-A3B", "qwen4exp", 2048), "", &qwen4, Path::new("/m/UD/q.gguf"));
        assert_eq!(found[0].fit, Fit::Certain);
        // Qwen2.5-VL's language model (`qwen2vl` in a GGUF file, `qwen2_5_vl` in a directory) takes its merger.
        let vl25 = [
            projector(
                "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf",
                "Qwen2.5-VL-3B-Instruct",
                "qwen2.5vl_merger",
                2048,
                "F16",
            ),
            projector("mmproj-Qwen3VL-F16.gguf", "Qwen2.5-VL-3B-Instruct", "qwen3vl_merger", 2048, "F16"),
        ];
        for architecture in ["qwen2vl", "qwen2_5_vl"] {
            let found =
                fitting(&model("Qwen2.5-VL-3B-Instruct", architecture, 2048), "", &vl25, Path::new("/m/q.gguf"));
            assert_eq!(found.len(), 1, "{architecture}");
            assert_eq!(found[0].fit, Fit::Certain);
            assert_eq!(found[0].path, Path::new("mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"));
        }
    }
}
