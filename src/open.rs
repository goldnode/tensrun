//! # Opening a model
//!
//! What `chat`, `run` and `serve` share: the options that say which model and how it runs (`cli::SessionArgs`)
//! made into tenslib's `SessionOptions` once ([`Opener::new`]), and a model opened with them, its loading shown
//! ([`Opener::open`]).
//!
//! ```text
//!   SessionArgs --Opener::new--> SessionOptions (device, mode, context, sampling, draft, template)
//!   a name --models::resolve_parts--> a file or directory --Session::open--> Session, About
//! ```

use tenslib::formats::policy::{ReadOptions, ReadPolicy};
use tenslib::sampling::{SamplerParams, UserSet};
use tenslib::session::{LoadProgress, Progress, Session, SessionOptions};

use crate::cli::{ReadArgs, SessionArgs};
use crate::repl::{About, Resolved};
use crate::{loading, models, style};

/// How model files are read: strictly by their format's rules, or leniently (`--lenient`).
pub fn read_options(args: &ReadArgs) -> ReadOptions {
    let policy = if args.lenient { ReadPolicy::Lenient } else { ReadPolicy::Strict };
    ReadOptions { policy, ..ReadOptions::default() }
}

/// A function given each step of a model's loading, beside the display.
pub type Tell = std::sync::Arc<dyn Fn(LoadProgress) + Send + Sync>;

/// The settings a model is opened with, from the command line.
pub struct Opener {
    /// Everything but the model's own parts and the loading display, which each opening adds.
    options: SessionOptions,
    /// The CPU threads the products use.
    pub threads: usize,
    download: bool,
    /// The draft model as the user named it.
    draft: Option<String>,
    template_replaced: bool,
    /// The kinds of model a name may mean ([`models::Kind`]): the command's.
    kinds: &'static [models::Kind],
    /// Whether each model learns a draft table from its replies (`--learn-drafts`), kept in [`learnt_tables_dir`].
    learn: bool,
}

impl Opener {
    /// These settings for a model that makes vectors (embeddings, scores): with the default cache (not asked for),
    /// F16, so that its vectors are the model's own; a cache asked for is kept.
    pub fn for_vectors(&self) -> Opener {
        let mut options = self.options.clone();
        if options.cache_types_preferred {
            options.cache_types = Default::default();
        }
        Opener {
            options,
            threads: self.threads,
            download: self.download,
            draft: self.draft.clone(),
            template_replaced: self.template_replaced,
            kinds: self.kinds,
            learn: self.learn,
        }
    }

    /// The settings `args` ask for. The draft model's name is resolved now (and downloaded, with --download).
    ///
    /// # Errors
    ///
    /// A message for the user: a device or mode that is not one, a template file that cannot be read, a draft
    /// model that cannot be found.
    pub fn new(args: &SessionArgs) -> Result<Self, String> {
        let device: tenslib::session::DeviceChoice = args.device.parse().map_err(|e: tenslib::Error| e.to_string())?;
        // tenslib's defaults unless --threads or --threads-batch says otherwise. It starts its thread pool at
        // the first computation, so this is early enough to take effect.
        if let Some(threads) = args.threads {
            tenslib::threads::set_threads(threads);
        }
        if let Some(threads) = args.threads_batch {
            tenslib::threads::set_wide_threads(threads);
        }
        let threads = tenslib::threads::thread_counts().0;

        let mut sampling = SamplerParams::default();
        let mut user_set = UserSet::default();
        if let Some(v) = args.temp {
            sampling.temperature = v;
            user_set.temperature = true;
        }
        if let Some(v) = args.top_k {
            sampling.top_k = v;
            user_set.top_k = true;
        }
        if let Some(v) = args.top_p {
            sampling.top_p = v;
            user_set.top_p = true;
        }
        if let Some(v) = args.min_p {
            sampling.min_p = v;
            user_set.min_p = true;
        }
        if let Some(v) = args.repeat_penalty {
            sampling.penalty_repeat = v;
            user_set.penalty_repeat = true;
        }
        if let Some(v) = args.repeat_last_n {
            sampling.penalty_last_n = v;
            user_set.penalty_last_n = true;
        }
        // These three have no key in a model file, so there is no file default to protect them from.
        if let Some(v) = args.typical_p {
            sampling.typ_p = v;
        }
        if let Some(v) = args.top_n_sigma {
            sampling.top_n_sigma = v;
        }
        if let Some(v) = args.dynatemp_range {
            sampling.dynatemp_range = v;
        }
        if let Some(v) = args.mirostat {
            sampling.mirostat = v;
            user_set.mirostat = true;
        }
        if let Some(v) = args.mirostat_tau {
            sampling.mirostat_tau = v;
            user_set.mirostat_tau = true;
        }
        if let Some(v) = args.mirostat_eta {
            sampling.mirostat_eta = v;
            user_set.mirostat_eta = true;
        }
        sampling.seed = args.seed.unwrap_or_else(|| {
            // Different each run unless --seed is given: the clock's nanoseconds are enough for that.
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
        });
        let chat_template = match &args.chat_template {
            Some(path) => Some(std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?),
            None => None,
        };
        let gpu_weight_bytes = match args.gpu_memory {
            Some(gib) if gib.is_finite() && gib >= 0.0 => Some((gib * (1u64 << 30) as f64) as u64),
            Some(gib) => return Err(format!("--gpu-memory {gib} is not an amount of memory")),
            None => None,
        };
        let expert_store = match args.expert_store.as_str() {
            "auto" => tenslib::session::ExpertStore::Auto,
            "off" => tenslib::session::ExpertStore::Off,
            gib => match gib.parse::<f64>() {
                Ok(gib) if gib.is_finite() && gib >= 0.0 => {
                    tenslib::session::ExpertStore::Bytes((gib * (1u64 << 30) as f64) as u64)
                }
                _ => return Err(format!("--expert-store {gib} is not auto, off or an amount of memory in GiB")),
            },
        };
        let learn = crate::learning::decide(args);
        let options = SessionOptions {
            read: read_options(&args.read),
            parts: Vec::new(),
            n_ctx: args.ctx,
            sampling,
            user_set,
            chat_template,
            projector: args.mmproj.clone(),
            // Pictures are sized as where the model comes from sizes them: a GGUF file's settings for a GGUF file, the
            // publisher's processor for a Hugging Face directory.
            picture_sizes: None,
            device,
            gpu_weight_bytes,
            expert_store,
            precision: match args.mode.as_str() {
                "fp4" => tenslib::model::Precision::Fast,
                mode => mode.parse::<tenslib::model::Precision>().map_err(|e| e.to_string())?,
            },
            fp4_prompts: args.mode == "fp4",
            draft: match &args.draft {
                Some(name) => {
                    let (path, parts) =
                        models::resolve_parts(name, args.download, models::CHAT_FORMATS, models::DRAFT_KINDS)?;
                    Some(tenslib::session::DraftOptions { path, parts, max_tokens: args.draft_max })
                }
                None => None,
            },
            // A draft model or the MTP block proposes where there is one; prompt lookup is then not asked for.
            lookup: (args.lookup > 0 && args.draft.is_none() && args.mtp.is_none()).then_some(args.lookup),
            mtp: args.mtp,
            cache_types: cache_types(args)?,
            // DECISION (the owner, 2026-12-09): Q8_0 keys and values by default, quietly F16 where a quantised cache
            // cannot be taken; given types are asked for as given, with tenslib's warnings. On Llama-3.1-8B the Q8_0
            // cache moves the next-token distribution by a KL divergence of 0.0005 at 16k tokens, holds twice the
            // context, and generates faster from about 4,000 tokens (50.7 against 42.1 tokens a second at 32,000) and
            // 2% slower at 1,000.
            cache_types_preferred: args.cache_type_k.is_none() && args.cache_type_v.is_none(),
            grammar_drafts: true,
            draft_tables: args.draft_table.as_deref() != Some("off"),
            draft_table: args.draft_table.as_deref().filter(|t| *t != "off").map(std::path::PathBuf::from),
            prompt_cache_bytes: 0,
            // Nothing from a chat is written to disk unless learning is on (`learning.rs`).
            prompt_cache_dir: (learn && args.prompt_cache_disk > 0.0).then(prompt_cache_dir),
            // Set for each model as it is opened (`model_identity`).
            prompt_cache_identity: String::new(),
            // Set for each model as it is opened (`learnt_table_path`).
            learn_drafts: None,
            prompt_cache_disk_bytes: if args.prompt_cache_disk.is_finite() && args.prompt_cache_disk > 0.0 {
                (args.prompt_cache_disk * f64::from(1u32 << 30)) as u64
            } else {
                0
            },
            progress: None,
        };
        Ok(Opener {
            options,
            threads,
            download: args.download,
            draft: args.draft.clone(),
            template_replaced: args.chat_template.is_some(),
            kinds: models::CHAT_KINDS,
            learn,
        })
    }

    /// A name then means a model of `kinds` alone (by default a language model: [`models::CHAT_KINDS`]).
    pub fn for_kinds(mut self, kinds: &'static [models::Kind]) -> Self {
        self.kinds = kinds;
        self
    }

    /// These settings with a prompt cache of `bytes` bytes of CPU memory (tenslib's
    /// `SessionOptions::prompt_cache_bytes`): for a server, which may go back and forth between conversations.
    pub fn with_prompt_cache(mut self, bytes: usize) -> Self {
        self.options.prompt_cache_bytes = bytes;
        self
    }

    /// The path of the model `name` names, and its parts ([`models::resolve_parts`]), downloading it when
    /// --download allows.
    ///
    /// # Errors
    ///
    /// A message for the user when the name means no model that can be opened.
    pub fn resolve(&self, name: &str) -> Result<Resolved, String> {
        models::resolve_parts(name, self.download, models::CHAT_FORMATS, self.kinds)
    }

    /// The model `name` names as an encoder (BERT: a model that makes embeddings and does not chat), when it is one;
    /// `None` for any other model, which [`Opener::open`] opens.
    ///
    /// # Errors
    ///
    /// A message for the user when the model cannot be found, or is an encoder that cannot be opened.
    pub fn open_encoder(
        &self,
        name: &str,
        resolved: Option<Resolved>,
    ) -> Result<Option<(tenslib::encoder::Encoder, About)>, String> {
        let (model, parts) = match resolved {
            Some(resolved) => resolved,
            None => self.resolve(name)?,
        };
        if !parts.is_empty() {
            return Ok(None);
        }
        // A BERT model directory is read as the GGUF file converted from it would be (llama.cpp's converter); a GGUF
        // file by its architecture.
        let encoder = if model.is_dir() {
            if !tenslib::encoder::is_directory_encoder(&model) {
                return Ok(None);
            }
            tenslib::encoder::Encoder::open(&model, &self.options.read).map_err(|e| e.to_string())?
        } else if model.extension().is_some_and(|e| e == "gguf") {
            let file = tenslib::formats::gguf::read_file(&model, &self.options.read).map_err(|e| e.to_string())?;
            if !tenslib::encoder::Encoder::is_encoder(&file) {
                return Ok(None);
            }
            tenslib::encoder::Encoder::from_file(&file, &model).map_err(|e| e.to_string())?
        } else {
            return Ok(None);
        };
        // The products of every block on the GPU where there is one (and `--device` allows): the very bits of the CPU's.
        let mut encoder = encoder;
        let device = encoder.place_on(self.options.device).map_err(|e| e.to_string())?;
        log::info!("the encoder runs on {device}");
        let about = About {
            given: name.to_string(),
            description: models::describe_path(&model, &parts),
            path: model,
            parts: 0,
            template_replaced: false,
            threads: self.threads,
            draft: None,
        };
        Ok(Some((encoder, about)))
    }

    /// Opens the model `name` names with these settings (`resolved`: what the name was resolved to, when that is
    /// known already). With `show`, its loading is shown as it goes, and then a line saying what it is and where
    /// it runs; warnings are shown either way. Returns the session and what `/model` says of it.
    ///
    /// # Errors
    ///
    /// A message for the user when the model cannot be found or opened.
    pub fn open(&self, name: &str, resolved: Option<Resolved>, show: bool) -> Result<(Session, About), String> {
        self.open_telling(name, resolved, show, None)
    }

    /// [`Opener::open`], with each step of the loading also given to `tell` (a server that says how far its
    /// loading has got).
    ///
    /// # Errors
    ///
    /// As [`Opener::open`].
    pub fn open_telling(
        &self,
        name: &str,
        resolved: Option<Resolved>,
        show: bool,
        tell: Option<Tell>,
    ) -> Result<(Session, About), String> {
        let (model, parts) = match resolved {
            Some(resolved) => resolved,
            None => self.resolve(name)?,
        };
        // The model and the draft as the user named them.
        let display = show.then(|| std::sync::Arc::new(loading::Display::new(name, self.draft.as_deref())));
        let n_parts = parts.len();
        let description = models::describe_path(&model, &parts);
        let progress = (display.is_some() || tell.is_some()).then(|| {
            let display = display.clone();
            Progress::new(move |p| {
                if let Some(display) = &display {
                    display.step(p);
                }
                if let Some(tell) = &tell {
                    tell(p);
                }
            })
        });
        // Said once, if the driver's compiling of the GPU kernels is slow (a new GPU or driver).
        crate::kernel_notice::watch(show);
        // Said once, with -v: the computer's power setting where it slows the work (Windows' Power saver plan).
        static POWER: std::sync::Once = std::sync::Once::new();
        if log::log_enabled!(log::Level::Info) {
            POWER.call_once(|| {
                if let Some(note) = crate::devices::power_note() {
                    log::info!("{note}");
                }
            });
        }
        let prompt_cache_identity = model_identity(&model, &parts);
        let learn_drafts = self.learn.then(|| learnt_table_path(&model));
        let opened = Session::open(
            &model,
            SessionOptions { parts, progress, prompt_cache_identity, learn_drafts, ..self.options.clone() },
        );
        if let Some(display) = &display {
            display.finish(opened.is_ok());
        }
        let session = opened.map_err(|e| e.to_string())?;
        for warning in session.warnings() {
            eprintln!("{} {warning}", style::warning());
        }
        // Things worth knowing that need nothing done: with -v (as info), so that a run without it shows only what
        // asks for attention.
        for note in session.notes() {
            log::info!("{note}");
        }
        if show {
            eprintln!("{}", style::dim(&summary(&session, self.threads)));
        }
        let about = About {
            given: name.to_string(),
            description,
            path: model,
            parts: n_parts,
            template_replaced: self.template_replaced,
            threads: self.threads,
            draft: self.draft.clone(),
        };
        Ok((session, about))
    }
}

/// The directory of the prompts kept on disk (`--learn`, `--prompt-cache-disk`): `$XDG_CACHE_HOME/tensrun/prompts`, else
/// `~/.cache/tensrun/prompts` (on Windows `%LOCALAPPDATA%\tensrun\prompts`).
pub fn prompt_cache_dir() -> std::path::PathBuf {
    cache_home().join("tensrun").join("prompts")
}

/// `$XDG_CACHE_HOME`, else `~/.cache`; on Windows, which sets no `HOME`, `%LOCALAPPDATA%` (the folder for a user's
/// data that is not copied between machines, as caches are).
fn cache_home() -> std::path::PathBuf {
    let set = |name: &str| std::env::var_os(name).filter(|d| !d.is_empty()).map(std::path::PathBuf::from);
    set("XDG_CACHE_HOME").unwrap_or_else(|| {
        if cfg!(windows) {
            set("LOCALAPPDATA").unwrap_or_else(std::env::temp_dir)
        } else {
            set("HOME").unwrap_or_else(std::env::temp_dir).join(".cache")
        }
    })
}

/// The directory of the draft tables learnt from use (`--learn`): `$XDG_CACHE_HOME/tensrun/draft-tables`, else
/// `~/.cache/tensrun/draft-tables` (on Windows `%LOCALAPPDATA%\tensrun\draft-tables`).
pub fn learnt_tables_dir() -> std::path::PathBuf {
    cache_home().join("tensrun").join("draft-tables")
}

/// The learnt draft table of a model: its file or directory name, and a hash of its full path so that two models of
/// one name in different places keep their own (`<name>-<hash>.tdt`).
fn learnt_table_path(model: &std::path::Path) -> std::path::PathBuf {
    let full = std::fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf());
    let name = full.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    // FNV-1a: the same in every run and on every machine.
    let hash = full
        .to_string_lossy()
        .bytes()
        .fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3));
    learnt_tables_dir().join(format!("{name}-{:08x}.tdt", hash as u32))
}

/// What the prompts kept on disk are kept for: the model's files (their full paths, sizes and times of
/// modification, so that a file changed or replaced is another model) and this tensrun's version. tenslib adds how
/// the model runs.
fn model_identity(model: &std::path::Path, parts: &[std::path::PathBuf]) -> String {
    let mut out = format!("tensrun {}", env!("CARGO_PKG_VERSION"));
    for path in std::iter::once(model).chain(parts.iter().map(std::path::PathBuf::as_path)) {
        let full = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let meta = std::fs::metadata(&full).ok();
        let size = meta.as_ref().map_or(0, std::fs::Metadata::len);
        let time = meta
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        out.push_str(&format!(" | {} {size} {time}", full.display()));
    }
    out
}

/// `tensrun cache`: where the prompts kept on disk and the draft tables learnt from use are and how much they take,
/// or with `clear` removes them.
///
/// # Errors
///
/// A message when they cannot be removed.
pub fn cache_command(action: Option<&str>) -> Result<String, String> {
    // The files under `dir` (one level of subdirectories down too) whose extension is `ext`: their number and bytes.
    fn files(dir: &std::path::Path, ext: &str) -> (usize, u64) {
        let mut found = (0, 0);
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                let (n, b) = files(&path, ext);
                found = (found.0 + n, found.1 + b);
            } else if path.extension().is_some_and(|e| e == ext) {
                found = (found.0 + 1, found.1 + entry.metadata().map_or(0, |m| m.len()));
            }
        }
        found
    }
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    let mb = |b: u64| b as f64 / 1e6;
    let (prompts, tables) = (prompt_cache_dir(), learnt_tables_dir());
    let (np, bp) = files(&prompts, "kv");
    let (nt, bt) = files(&tables, "tdt");
    match action {
        Some("clear") => {
            for dir in [&prompts, &tables] {
                if dir.exists() {
                    std::fs::remove_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                }
            }
            Ok(format!(
                "removed {np} kept prompt(s), {:.1} GiB, from {}\nremoved {nt} learnt draft table(s), {:.1} MB, from {}\n",
                gib(bp),
                prompts.display(),
                mb(bt),
                tables.display()
            ))
        }
        _ => Ok(format!(
            "{}\n{np} kept prompt(s), {:.1} GiB, in {}\n{nt} learnt draft table(s), {:.1} MB, in {}\n",
            crate::learning::status(),
            gib(bp),
            prompts.display(),
            mb(bt),
            tables.display()
        )),
    }
}

/// The KV cache's types: as given, f16 for one not given; with neither given, Q8_0 for both (a preference: see
/// `cache_types_preferred` where the options are made).
fn cache_types(
    args: &SessionArgs,
) -> Result<(tenslib::model::kv_cache::CacheType, tenslib::model::kv_cache::CacheType), String> {
    use tenslib::model::kv_cache::CacheType;
    let one = |given: &Option<String>| match given {
        Some(name) => CacheType::from_name(name).map_err(|e| e.to_string()),
        None => Ok(CacheType::F16),
    };
    if args.cache_type_k.is_none() && args.cache_type_v.is_none() {
        return Ok((CacheType::Q8_0, CacheType::Q8_0));
    }
    Ok((one(&args.cache_type_k)?, one(&args.cache_type_v)?))
}

/// One line saying what a session's model is and where it runs.
pub fn summary(session: &Session, threads: usize) -> String {
    let threads = cpu_threads(threads);
    use tenslib::chat::request::Thinking;
    let c = session.model().config();
    // Whether the model reasons before it answers, where its chat template shows: the template's own default,
    // which a request to a server can change (chat_template_kwargs).
    let thinking = match session.thinking() {
        Thinking::Always | Thinking::Switch { on: true } => ", thinking on",
        Thinking::Switch { on: false } => ", thinking off",
        Thinking::NotShown => "",
        // A kind a later tenslib may add: said as nothing, as for a template that shows no reasoning.
        _ => "",
    };
    // Greedy replies (always the most likely token), by the model's own settings or the user's: said here, where a
    // user reads what the model does, rather than as a warning (the owner, 2026-12-14).
    let greedy = if session.sampling().temperature == 0.0 { ", greedy replies" } else { "" };
    format!(
        "{}: {} layers, width {}, context {} tokens, on {}, {}, {} mode{thinking}{greedy}",
        c.arch.name(),
        c.n_layer,
        c.n_embd,
        session.n_ctx(),
        session.device(),
        threads,
        match session.model().precision() {
            tenslib::model::Precision::Exact => "exact",
            tenslib::model::Precision::Fast => "fast",
        }
    )
}

/// "6 CPU threads", and how many more a prompt runs on where that differs (`--threads-batch`).
pub fn cpu_threads(threads: usize) -> String {
    match tenslib::threads::thread_counts().1 {
        wide if wide > threads => format!("{threads} CPU threads ({wide} for prompts)"),
        _ => format!("{threads} CPU threads"),
    }
}
