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
}

impl Opener {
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
            precision: args.mode.parse::<tenslib::model::Precision>().map_err(|e| e.to_string())?,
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
            cache_types: (
                tenslib::model::kv_cache::CacheType::from_name(&args.cache_type_k).map_err(|e| e.to_string())?,
                tenslib::model::kv_cache::CacheType::from_name(&args.cache_type_v).map_err(|e| e.to_string())?,
            ),
            progress: None,
        };
        Ok(Opener {
            options,
            threads,
            download: args.download,
            draft: args.draft.clone(),
            template_replaced: args.chat_template.is_some(),
            kinds: models::CHAT_KINDS,
        })
    }

    /// A name then means a model of `kinds` alone (by default a language model: [`models::CHAT_KINDS`]).
    pub fn for_kinds(mut self, kinds: &'static [models::Kind]) -> Self {
        self.kinds = kinds;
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
        let opened = Session::open(&model, SessionOptions { parts, progress, ..self.options.clone() });
        if let Some(display) = &display {
            display.finish(opened.is_ok());
        }
        let session = opened.map_err(|e| e.to_string())?;
        for warning in session.warnings() {
            eprintln!("{} {warning}", style::warning());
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
    format!(
        "{}: {} layers, width {}, context {} tokens, on {}, {}, {} mode{thinking}",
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
