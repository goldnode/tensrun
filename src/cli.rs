//! # Command-line interface
//!
//! The commands and options tensrun accepts, declared with clap's derive macros. Each option's doc
//! comment is also its `--help` text, so keep them written for users.
//!
//! ```text
//!   tensrun chat [-m <model>] [options]         talk to a model (without -m, chosen from a list)
//!   tensrun inspect -m <model>                  show what is in a model file
//!   tensrun models [words]                      list the models found on this machine
//!   tensrun pull -m <org/name[:quant]>          download a model from the Hugging Face Hub
//!   tensrun devices                             list the CPU and GPUs tensrun can use
//!   tensrun run -m <model> [prompt]             answer one prompt (or standard input) and leave
//!   tensrun serve [-m <model>] [options]        serve the models on this machine over the OpenAI-compatible API
//!   tensrun embed -m <model> [text]...          the embeddings of texts
//!   tensrun rerank -m <model> <query> <document>...   score documents against a query
//!   tensrun ps                                  list the models kept loaded (--keep)
//!   tensrun stop [-m <model> | --all]           stop the only one, those -m names, or all
//!
//! A <model> is a path, or a name (src/models.rs).
//! ```

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

/// Run AI models on your own machine: chat in the terminal, answer scripts, or serve the OpenAI-compatible API.
///
/// tensrun loads the model itself: nothing else to install or start.
#[derive(Debug, Parser)]
// Help wrapped to the terminal, at most 100 columns: longer lines are hard to read.
#[command(name = "tensrun", version, about, long_about = None, max_term_width = 100)]
pub struct Cli {
    /// What to do.
    #[command(subcommand)]
    pub command: Command,
    /// Say more: -v what tensrun decided, -vv why, -vvv step by step
    ///
    /// Say more about what tensrun is doing: -v what it decided (for a command that runs a model: where it runs, the
    /// context, every automatic recovery; for `models`: where it looked), -vv why (the figures behind each
    /// decision), -vvv step by step. Without it, only warnings.
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    pub verbose: u8,
    /// Show only the results, warnings and errors
    ///
    /// Show only the results (replies, lists), warnings and errors: no loading progress, model summary, speed line or
    /// download progress.
    #[arg(short, long, global = true, conflicts_with = "verbose")]
    pub quiet: bool,
    /// Colour: auto, always or never
    ///
    /// Colour: auto (on a terminal, unless NO_COLOR is set), always or never. Without colour a reply's reasoning
    /// is shown with the model's own markers rather than dimmed.
    #[arg(long, value_name = "WHEN", global = true, default_value = "auto")]
    pub color: String,
    /// How much to say, by name: off, error, warn, info, debug or trace
    ///
    /// How much to say, by name: off, error, warn (the default), info, debug or trace. Overrides -v; the
    /// TENSRUN_LOG environment variable sets it too.
    #[arg(long, value_name = "LEVEL", global = true)]
    pub log_level: Option<String>,
}

/// The tensrun commands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// New here? Finds a model that suits this computer, downloads it and starts a chat
    ///
    /// Looks at this computer (graphics card, memory, disk, driver), says if anything is in the way, and suggests a model
    /// that suits it. Enter downloads the model and starts the chat. Nothing is downloaded before you agree.
    Start(StartArgs),
    /// Start an interactive chat with a model.
    Chat(Box<ChatArgs>),
    /// Show what a model file or directory contains: format, metadata, tensors, and any warnings.
    Inspect(InspectArgs),
    /// List the models on this machine, or change where tensrun looks for them
    ///
    /// List the models found on this machine: in the Hugging Face cache, the LLAMA_CACHE folder, LM Studio's
    /// folders, Ollama's store, and the directories of tenstag's configuration and TENSTAG_PATH. With words, only
    /// the models they all match. -v also shows where tensrun looked.
    Models(ModelsArgs),
    /// Download a model from the Hugging Face Hub
    ///
    /// Download a model from the Hugging Face Hub into its cache (shared with huggingface-cli and other tools):
    /// `org/name` for a model directory or a default quantization (Q4_K_M, else Q4_K, else Q8_0, else the first model file),
    /// `org/name:Q8_0` for another. The Hub is always asked, so a copy here is brought up to date when the
    /// repository has moved on. HF_TOKEN gives a token for gated models.
    Pull(PullArgs),
    /// List the devices (CPU, GPUs) tensrun can use, with their memory.
    Devices,
    /// Answer one prompt and leave (for scripts)
    ///
    /// Answer one prompt and leave: the prompt from the command line or from standard input, the reply on standard
    /// output and nothing else. For scripts.
    Run(Box<RunArgs>),
    /// Serve the models on this machine over the OpenAI-compatible API
    ///
    /// Serve the models on this machine to other programs over the OpenAI-compatible API, each loaded when a request
    /// names it, beside the others where it fits (--max-models); with -m, that model loaded at the start, and
    /// answering requests that name no model. This machine's own address unless told otherwise. Ctrl-C stops it.
    Serve(Box<ServeArgs>),
    /// The embeddings of texts, as lines of JSON
    ///
    /// The embeddings of texts, for a model made for them (Qwen3-Embedding): each text, or each line of standard
    /// input, gives one line of JSON, the vector as an array of numbers.
    Embed(Box<EmbedArgs>),
    /// Score documents against a query with a reranking model
    ///
    /// Score documents against a query with a reranking model (a cross-encoder such as a bge reranker): one line of
    /// JSON for each document, best first: its index and score.
    Rerank(Box<RerankArgs>),
    /// List the models kept loaded in the background (`--keep`): where each runs, its memory, when it leaves.
    Ps,
    /// Stop models kept loaded in the background
    ///
    /// Stop models kept loaded in the background: the only one, every one whose name holds -m's text, or every one
    /// with --all.
    Stop(StopArgs),
    /// What learning from your chats keeps (off unless turned on), or remove it
    ///
    /// What tensrun keeps from your chats when learning is on (--learn: prompts kept between runs and draft tables
    /// learnt from use): `tensrun cache` says whether learning is on, where, and how much, `tensrun cache clear`
    /// removes it all.
    Cache(CacheArgs),
}

/// Options of `tensrun cache`.
#[derive(Debug, Args)]
pub struct CacheArgs {
    /// `clear` removes every prompt kept; without it, where they are and how much they take.
    #[arg(value_parser = ["clear"])]
    pub action: Option<String>,
}

/// Options shared by every command that reads a model.
#[derive(Debug, Clone, Args)]
pub struct ReadArgs {
    /// Accept files that break their format's rules, with a warning
    ///
    /// Accept files that break rules of their format, where the file can still be read, and warn instead of
    /// stopping. By default such a file is refused.
    #[arg(long)]
    pub lenient: bool,
}

/// Which model, and how it runs: the options `chat`, `run` and `serve` share.
///
/// Sampling options left unset take the model's recommended values, then the defaults that go with the model's
/// format: for a GGUF file its `general.sampling.*` keys and tenslib's defaults for GGUF files, for a Hugging Face
/// directory its `generation_config.json` and transformers' defaults.
// tenslib's defaults for GGUF files are llama.cpp's (UPSTREAM llama.cpp a9d9b7e28652 common/common.h
// common_params_sampling).
#[derive(Debug, Clone, Args)]
pub struct SessionArgs {
    /// The model: a .gguf file, a model directory, or a name
    ///
    /// The model: a .gguf file or a Hugging Face model directory (config.json, *.safetensors,
    /// tokenizer.json), or a name: an id from `tensrun models`, a few words of one ("qwen3 0.6 q8"), a
    /// nickname from tenstag's configuration, or a Hugging Face repository `org/name[:quant]`. Without it, `chat`
    /// lists the models on this machine to choose from (on a terminal), `serve` loads each model when a request
    /// names it, and `run` needs one (or --api).
    #[arg(short, long)]
    pub model: Option<String>,

    /// Download the model from the Hugging Face Hub if it is not on this machine
    ///
    /// Download the model from the Hugging Face Hub if --model (or --draft) names a repository that is not on
    /// this machine.
    #[arg(long)]
    pub download: bool,

    /// Where to run: auto, cpu, cuda:N or metal
    ///
    /// Where to run: `auto` (the GPU this program drives if there is one, else the CPU), `cpu`, `cuda:N` for a
    /// particular NVIDIA GPU (`tensrun devices` lists them), or `metal` for a Mac's GPU (a build for Apple GPUs). In
    /// the exact mode replies are the same on every device.
    #[arg(long, default_value = "auto")]
    pub device: String,

    /// fast, exact (the same reply on every device) or fp4
    ///
    /// `fast` (the default): rounds the inputs of the matrix products to 8 bits per block, for speed (prompts
    /// about five times as fast as exact on a GPU); replies differ a little between devices. `exact`: exact
    /// float32 arithmetic, the same reply on every device and however the model is split. `fp4`: the fast mode,
    /// with prompts read in 4 bits for NVFP4 and MXFP4 model files on an RTX 50 series GPU (their products two to
    /// three times as fast; replies a little further from exact). The README explains them.
    #[arg(long, default_value = "fast")]
    pub mode: String,

    /// The most GPU memory for the model, in GiB
    ///
    /// The most GPU memory to use for the model, in GiB (for example 6 or 2.5): its weights and, when
    /// the whole model runs there, its KV cache. Weights beyond it stay on the CPU, and the model still
    /// runs, more slowly. Default: what is free on the GPU.
    #[arg(long, value_name = "GIB")]
    pub gpu_memory: Option<f64>,

    /// GPU memory for the experts in use, for a mixture of experts larger than the GPU: auto, off, or GiB
    ///
    /// A mixture of experts too large for an NVIDIA GPU keeps some of its experts in CPU memory, where the CPU
    /// computes them. With `auto` (the default) tensrun keeps the experts a reply is using on the GPU, in memory
    /// taken from the rest of the model, where it predicts that to be faster: replies are faster, and the model
    /// takes more CPU memory. `off` keeps whole parts of the model on the GPU instead; a number is that much GPU
    /// memory for the experts in use, in GiB. In the fast mode a reply can then depend on what was said before it;
    /// the exact mode's replies are the same either way.
    #[arg(long, value_name = "auto|off|GIB", default_value = "auto")]
    pub expert_store: String,

    /// A smaller model of the same family that proposes tokens (speculative decoding)
    ///
    /// A smaller model of the same family (the same vocabulary) that proposes a few tokens at a time for the
    /// model to check in one step: speculative decoding. The reply is the same, token for token in the exact
    /// mode; only faster where the model is slow to step (a large dense model, or one larger than the GPU).
    /// Not used, with a warning, where it would not help or cannot work (see the README). Also a Gemma 4 assistant,
    /// or a file of the model's MTP block alone (unsloth's mtp-*.gguf), which drafts as --mtp does.
    #[arg(long, value_name = "MODEL")]
    pub draft: Option<String>,

    /// The most tokens the draft model proposes at a time.
    #[arg(long, value_name = "N", default_value_t = tenslib::session::DRAFT_TOKENS)]
    pub draft_max: usize,

    /// Prompt lookup: propose tokens from the conversation, at most N at a time (0: off)
    ///
    /// Prompt lookup: the tokens that followed the last time the reply's latest few tokens appeared in the
    /// conversation are proposed for the model to check several at a time, as a draft model's are. Two to three times
    /// faster where a reply repeats what is already there (editing code or text, quoting, rewriting), and about as fast
    /// elsewhere; the reply is the same, token for token in the exact mode. N is the most proposed at a time; 0 turns it
    /// off. A draft model (--draft) proposes instead.
    #[arg(long, value_name = "N", default_value_t = tenslib::session::LOOKUP_TOKENS)]
    pub lookup: usize,

    /// A draft table to propose from, or `off`
    ///
    /// A draft table (a .tdt file) to propose from where prompt lookup has nothing to propose: the model's most
    /// frequent next tokens after a few tokens, learnt from its own replies. Without this, the model file's own table
    /// is used, else `<model name>.tdt` beside the file, else `draft-table.tdt` in its directory; `off` uses none. A
    /// table made for another model is passed over. The reply is the same. Used in the fast mode only: in the exact mode
    /// it gains too little.
    #[arg(long, value_name = "FILE")]
    pub draft_table: Option<String>,

    /// Learn from your chats this run (off unless you turn it on)
    ///
    /// Learn from your chats this run, to answer faster later, whatever tensrun's config file says: keep the
    /// beginnings of long prompts seen twice (so they are not read again) and a draft table of the phrases this model
    /// often writes to you, in tensrun's cache directory, readable by you alone. Off unless you turn it on: asked once
    /// at the first chat at a terminal and kept in the config file (`learn = true`). `tensrun cache` shows what is
    /// kept, `tensrun cache clear` removes it.
    #[arg(long, overrides_with = "no_learn")]
    pub learn: bool,

    /// Keep nothing from your chats on disk this run, whatever tensrun's config file says.
    #[arg(long, overrides_with = "learn")]
    pub no_learn: bool,

    /// tensrun 0.1.0's name for --learn, kept so that its scripts still work.
    #[arg(long, hide = true)]
    pub learn_drafts: bool,

    /// Speculative decoding with the model's own MTP block
    ///
    /// Speculative decoding with the model's own MTP block, where its file keeps one (Qwen 3.5, 3.6 and Qwen4 files
    /// with "MTP" in their name): N proposed at a time (3 when N is not given).
    /// The reply is the same, token for token in the exact mode. A draft model (--draft) proposes instead; a file of
    /// the MTP block alone, beside the model, is given as --draft.
    #[arg(long, value_name = "N", num_args = 0..=1, default_missing_value = "3")]
    pub mtp: Option<usize>,

    /// How the KV cache stores keys: f16, q8_0 or q4_0
    ///
    /// How the KV cache stores keys: f16 (2 bytes a value), q8_0 (about half the memory) or q4_0 (about a quarter). A
    /// quantised cache holds a longer context in the same GPU memory, and long conversations slow down less, at a
    /// small cost in quality. Taken in the fast mode with the whole model on the GPU; elsewhere f16. Default: q8_0
    /// where it can be taken (with neither option given), else f16.
    #[arg(long, value_name = "TYPE")]
    pub cache_type_k: Option<String>,

    /// How the KV cache stores values: as --cache-type-k. Given alone, the other is f16.
    #[arg(long, value_name = "TYPE")]
    pub cache_type_v: Option<String>,

    /// With learning on, the most disk for prompts kept between runs, in GiB
    ///
    /// With learning on (--learn), the most disk, in GiB, for prompts kept between runs (every model's together): a
    /// prompt whose beginning (1,000 tokens or more: an agent's instructions, a document) has been seen before is
    /// kept in tensrun's cache directory (`$XDG_CACHE_HOME/tensrun/prompts`, else `~/.cache/tensrun/prompts`),
    /// written in the background, and a later prompt that begins the same way starts from it instead of reading it
    /// again. The least recently used go beyond the limit; `tensrun cache clear` removes them all. 0 keeps none.
    /// Without learning, nothing is kept.
    #[arg(long, value_name = "GIB", default_value_t = 10.0)]
    pub prompt_cache_disk: f64,

    /// CPU threads to compute with
    ///
    /// CPU threads to compute with. Default: half the logical CPUs, rounded up, which on most machines is
    /// one per physical core; on Apple silicon, one per performance core.
    #[arg(long)]
    pub threads: Option<usize>,

    /// CPU threads for prompts
    ///
    /// CPU threads for prompts and other passes over several tokens. Default:
    /// --threads when that is given; otherwise the default of --threads, and on Apple silicon every core.
    #[arg(long, value_name = "THREADS")]
    pub threads_batch: Option<usize>,

    /// Context length in tokens
    ///
    /// Context length in tokens. Default: the model's training context, capped at 8192, and on a GPU
    /// smaller (down to 2048) when that lets the whole model and its cache fit there.
    #[arg(long)]
    pub ctx: Option<usize>,

    /// A file holding a chat template (Jinja) to use instead of the model's own.
    #[arg(long)]
    pub chat_template: Option<PathBuf>,

    /// The model's projector file, for showing it pictures
    ///
    /// The model's projector file (its vision tower, a GGUF named mmproj-...), for showing it pictures. Not needed
    /// where the projector lies in the model's folder and is surely the model's, or the model is a Hugging Face
    /// directory that holds its own tower: tensrun then takes it on its own when a picture comes. Qwen3.5's,
    /// Qwen3-VL's, Qwen2.5-VL's and Gemma 4's so far.
    #[arg(long, value_name = "FILE")]
    pub mmproj: Option<PathBuf>,

    /// Sampling temperature; 0 always picks the most likely token.
    #[arg(long)]
    pub temp: Option<f32>,

    /// Keep only the K most likely tokens (0 turns this off).
    #[arg(long)]
    pub top_k: Option<i32>,

    /// Keep the most likely tokens whose probabilities add up to P (1 turns this off).
    #[arg(long)]
    pub top_p: Option<f32>,

    /// Drop tokens less likely than P times the most likely one (0 turns this off).
    #[arg(long)]
    pub min_p: Option<f32>,

    /// Penalise repeating recent tokens (1 turns this off).
    #[arg(long)]
    pub repeat_penalty: Option<f32>,

    /// How many recent tokens the repeat penalty looks at.
    #[arg(long)]
    pub repeat_last_n: Option<i32>,

    /// Locally typical sampling: keep the tokens nearest the average surprise (1: off)
    ///
    /// Keep the tokens whose surprise is closest to the average, until their probabilities add up to P
    /// ("locally typical" sampling; 1 turns this off).
    #[arg(long)]
    pub typical_p: Option<f32>,

    /// Drop tokens more than N standard deviations below the most likely one (-1 turns this off).
    #[arg(long)]
    pub top_n_sigma: Option<f32>,

    /// Let the temperature vary by up to this much (0: off)
    ///
    /// Let the temperature vary by up to this much either side of --temp: lower when the model is
    /// sure, higher when it is not (0 turns this off).
    #[arg(long)]
    pub dynatemp_range: Option<f32>,

    /// Mirostat sampling: 0 off, 1 or 2
    ///
    /// Mirostat sampling: 0 off, 1 or 2 for its two versions. It replaces the other filters (only the
    /// temperature still applies) and steers replies towards a steady level of surprise.
    #[arg(long)]
    pub mirostat: Option<i32>,

    /// Mirostat's target surprise, in bits. Lower is more focused. Default 5.
    #[arg(long)]
    pub mirostat_tau: Option<f32>,

    /// How fast mirostat corrects towards its target. Default 0.1.
    #[arg(long)]
    pub mirostat_eta: Option<f32>,

    /// Random seed, for repeatable replies. Default: different each run.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Options for reading the model file.
    #[command(flatten)]
    pub read: ReadArgs,
}

/// Options of `tensrun start`.
#[derive(Debug, Args)]
pub struct StartArgs {
    /// Only say what was found and what is suggested: ask and start nothing.
    #[arg(long)]
    pub check: bool,
}

/// Options of `tensrun chat`.
#[derive(Debug, Args)]
pub struct ChatArgs {
    /// The model and how it runs.
    #[command(flatten)]
    pub session: SessionArgs,

    /// A server to chat with, in place of loading the model here; or the model kept loaded in the background.
    #[command(flatten)]
    pub api: ApiArgs,

    /// The model given without -m (`tensrun chat model.gguf`).
    #[arg(value_name = "MODEL", hide = true, conflicts_with = "model")]
    pub model_given: Option<String>,

    /// A system prompt to start the conversation with.
    #[arg(long)]
    pub system: Option<String>,

    /// The most tokens in one reply. Default: until the model ends its turn or the context is full.
    #[arg(long)]
    pub max_tokens: Option<usize>,
}

/// A server to talk to in place of loading a model: any that speaks the OpenAI-compatible API.
#[derive(Debug, Clone, Args)]
pub struct ApiArgs {
    /// Talk to this server instead of loading a model here
    ///
    /// Talk to this server and load no model here: its base address, `http://host:port/v1` (or https, or
    /// `unix:/path/to/socket`). -m then names the model to the server, and the options that say how a model runs
    /// (device, mode, context ...) are the server's, not read here; sampling options go with each request.
    #[arg(long, value_name = "URL")]
    pub api: Option<String>,

    /// The key the server asks for
    ///
    /// The key the server asks for. Default: the TENSRUN_API_KEY environment variable; for OpenAI's own API
    /// (`https://api.openai.com`) OPENAI_API_KEY as well, which is never sent to another server.
    #[arg(long, value_name = "KEY", requires = "api")]
    pub api_key: Option<String>,

    /// Keep the model loaded in the background for the next run
    ///
    /// Keep the model loaded in the background after this run, for the next one: it leaves when no request has
    /// come for this long (`90s`, `10m`, `2h`; 10m when no time is given). The next run with --keep and the same
    /// model and settings starts at once. `tensrun ps` lists the models kept, `tensrun stop` ends them.
    #[arg(long, value_name = "TIME", num_args = 0..=1, default_missing_value = "10m", conflicts_with = "api")]
    pub keep: Option<String>,
}

/// Which model, and how it runs: the options `embed` and `rerank` share. They make no reply, so take none of the
/// options of generation (sampling, drafting, a chat template, a projector, `--keep`).
#[derive(Debug, Clone, Args)]
pub struct EncoderArgs {
    /// The model: a .gguf file, a model directory, or a name
    ///
    /// The model: a .gguf file or a Hugging Face model directory, or a name as for chat (an id from `tensrun models`,
    /// a few words of one, a nickname, a Hugging Face repository). Needed unless --api names a server.
    #[arg(short, long)]
    pub model: Option<String>,

    /// Download the model from the Hugging Face Hub if --model names a repository that is not on this machine.
    #[arg(long)]
    pub download: bool,

    /// Where to run: `auto` (an NVIDIA GPU if there is one, else the CPU), `cpu`, or `cuda:N`.
    #[arg(long, default_value = "auto")]
    pub device: String,

    /// `fast`, `exact` or `fp4`: as for chat (`tensrun chat --help`).
    #[arg(long, default_value = "fast")]
    pub mode: String,

    /// The most GPU memory to use for the model, in GiB. Default: what is free on the GPU.
    #[arg(long, value_name = "GIB")]
    pub gpu_memory: Option<f64>,

    /// GPU memory for the experts in use: `auto`, `off` or GiB, as for chat (`tensrun chat --help`).
    #[arg(long, value_name = "auto|off|GIB", default_value = "auto")]
    pub expert_store: String,

    /// CPU threads to compute with. Default: half the logical CPUs, rounded up.
    #[arg(long)]
    pub threads: Option<usize>,

    /// CPU threads for passes over several tokens. Default: --threads when that is given.
    #[arg(long, value_name = "THREADS")]
    pub threads_batch: Option<usize>,

    /// Context length in tokens: the longest text
    ///
    /// Context length in tokens, for a language model made for embeddings or reranking: the longest text (with
    /// the query, for reranking). Default: as for chat.
    #[arg(long)]
    pub ctx: Option<usize>,

    /// Options for reading the model file.
    #[command(flatten)]
    pub read: ReadArgs,
}

impl EncoderArgs {
    /// The same settings as the options of a chat, the others at their defaults: what a model is opened with.
    pub fn session(&self) -> SessionArgs {
        #[derive(Parser)]
        struct Defaults {
            #[command(flatten)]
            session: SessionArgs,
        }
        let mut session = Defaults::parse_from(["tensrun"]).session;
        session.model = self.model.clone();
        session.download = self.download;
        session.device = self.device.clone();
        session.mode = self.mode.clone();
        session.gpu_memory = self.gpu_memory;
        session.expert_store = self.expert_store.clone();
        session.threads = self.threads;
        session.threads_batch = self.threads_batch;
        session.ctx = self.ctx;
        session.read = self.read.clone();
        // Embeddings and scores read the whole cache as it is stored: F16, the vectors as the model gives them.
        session.cache_type_k = Some("f16".into());
        session.cache_type_v = Some("f16".into());
        session
    }
}

/// A server to ask in place of loading a model here: any that speaks the OpenAI-compatible API.
#[derive(Debug, Clone, Args)]
pub struct ServerArgs {
    /// Ask this server instead of loading a model here
    ///
    /// Ask this server and load no model here: its base address, `http://host:port/v1` (or https, or
    /// `unix:/path/to/socket`). -m then names the model to the server.
    #[arg(long, value_name = "URL")]
    pub api: Option<String>,

    /// The key the server asks for
    ///
    /// The key the server asks for. Default: the TENSRUN_API_KEY environment variable; for OpenAI's own API
    /// (`https://api.openai.com`) OPENAI_API_KEY as well, which is never sent to another server.
    #[arg(long, value_name = "KEY", requires = "api")]
    pub api_key: Option<String>,
}

/// Options of `tensrun embed`.
#[derive(Debug, Args)]
pub struct EmbedArgs {
    /// The model and how it runs.
    #[command(flatten)]
    pub model: EncoderArgs,

    /// A server to ask, in place of loading the model here (one started with `--embeddings`).
    #[command(flatten)]
    pub api: ServerArgs,

    /// How the vectors are normalised: -1, 0, 1, 2 (the default) or p
    ///
    /// How the vectors are normalised: -1 none, 0 scaled to the int16 range, 1 the taxicab norm, 2 the Euclidean norm
    /// (the default), or p for the p-norm.
    #[arg(long, value_name = "N", allow_hyphen_values = true)]
    pub normalize: Option<i64>,

    /// How a text's hidden states are pooled: mean, cls or last
    ///
    /// How the hidden states of a text are pooled into one vector, in place of the model file's own: mean, cls or
    /// last. For a file that does not say how (a plain BERT).
    #[arg(long, value_name = "MODE", value_parser = ["mean", "cls", "last"])]
    pub pooling: Option<String>,

    /// Keep only the first N values of each vector
    ///
    /// Keep only the first N values of each vector, then normalise it again: for a model whose publisher documents
    /// shortened vectors (Qwen3-Embedding: 32 to 1024 of the 0.6B's 1024).
    #[arg(long, value_name = "N")]
    pub dimensions: Option<u64>,

    /// The texts to embed, one vector each. Without any: one text on each line of standard input.
    #[arg(value_name = "TEXT")]
    pub text: Vec<String>,
}

/// Options of `tensrun rerank`.
#[derive(Debug, Args)]
pub struct RerankArgs {
    /// The model and how it runs.
    #[command(flatten)]
    pub model: EncoderArgs,

    /// A server to ask, in place of loading the model here (one started with `--reranking`).
    #[command(flatten)]
    pub api: ServerArgs,

    /// How many results to give, best first. Default: all.
    #[arg(long, value_name = "N")]
    pub top_n: Option<u64>,

    /// Score a cross-encoder converted without its pooler as it stands
    ///
    /// Score a BERT cross-encoder file converted without its pooler as the file stands, though the published model
    /// scores otherwise (the ranking is reversed): for comparisons with other programs.
    #[arg(long, hide = true)]
    pub allow_unpublished_scores: bool,

    /// The query.
    #[arg(value_name = "QUERY")]
    pub query: String,

    /// The documents to score against it.
    #[arg(value_name = "DOCUMENT", required = true, num_args = 1..)]
    pub documents: Vec<String>,
}

/// Options of `tensrun stop`.
#[derive(Debug, Args)]
pub struct StopArgs {
    /// The models to stop: every one whose name, as `tensrun ps` shows it, is this or holds it.
    #[arg(short, long)]
    pub model: Option<String>,

    /// Stop every model kept loaded.
    #[arg(long, conflicts_with = "model")]
    pub all: bool,
}

/// Options of `tensrun run`.
#[derive(Debug, Args)]
pub struct RunArgs {
    /// The model and how it runs.
    #[command(flatten)]
    pub session: SessionArgs,

    /// A server to ask, in place of loading the model here.
    #[command(flatten)]
    pub api: ApiArgs,

    /// A system prompt before the prompt.
    #[arg(long)]
    pub system: Option<String>,

    /// The most tokens in the reply. Default: until the model ends its turn or the context is full.
    #[arg(long)]
    pub max_tokens: Option<usize>,

    /// Also show the model's reasoning, on standard error (the reply on standard output is the answer alone).
    #[arg(long)]
    pub reasoning: bool,

    /// Hold the answer to a JSON schema
    ///
    /// Hold the answer to a JSON schema: the schema itself (it starts with `{`) or a file that holds it. The answer
    /// is JSON that fits it, with its properties in the schema's order; a model that reasons still reasons first.
    /// `{}` asks for any JSON object.
    #[arg(long, value_name = "SCHEMA|FILE", conflicts_with = "grammar")]
    pub json_schema: Option<String>,

    /// Hold the whole reply to a grammar (GBNF)
    ///
    /// Hold the whole reply to a grammar in GBNF (a form of BNF): the grammar itself (it has a
    /// `::=`) or a file that holds it. For example 'root ::= "yes" | "no"'.
    #[arg(long, value_name = "GBNF|FILE")]
    pub grammar: Option<String>,

    /// Tools the model may call (OpenAI's function objects)
    ///
    /// Tools the model may call: OpenAI's function objects as JSON (one, or a list in `[...]`), or a file that
    /// holds them. A call the model makes is printed as a line of JSON, {"name": ..., "arguments": {...}}, after
    /// any answer; running the tool is the caller's.
    #[arg(long, value_name = "JSON|FILE", conflicts_with = "grammar")]
    pub tools: Option<String>,

    /// Whether the model calls a tool: auto, required, none, or a function's name
    ///
    /// Whether the model calls a tool: auto (it decides; the default), required (it must), none, or the name of
    /// the one function it must call.
    #[arg(long, value_name = "auto|required|none|NAME", requires = "tools")]
    pub tool_choice: Option<String>,

    /// A picture to show the model with the prompt
    ///
    /// A picture (PNG or JPEG) to show the model with the prompt; give the option again for more. The model must
    /// take pictures: its projector file found beside it or given with --mmproj, or the server asked has one.
    #[arg(long, value_name = "FILE")]
    pub image: Vec<PathBuf>,

    /// The prompt. Without one, standard input is read to its end.
    pub prompt: Vec<String>,
}

/// Options of `tensrun serve`.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// The model and how it runs. Sampling options given here are the defaults for requests that give none.
    #[command(flatten)]
    pub session: SessionArgs,

    /// The address to listen on (default: this machine only)
    ///
    /// The address to listen on. Default: this machine only. `0.0.0.0` listens on every address: other machines
    /// can then use the model, so give an API key.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// The port to listen on.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Listen on a Unix socket at this path, which only this user can open, in place of a host and port.
    #[arg(long, value_name = "PATH", conflicts_with_all = ["host", "port"])]
    pub socket: Option<PathBuf>,

    /// A key every request must carry
    ///
    /// A key every request must carry (`Authorization: Bearer <key>`). Default: the TENSRUN_API_KEY environment
    /// variable; none if that is not set.
    #[arg(long, value_name = "KEY")]
    pub api_key: Option<String>,

    /// Don't serve the chat page
    ///
    /// Don't serve the page to chat with a model in a browser, which is otherwise at the server's own address
    /// (http://127.0.0.1:8080/). There is none on a Unix socket.
    #[arg(long)]
    pub no_chat_page: bool,

    /// Stop when no request has come for this long
    ///
    /// Stop when no request has come for this long: `90s`, `10m`, `2h` (a number alone is seconds). Default:
    /// serve until stopped.
    #[arg(long, value_name = "TIME")]
    pub idle_exit: Option<String>,

    /// Unload a model that no request has used for this long
    ///
    /// A model leaves memory when no request has used it for this long: `90s`, `10m`, `2h`, or `never`. Default: 5m
    /// for a model loaded because a request named it; the -m model stays loaded unless this is given.
    #[arg(long, value_name = "TIME")]
    pub unload_after: Option<String>,

    /// The most models kept in memory at once
    ///
    /// The most models kept in memory at once: a model asked for is loaded beside the others where it fits, and the
    /// least recently used leave where it does not, or where there are this many already. 1 keeps one at a time.
    #[arg(long, value_name = "N", default_value_t = crate::serve::MAX_MODELS)]
    pub max_models: usize,

    /// Memory each model keeps for conversations it has moved on from, in GiB
    ///
    /// The most memory, in GiB of the computer's own (not the GPU's), each model keeps for conversations it has
    /// moved on from (a prompt cache): a request that begins as an earlier conversation did (an agent's
    /// instructions, a document asked about again) starts from that conversation instead of reading it all again.
    /// 0 keeps none.
    #[arg(long, value_name = "GIB", default_value_t = 4.0)]
    pub prompt_cache: f64,

    /// How embeddings are pooled, in place of the model file's own: mean, cls or last.
    #[arg(long, value_name = "MODE", value_parser = ["mean", "cls", "last"])]
    pub pooling: Option<String>,

    /// Answer /v1/rerank too
    ///
    /// Answer `/v1/rerank` too: the model must be a reranker (a BERT or XLM-RoBERTa cross-encoder whose file has a
    /// classification head). Off by default.
    #[arg(long, alias = "rerank")]
    pub reranking: bool,

    /// Score a BERT cross-encoder file converted without its pooler as the file stands: see `rerank`.
    #[arg(long, hide = true)]
    pub allow_unpublished_scores: bool,

    /// Answer /v1/embeddings too
    ///
    /// Answer `/v1/embeddings` too: the model must be made for embeddings (its file says how it pools). Off by
    /// default, so that a chat model answers chat only.
    #[arg(long)]
    pub embeddings: bool,

    /// Let a request stop the server (`tensrun stop`): for the servers `--keep` starts, on their private sockets.
    #[arg(long, hide = true, requires = "socket")]
    pub allow_stop: bool,
}

/// Options of `tensrun inspect`.
#[derive(Debug, Args)]
pub struct InspectArgs {
    /// The model: a .gguf or .safetensors file, a Hugging Face model directory, or a name (as for chat).
    #[arg(short, long, required_unless_present = "model_given")]
    pub model: Option<String>,
    /// The model given without -m (`tensrun inspect model.gguf`).
    #[arg(value_name = "MODEL", hide = true, conflicts_with = "model")]
    pub model_given: Option<String>,

    /// List every tensor. By default only the first 20 are listed, with a summary of the rest.
    #[arg(long)]
    pub all_tensors: bool,

    /// Options for reading the model file.
    #[command(flatten)]
    pub read: ReadArgs,
}

/// Options of `tensrun models`.
#[derive(Debug, Args)]
pub struct ModelsArgs {
    /// Words that every model listed must match, in its name or in what it is ("qwen3 q8").
    pub words: Vec<String>,

    /// Add a folder of models to the places read
    ///
    /// Add a folder of models to the places read, in tenstag's configuration file (which other programs using
    /// tenstag read too), recorded as added by tensrun, now. `tensrun models -v` shows the places and who added
    /// each.
    #[arg(long, value_name = "DIR", conflicts_with_all = ["remove", "defaults", "words"])]
    pub add: Option<PathBuf>,

    /// Remove a folder from the configuration file. Asks first when tensrun did not add it (-y answers yes).
    #[arg(long, value_name = "DIR", conflicts_with_all = ["defaults", "words"])]
    pub remove: Option<PathBuf>,

    /// Turn the built-in places on or off
    ///
    /// Turn the built-in places (the Hugging Face cache, LLAMA_CACHE, LM Studio's, Ollama's and the others) on or
    /// off in the configuration file.
    #[arg(long, value_name = "on|off", conflicts_with = "words")]
    pub defaults: Option<String>,

    /// Remove without asking.
    #[arg(short = 'y', long, requires = "remove")]
    pub yes: bool,
}

/// Options of `tensrun pull`.
#[derive(Debug, Args)]
pub struct PullArgs {
    /// The repository: `org/name`, `org/name:QUANT` (Q4_K_M, Q8_0, ...), optionally `@revision`.
    #[arg(short, long, required_unless_present = "model_given")]
    pub model: Option<String>,
    /// The repository given without -m (`tensrun pull org/name`).
    #[arg(value_name = "MODEL", hide = true, conflicts_with = "model")]
    pub model_given: Option<String>,
}

/// The model of a command, given with -m or without (clap requires one of the two).
fn model_of<'a>(flag: &'a Option<String>, given: &'a Option<String>) -> &'a str {
    flag.as_deref().or(given.as_deref()).unwrap_or_default()
}

impl ChatArgs {
    /// The options of `tensrun chat -m <model>`.
    pub fn of(model: &str) -> ChatArgs {
        match Cli::parse_from(["tensrun", "chat", "-m", model]).command {
            Command::Chat(args) => *args,
            _ => unreachable!("`tensrun chat` is the chat command"),
        }
    }

    /// The model, with -m or without; `None` when none was given (it is then chosen from a list).
    pub fn model(&self) -> Option<&str> {
        self.session.model.as_deref().or(self.model_given.as_deref())
    }
}

impl InspectArgs {
    /// The model, with -m or without.
    pub fn model(&self) -> &str {
        model_of(&self.model, &self.model_given)
    }
}

impl PullArgs {
    /// The repository, with -m or without.
    pub fn model(&self) -> &str {
        model_of(&self.model, &self.model_given)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn the_command_line_is_well_formed() {
        Cli::command().debug_assert();
    }

    /// man/ holds the manual pages the Linux packages install (`man tensrun`, `man tensrun-chat`), made from the text of `--help`;
    /// `TENSRUN_WRITE_MAN=1 cargo test manual_pages` writes them. Without the version, so that they change only when the help
    /// does.
    #[test]
    fn the_manual_pages_are_those_of_the_command_line() {
        fn page(command: &clap::Command, name: &str, pages: &mut Vec<(String, Vec<u8>)>) {
            let titled = command.clone().name(&*name.to_string().leak()).bin_name(name.replace('-', " "));
            let man = |c: clap::Command| clap_mangen::Man::new(c).source("tensrun").manual("tensrun manual");
            let mut text = Vec::new();
            man(titled.clone()).render_title(&mut text).unwrap();
            man(titled.clone()).render_name_section(&mut text).unwrap();
            // Below, a text whose second paragraph says its first again, and more, begins with the second.
            let once = |text: String| match text.split_once("\n\n") {
                Some((first, rest)) if first.split([' ', ':']).take(2).eq(rest.split([' ', ':']).take(2)) => {
                    rest.to_string()
                }
                _ => text,
            };
            let titled = match titled.get_long_about().map(|t| once(t.to_string())) {
                Some(text) => titled.about(text).long_about(None::<&str>),
                None => titled,
            };
            let man = man(titled.mut_args(|a| match a.get_long_help().map(|t| once(t.to_string())) {
                Some(text) => a.help(text).long_help(None::<&str>),
                None => a,
            }));
            man.render_synopsis_section(&mut text).unwrap();
            man.render_description_section(&mut text).unwrap();
            man.render_options_section(&mut text).unwrap();
            if command.get_subcommands().any(|s| !s.is_hide_set()) {
                man.render_subcommands_section(&mut text).unwrap();
            }
            text.extend(b".SH \"SEE ALSO\"\nThe guide, with examples: https://github.com/goldnode/tensrun\n");
            pages.push((format!("{name}.1"), text));
            for sub in command.get_subcommands().filter(|s| !s.is_hide_set() && s.get_name() != "help") {
                page(sub, &format!("{name}-{}", sub.get_name()), pages);
            }
        }
        let mut command = Cli::command();
        command.build();
        let mut pages = Vec::new();
        page(&command, "tensrun", &mut pages);
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("man");
        if std::env::var_os("TENSRUN_WRITE_MAN").is_some() {
            std::fs::create_dir_all(&folder).unwrap();
            for (name, text) in &pages {
                std::fs::write(folder.join(name), text).unwrap();
            }
        }
        let mut there: Vec<String> =
            std::fs::read_dir(&folder).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        let mut wanted: Vec<String> = pages.iter().map(|(name, _)| name.clone()).collect();
        there.sort();
        wanted.sort();
        assert_eq!(there, wanted, "man/ holds a page for each command, and no other");
        for (name, text) in &pages {
            // A checkout on Windows may have other line ends.
            let found = std::fs::read_to_string(folder.join(name)).unwrap().replace("\r\n", "\n");
            assert!(
                found.as_bytes() == text,
                "man/{name} is not what the command line says: run TENSRUN_WRITE_MAN=1 cargo test manual_pages, and \
                 commit man/"
            );
        }
    }

    /// `embed` and `rerank` take the options that say how a model runs, and none of those of generation.
    #[test]
    fn embed_and_rerank_take_no_options_of_generation() {
        let parse = |line: &[&str]| Cli::try_parse_from(line.iter().copied());
        for command in [&["tensrun", "embed", "-m", "e", "text"][..], &["tensrun", "rerank", "-m", "r", "q", "d"]] {
            assert!(parse(command).is_ok(), "{command:?}");
            for extra in [&["--temp", "0.5"][..], &["--keep"], &["--draft", "d"], &["--lookup", "0"], &["--mtp"]] {
                let mut line = command[..4].to_vec();
                line.extend(extra);
                line.extend(&command[4..]);
                assert!(parse(&line).is_err(), "{line:?}");
            }
        }
        let Command::Embed(args) =
            parse(&["tensrun", "embed", "-m", "e", "--ctx", "512", "--mode", "exact", "a", "b"]).unwrap().command
        else {
            unreachable!()
        };
        let session = args.model.session();
        assert_eq!((session.model.as_deref(), session.ctx, session.mode.as_str()), (Some("e"), Some(512), "exact"));
        assert_eq!((session.device.as_str(), session.temp, session.draft), ("auto", None, None));
        assert_eq!(args.text, ["a", "b"]);
        // The query, then at least one document.
        let Command::Rerank(args) = parse(&["tensrun", "rerank", "-m", "r", "q", "d1", "d2"]).unwrap().command else {
            unreachable!()
        };
        assert_eq!((args.query.as_str(), args.documents.as_slice()), ("q", &["d1".to_string(), "d2".to_string()][..]));
        assert!(parse(&["tensrun", "rerank", "-m", "r", "q"]).is_err());
        let usage = Cli::command().find_subcommand_mut("rerank").unwrap().render_usage().to_string();
        assert!(usage.contains("<QUERY> <DOCUMENT>..."), "{usage}");
    }
}
