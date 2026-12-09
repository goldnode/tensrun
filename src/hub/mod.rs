//! # Downloads from the Hugging Face Hub
//!
//! What `tensrun pull` and `--download` use: a repository name (`org/name[:quant | :path/file][@revision]`) is
//! resolved by asking the Hub which files it means, and those are downloaded into the Hugging Face cache, shared with
//! huggingface_hub, transformers, tenstag and other local tools, in the layout huggingface_hub writes, each file
//! checked against the identity the Hub gives.
//!
//! ```text
//!   name.rs       HubRef: the name
//!   files.rs      GGUF file names, and the file a quant tag picks
//!   cache.rs      where the cache is; locate (a cached copy first when opening, the Hub first for pull),
//!                 cached (the cache alone)
//!   download.rs   Hub: plan (refs, the tree listing, the choice), fetch (resumable, checked, locked, linked)
//!   env.rs        the environment variables read, from the process or a map (tests)
//! ```
//!
//! Finding models in other stores, and naming them, is tenstag's (`src/models.rs`).

mod cache;
mod download;
mod env;
mod error;
mod files;
mod name;
#[cfg(test)]
mod tests;

pub use cache::{Located, hub_cache, locate};
pub use download::{Hub, Plan, Progress};
pub use env::Environment;
pub use name::HubRef;
