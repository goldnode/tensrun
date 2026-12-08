//! # `tensrun inspect`
//!
//! Reads a model and prints what is in it: the format, the metadata, the tensors (name, dtype, shape,
//! size), and every warning the reader collected.
//!
//! This is the first thing to run on a model that does not load. It also shows the user what the reader could not
//! take from the file as written: a rule of the format the file breaks (read anyway with `--lenient`), and a value
//! the reader inferred or chose by convention where the format does not say. Those arrive as reader warnings.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use tenslib::canonical::{CanonicalFile, CanonicalTensor, Warning};
use tenslib::formats::hf_dir::HfDirectory;
use tenslib::formats::policy::ReadOptions;
use tenslib::formats::{self, Detected};

use crate::cli::InspectArgs;

/// How many tensors are listed unless `--all-tensors` is given.
const DEFAULT_TENSOR_LIMIT: usize = 20;

/// Runs `tensrun inspect` on `model` (already resolved from its name), returning the report to print.
///
/// # Errors
///
/// Any error from reading the model.
pub fn run(model: &Path, args: &InspectArgs, options: &ReadOptions) -> tenslib::Result<String> {
    let limit = if args.all_tensors { usize::MAX } else { DEFAULT_TENSOR_LIMIT };
    match formats::detect(model)? {
        Detected::Directory => inspect_directory(model, options, limit),
        _ => {
            let file = formats::read_file(model, options)?;
            let mut out = String::new();
            describe_file(&mut out, &file, limit);
            Ok(out)
        }
    }
}

/// Reports on one model file.
fn describe_file(out: &mut String, file: &CanonicalFile, limit: usize) {
    let p = &file.provenance;
    let version = p.version.map(|v| format!(" version {v}")).unwrap_or_default();
    let _ = writeln!(out, "{}\n  format: {}{version}", p.source_path.display(), p.format_id);

    let _ = writeln!(out, "\nmetadata ({} keys):", file.metadata.len());
    for (key, value) in file.metadata.iter() {
        let _ = write!(out, "  {key} ({}) = {value}", value.type_name());
        // general.file_type is a code; it is shown with its usual name (Q4_K_M, ...).
        if key == "general.file_type"
            && let Some(name) = value.as_u64().and_then(tenslib::model::file_type_name)
        {
            let _ = write!(out, " ({name})");
        }
        let _ = writeln!(out);
    }

    describe_tensors(out, file.tensors.iter(), limit);
    describe_warnings(out, &p.warnings);
}

/// Reports on a Hugging Face model directory and all its weight files.
fn inspect_directory(root: &Path, options: &ReadOptions, limit: usize) -> tenslib::Result<String> {
    let hf = HfDirectory::open(root)?;
    let mut out = String::new();
    let _ = writeln!(out, "{}\n  format: Hugging Face model directory", root.display());
    let field = |key: &str| hf.config.get(key).map(|v| v.to_string()).unwrap_or_else(|| "(not set)".into());
    let _ =
        writeln!(out, "  config.json: model_type {}, architectures {}", field("model_type"), field("architectures"));
    for (label, path) in [
        ("tokenizer.json", &hf.tokenizer_json),
        ("tokenizer.model", &hf.tokenizer_model),
        ("tokenizer_config.json", &hf.tokenizer_config),
    ] {
        let found = if path.is_some() { "present" } else { "absent" };
        let _ = writeln!(out, "  {label}: {found}");
    }
    let _ = writeln!(
        out,
        "  generation_config.json: {}",
        if hf.generation_config.is_some() { "present" } else { "absent" }
    );
    match &hf.index {
        Some(index) => {
            let _ = writeln!(out, "  weights: {} shards, listed in {}", hf.weight_files.len(), index.path.display());
        }
        None => {
            let _ = writeln!(out, "  weights: {} file(s)", hf.weight_files.len());
        }
    }

    let weights = hf.read_weights(options)?;
    describe_tensors(&mut out, weights.tensors(), limit);
    let mut warnings: Vec<Warning> = weights.warnings.clone();
    for file in &weights.files {
        let name =
            file.provenance.source_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        warnings.extend(
            file.provenance
                .warnings
                .iter()
                .map(|w| Warning { rule: w.rule, message: format!("{name}: {}", w.message) }),
        );
    }
    describe_warnings(&mut out, &warnings);
    Ok(out)
}

/// Lists tensors, and totals by dtype.
fn describe_tensors<'a>(out: &mut String, tensors: impl Iterator<Item = &'a CanonicalTensor>, limit: usize) {
    let tensors: Vec<&CanonicalTensor> = tensors.collect();
    let total_bytes: usize = tensors.iter().map(|t| t.data.len()).sum();
    let _ = writeln!(out, "\ntensors ({}, {}):", tensors.len(), human_bytes(total_bytes as u64));
    for tensor in tensors.iter().take(limit) {
        let _ = writeln!(
            out,
            "  {:<48} {:<14} {:<20} {}",
            tensor.name,
            tensor.dtype.name(),
            format!("{:?}", tensor.shape),
            human_bytes(tensor.data.len() as u64)
        );
    }
    if tensors.len() > limit {
        let _ = writeln!(out, "  ... {} more (use --all-tensors to list them)", tensors.len() - limit);
    }

    let mut by_dtype: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for tensor in &tensors {
        let entry = by_dtype.entry(tensor.dtype.name()).or_default();
        entry.0 += 1;
        entry.1 += tensor.data.len();
    }
    let _ = writeln!(out, "\nby dtype:");
    for (dtype, (count, bytes)) in by_dtype {
        let _ = writeln!(out, "  {dtype:<14} {count:>6} tensors  {}", human_bytes(bytes as u64));
    }
}

/// Lists warnings, or says there were none.
fn describe_warnings(out: &mut String, warnings: &[Warning]) {
    if warnings.is_empty() {
        let _ = writeln!(out, "\nno warnings");
        return;
    }
    let _ = writeln!(out, "\nwarnings ({}):", warnings.len());
    for warning in warnings {
        let _ = writeln!(out, "  {warning}");
    }
}

/// A byte count in the largest binary unit that keeps it at or above 1, for example "4.1 GiB".
fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 { format!("{bytes} B") } else { format!("{value:.1} {}", UNITS[unit]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_units() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1536), "1.5 KiB");
        assert_eq!(human_bytes(3 * 1024 * 1024 * 1024), "3.0 GiB");
    }
}
