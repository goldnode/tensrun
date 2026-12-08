# Commenting standard

How tensrun's code is commented.

The people who maintain this code may never have read the GGUF format's description, the Hugging Face Hub's API or
the OpenAI API's reference. Someone who knows Rust should be able to understand the code from its comments: what each
piece is for, why it is shaped the way it is, and which outside documents it follows. The compiler checks some of
these rules (see "Lints" below). The rest is up to review.

## 1. Every file starts with a module header

Use a `//!` block at the top of each file:

```rust
//! # GGUF file names: which files are models, how split files are named, and which file a quant tag picks
//!
//! A Hugging Face repository of GGUF files usually holds one model in several quantizations
//! (`Qwen3-0.6B-Q4_K_M.gguf`, `Qwen3-0.6B-Q8_0.gguf`, ...), sometimes split into parts
//! (`...-00001-of-00003.gguf`), with side files that are not models (a vision projector `mmproj-...`, an
//! importance matrix). A *quant tag* such as `Q4_K_M` names one of the quantizations.
//!
//! This module only looks at names; it reads no file.
```

The header says:

1. What the module is for, in plain English.
2. Where it sits in the flow. Use a small ASCII diagram for the larger modules.
3. What it deliberately does **not** do, so readers don't go looking for it here.

## 2. Every public item has a doc comment

Use `///` doc comments that cover:

- **Purpose**: one sentence first; `cargo doc` uses it as the summary.
- **What the caller must know**: units (bytes or GiB, tokens or characters), defaults, and what `None` means.
- **`# Errors`** for every function that returns `Result`: which errors and when.
- **`# Panics`** if the function can panic, and why that can only happen through a programming error.
- **`# Examples`** where a short example makes the use clearer than prose.

The doc comments of the command-line options (`src/cli.rs`) are also their `--help` text: write them for the
person running the program.

Doc comments state what the code does. Where it follows another project's source, that goes in a plain comment
(rule 3).

Private items get comments when their purpose is not obvious from their name and the module header.

## 3. Outside sources are named

tensrun reads and writes things other programs define: model files (GGUF, safetensors, Hugging Face model
directories), the Hugging Face Hub's API and the layout of its cache, other programs' stores of models, and the
OpenAI-compatible API. When the code follows one of them, say what it follows in your own words, so that the reader
does not need the source to know what the code does:

```rust
/// A blob in the cache is named by its file's identity: the SHA-256 of a large (LFS) file, git's blob id of a
/// file kept in git.
```

Where the code follows another project's source code, name it pinned to a commit (or to a released version), with
the path and the function, in a plain `//` comment beside the code, so that a maintainer can open the same lines:

```rust
// UPSTREAM llama.cpp a9d9b7e28652 common/hf-cache.cpp is_valid_repo_id: the same check of a repository's name.
fn valid_repo(repo: &str) -> bool { ... }
```

## 4. Our own decisions are marked

When we choose between reasonable options, and no outside source makes the choice, write it down:

```rust
// DECISION: `hf.co/` or `huggingface.co/` in front of a repository's name is accepted, as Ollama writes one.
// Refusing it was rejected: a name copied from Ollama would then fail for no reason the user could see.
```

Give the reason and the alternative we rejected. A later maintainer can then revisit the decision knowing what was
weighed.

## 5. No `unsafe`

The program forbids `unsafe` code (`#![forbid(unsafe_code)]` in `src/main.rs`): what needs it is in the libraries
it is built from. A change that seems to need it is a reason to talk first.

## 6. Tone

- Write in full sentences, for a reader who is new to the subject.
- Explain *why*. Don't repeat *what* the next line of code already says.
- Define a term the first time a file uses it (for example, "a *snapshot* is a commit's view of a repository in the
  cache").
- Keep comments true. When you change the code, change the comment in the same commit.
- Say why the code is as it is now, not how it came to be: the history is in git.

## 7. ASCII only

Comments, documentation and Markdown files hold ASCII characters only.

- A diagram is drawn with `-`, `|`, `+`, `>` and `v`; an arrow is `->`.
- A character the code handles is written as Rust writes it in a literal, `\u{2581}`, or by its code point, U+2581.

Why: a character that looks like an ASCII one and is not (a minus sign, a curly quote, a non-breaking space) cannot be
told from it by eye, cannot be typed or searched for by the next maintainer, and makes code hosts warn that the file
"contains ambiguous Unicode characters".

Not covered: string literals and test data, which hold what the program reads and writes, and text a licence requires
word for word.

`make check` enforces it (`ascii`): a non-ASCII byte after a comment marker on a line of source, or anywhere in a
Markdown file, fails.

## 8. Lints

`Cargo.toml` and `src/main.rs` set these, and `make check` enforces them:

| lint | level | why |
|---|---|---|
| `missing_docs` | deny | every public item is documented |
| `unsafe_code` | forbid | rule 5 |
| `clippy::missing_errors_doc` | warn | rule 2, `# Errors` |
| `clippy::missing_panics_doc` | warn | rule 2, `# Panics` |

`make check` turns warnings into errors, so in practice all of them must be clean before a commit.
