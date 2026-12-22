# Finding, downloading and running models

Part of the guide to [tensrun](../README.md).

## Finding and downloading models

`--model` (on every command that reads a model: `chat`, `run`, `serve`, `embed`, `rerank` and `inspect`; and
`--draft`) takes a path, or a name of a model on this machine:

- an id that `tensrun models` lists, such as `Qwen/Qwen3-0.6B-GGUF:Q8_0` or `ollama:qwen3:0.6b`;
- a few words of one, every word matching: `tensrun chat -m "qwen3 0.6 q8"` (more than one match lists them);
- a nickname from the configuration file (below);
- a Hugging Face repository, `org/name` or `org/name:QUANT`, optionally `@revision` (a branch, a tag or a
  commit): the GGUF file with that quantization (Q4_K_M, then Q8_0, when none is given), or the repository's model
  directory. A copy already downloaded is used as it is, without asking the Hub, so a model on this machine opens
  at once and without a network; otherwise the Hub is asked which file the name means. `tensrun pull` always asks
  the Hub, and brings a copy up to date when the repository has moved on.

A repository that is not on this machine is downloaded by `tensrun pull -m org/name[:QUANT]`, or by `--download` on
`chat`, `run`, `serve`, `embed` and `rerank`. A name of a few words never downloads anything. Downloads go to the
Hugging Face cache (`~/.cache/huggingface/hub`, or HF_HOME, HF_HUB_CACHE), which huggingface-cli, transformers and other
local tools share: what one of them downloaded the others use without downloading again. Every file is checked against
the identity the Hub gives (the SHA-256 of a large file, git's blob id of a small one), and an interrupted download
resumes. HF_TOKEN (or `hf auth login`) gives a token for gated models; HF_HUB_OFFLINE=1 keeps tensrun off the network.
The downloads are tenslib's (its `hub` module), written in the cache's layout as huggingface_hub writes it.

`tensrun models` looks in the Hugging Face cache, the LLAMA_CACHE folder (else `~/.cache/llama.cpp`, with the names
older downloads there were made under), LM Studio's models folder (wherever LM Studio's settings put it), Ollama's
store (OLLAMA_MODELS, ~/.ollama/models), and any directories you add; `tensrun models -v` shows where it looked and
why. Ollama's safetensors models are listed but cannot be opened. A GGUF model split into parts opens by its first
part (`...-00001-of-00003.gguf`, the others found beside it by name), and Ollama's split models, whose parts are
unnamed blobs, open with their parts in the manifest's order.

What tensrun writes: the Hugging Face cache (downloads), the tags (below), the configuration file (when you ask),
the sockets and logs of the servers `--keep` starts ([Keeping the model loaded](scripts-and-server.md)), the conversations `/save` writes where you say, and,
while a Hugging Face directory whose experts are stored one tensor each is open, the stacked experts in
`~/.cache/tenslib` (deleted files, their space given back when the model closes). Nothing else.

**Your own folders of models:**

```text
tensrun models --add /data/models       read this folder too (GGUF files, model directories, Hugging Face caches)
tensrun models --remove /data/models    stop reading it
tensrun models --defaults off           read only your own folders, not the places above (on: read them again)
tensrun models -v                       the places read: which are built in, which were added, by whom and when
```

These change `~/.config/tenstag/config.toml` (TENSTAG_CONFIG names another file), which every program using tenstag
reads; the rest of the file, comments included, is kept as you wrote it. A folder added this way is recorded as
added by tensrun, with the date. Removing a folder that another program added, or that you wrote in by hand, asks
first (`-y` answers yes). The records are tenstag's own, so every program using it reads them. You can also edit
the file yourself, or name folders in TENSTAG_PATH (`:`-separated) for one run:

```toml
defaults = true                      # also look in the built-in places

[[location]]
path = "/data/models"

[names]
qwen = "Qwen/Qwen3-0.6B-GGUF:Q8_0"   # tensrun chat -m qwen
```

What each model is (architecture, parameters, quantization, and its kind: `chat`, `text` for a model without a
chat template, `embedding`, `reranker`, or `draft` for a drafter that runs beside its model) is read once and kept as
tags on the model (`architecture=qwen3`, `kind=chat` and so on, owned by `goldnode/tensrun`), in the tags that
programs using tenstag share, in its cache folder (`~/.cache/tenstag`, or TENSTAG_CACHE_DIR). Each command looks
only among the kinds it uses: `chat`, `run` and `serve`'s chat requests among language models, `embed` among models
for embeddings, `rerank` among rerankers, `--draft` among language models and drafters, so that `-m "qwen3 0.6"`
does not also mean Qwen3-Embedding-0.6B. `tensrun models` shows each model's kind, and on a machine with a GPU
whether the model fits wholly on it (`fits`) or runs partly on the CPU (`partly`), from its size and the GPU's
memory. They are a cache: delete them and tensrun works them out
again. Tags follow a model's contents, by a fingerprint of a few samples of it (about 33 MiB read once per model,
then remembered), so a model moved or copied keeps them; words in other programs' tags find models too. The first
`tensrun models` after many new models takes a while for that (under a second a model), later ones a few
milliseconds. The finding and tagging is the [tenstag](https://github.com/tenstag/tenstag) library's.

**tensrun's tags, for other programs.** Any program using tenstag can read them, by their owner:
`tags.of("goldnode/tensrun")` in Rust, `tags.of("goldnode/tensrun")` in Python. They are tensrun's to write and change;
read them as tensrun's account of a model, and work out anything you depend on yourself. tensrun describes GGUF
files and Hugging Face model directories, read from their headers (a GGUF file's metadata; a directory's
`config.json` and its weights' headers), never from a model's name. A key is left out where the model does not say.

| key | value |
|---|---|
| `kind` | what the model is for: `chat` (a language model with a chat template), `text` (one without), `embedding`, `reranker`, `draft` (a drafter that runs beside its model: a Gemma 4 assistant, a DSpark draft, a file of a model's MTP block alone) |
| `architecture` | a GGUF file's `general.architecture` (`qwen3`, `llama`); a directory's `model_type` (`qwen3`, `gemma3_text`), else its first `architectures` entry |
| `name` | a GGUF file's `general.name`; none for a directory |
| `parameters` | the number of values in all its tensors, every part of a split model, as a decimal integer (`751632384`) |
| `quantization` | a GGUF file's `general.file_type` by its usual name (`Q4_K_M`, `Q8_0`, `BF16`); a directory's `torch_dtype` (`BF16`, `F16`, `F32`) |
| `context` | the context it was trained for, in tokens: a GGUF file's `<architecture>.context_length`, a directory's `max_position_embeddings` |
| `chat_template` | `true` or `false`: whether it carries a chat template |
| `width` | its embedding width (`<architecture>.embedding_length`, a directory's `hidden_size`); for a projector file, the width of the embeddings it gives a model |
| `general_type` | a GGUF file's `general.type`: `model`, or `mmproj` for a picture projector (not listed as a model) |
| `projector` | a projector file's kind of vision tower (`qwen3vl_merger`, `gemma4v`) |
| `described` | a word with no value, written last: a model without it was not described in full, and tensrun describes it again |

The owner's version (`tags.of("goldnode/tensrun").version()`), now 4, is raised whenever tensrun describes models
differently (a new key, a changed rule); tenstag then gives the older tags to tensrun as missing, and each model is
described again the next time tensrun meets it. A program that reads these tags can check the version it was written
for. Nothing machine-specific is kept here: whether a model fits the GPU is worked out each time.

`--lenient` (on every command that reads a model) accepts files that break rules of their format, where they can still
be read, with a warning. By default such a file is refused.

## What it runs

- **Models**: Llama 2 and 3, Mistral, Mixtral, TinyLlama, SmolLM2 and SmolLM3, Qwen2 to Qwen3.5 (dense and with
  experts), DeepSeek-V2 and GLM-4.7-Flash, gpt-oss, Gemma 3 and 4, Phi-3 and Phi-4 mini, LFM2, LFM2.5 and LFM3,
  Granite 3 and 4, Spark X2.5, K2-Horizon, Mellum2, Flint and Ling 3.0, Hunyuan dense (Hy-MT2), Qwen3-VL, Qwen2.5-VL,
  Inkling-2-Mini, Qwen3-Next, Qwen4-35B-A3B and Qwen3.8-Flash-Next, Muse Glimmer, Nemotron 3.5 Lightning,
  DeepSeek-V4 and V4.1 and GLM-5.3-Flash (the last three checked on small models of their structure only), and
  PrismML's Hadamard-folded Bonsai files (on the CPU); pictures for Qwen3.5, Qwen3-VL, Qwen2.5-VL and Gemma 4; and for
  embeddings and reranking Qwen3-Embedding and the BERT family (bge, bge-m3, nomic-embed-text, rerankers). tenslib's
  [docs/models.md](https://github.com/tenslib/tenslib/blob/main/docs/models.md) has the full list.
- **GGUF files** in every GGUF number format, with each kind of tokenizer GGUF files carry.
- **Hugging Face directories** (`config.json`, `*.safetensors`, and `tokenizer.json` or `tokenizer.model`), read as
  they are: no converted copy is kept. Sampling defaults and stop tokens come from `generation_config.json`, as in
  transformers (so a directory with `do_sample` false gives greedy replies unless you pass `--temp`); pictures through
  the directory's own vision tower (Qwen3.5, Qwen3-VL, Qwen2.5-VL, Gemma 4); gpt-oss with its MXFP4 experts. A model
  whose experts are stored one tensor each and are too large to stack in memory (Qwen3-30B-A3B, GLM-4.7-Flash) has the
  stacks written to deleted files in `~/.cache/tenslib`: disk space as large as the experts, while it is open.
  Inkling-2-Mini's directory too, with its NVFP4 and MXFP8 experts, and the FP8 directories of DeepSeek-V4, V4.1
  and GLM-5.3-Flash. Not yet: audio, other quantised checkpoints (bitsandbytes, GPTQ, AWQ), and the directories of
  Qwen4 and Qwen3.8-Flash-Next (GGUF files only, as tenslib's docs/models.md lists).
- **A GPU** needs an NVIDIA RTX 20 series card or later and an NVIDIA driver from 525.60 (December 2022) or later,
  or a Mac with Apple silicon.
