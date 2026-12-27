# Finding, downloading and running models

Part of the guide to [tensrun](../README.md).

## Choosing a model

`tensrun models` lists the models you already have. It looks in the places other programs keep them (the Hugging Face cache,
llama.cpp, LM Studio and Ollama), so there may be some already.

Anywhere you'd give a model, `-m` takes any of these:

- **A few words:** `-m "qwen3 0.6 q8"`. If they match more than one model, you get a list.
- **A name from the list:** `-m Qwen/Qwen3-0.6B-GGUF:Q8_0`, or `-m ollama:qwen3:0.6b`.
- **A file or folder:** `-m ~/models/my-model.gguf`.
- **A Hugging Face repository:** `-m org/name`, or `-m org/name:Q4_K_M` to choose the size. If you don't choose, it takes
  Q4_K_M, or Q8_0 if there isn't one. You can add `@revision` for a particular branch, tag or commit.
- **A nickname of your own:** see below.

If you already have a copy, tensrun uses it as it is and doesn't go online.

## Downloading one

```bash
tensrun pull -m org/name:Q4_K_M
```

Or add `--download` to `chat`, `run`, `serve`, `embed` or `rerank`, to download it and carry straight on. tensrun never
downloads anything unless you use one of those, and a few words on their own never start a download.

- Every file is checked once it's down, and a download that gets cut off carries on where it stopped.
- They go in the Hugging Face cache (`~/.cache/huggingface/hub`), which other tools share, so nothing gets downloaded twice.
- Running `tensrun pull` again fetches a newer version, if there is one.
- Some models need you to accept terms first. Do that on their page, then set `HF_TOKEN` or run `hf auth login`.
- `HF_HUB_OFFLINE=1` keeps tensrun off the internet.

## Your own folders and nicknames

```text
tensrun models --add /data/models       look in this folder too
tensrun models --remove /data/models    stop looking there
tensrun models --defaults off           look only in your own folders (on: look everywhere again)
tensrun models -v                       show everywhere it looks, and why
```

These are kept in `~/.config/tenstag/config.toml`, which you can also edit yourself. That's where nicknames go:

```toml
defaults = true                      # also look in the usual places

[[location]]
path = "/data/models"

[names]
qwen = "Qwen/Qwen3-0.6B-GGUF:Q8_0"   # tensrun chat -m qwen
```

Anything you've written there is kept, comments included. If another program added a folder, or you wrote it in by hand,
tensrun asks before removing it (`-y` says yes). To use some folders just once, set `TENSTAG_PATH`, with `:` between them.

## Reading the list

`tensrun models` shows what each model is for: `chat`, `text` (no chat template), `embedding`, `reranker`, or `draft` (a
helper for another model). If you have a graphics card, it also shows whether each one `fits` on it or would run `partly` on
the processor.

Each command only looks at the kinds it can use, so `tensrun chat -m "qwen3 0.6"` won't offer you Qwen3-Embedding-0.6B.

The first time you run it with lots of new models it takes a little while (under a second each), as it reads a bit of every
one. After that it's quick, and it still knows a model if you move it.

A model split into several files opens from the first one, and the rest are found by name. Ollama's safetensors models are
listed, but tensrun can't open them.

## What it runs

**Models:**

- Llama 2 and 3, Mistral, Mixtral, TinyLlama, SmolLM2 and SmolLM3
- Qwen2 to Qwen3.5 (dense and MoE), Qwen3-Next, Qwen3-VL, Qwen2.5-VL, Qwen4-35B-A3B and Qwen3.8-Flash-Next
- Gemma 3 and 4, Phi-3 and Phi-4 mini
- DeepSeek-V2 and GLM-4.7-Flash
- gpt-oss, Muse Glimmer, Nemotron 3.5 Lightning, NemoChonk Nano, Inkling-2-Mini
- LFM2, LFM2.5 and LFM3, Granite 3 and 4
- Spark X2.5, K2-Horizon, Mellum2, Flint, Ling 3.0, and Hunyuan dense (Hy-MT2)
- PrismML's Hadamard-folded Bonsai files (on the processor)
- DeepSeek-V4 and V4.1 and GLM-5.3-Flash. I've only been able to check these three on tiny models with the same structure,
  as the real ones are too big for my machines

**Pictures:** Qwen4-35B-A3B, NemoChonk Nano, Muse Glimmer 1.5, Qwen3.5, Qwen3-VL, Qwen2.5-VL and Gemma 4.

**Embeddings and reranking:** Qwen3-Embedding and the BERT family (bge, bge-m3, nomic-embed-text, and rerankers).

The [full list](https://github.com/tenslib/tenslib/blob/main/docs/models.md) is with tenslib.

**File types:**

- **GGUF**, in every number format, with every kind of tokenizer they come with.
- **Hugging Face model folders** (`config.json` and `*.safetensors`), read as they are, with no converting first. This doesn't
  yet include Qwen4 and Qwen3.8-Flash-Next (use a GGUF for those), or folders already quantised with bitsandbytes, GPTQ or AWQ.

Audio isn't supported yet.

**Graphics cards:** an NVIDIA RTX 20 series card or later with a driver from 525.60 (December 2022) or later, or a Mac with
Apple silicon.

## If a file is refused

tensrun checks a model file before using it, and refuses one that breaks the rules of its format. `--lenient` tells it to have
a go anyway where the file can still be read, with a warning.

## What tensrun writes to your disk

- the models you download
- its settings, when you ask it to change them
- the tags described below
- conversations, where you tell `/save` to put them
- a log and a socket for each server that `--keep` starts
- what it learns from your chats, but [only if you say yes](chat.md#learning-from-your-chats-off-unless-you-turn-it-on)
- temporary files in `~/.cache/tenslib` while some large MoE models are open from a Hugging Face folder (Qwen3-30B-A3B and
  GLM-4.7-Flash, for example). They take as much room as the model's experts, and go when it closes

Nothing else.

## For programmers: the tags

What tensrun works out about each model is kept as tags, by a small library called
[tenstag](https://github.com/tenstag/tenstag), in `~/.cache/tenstag`. They're only a cache, so you can delete them and tensrun
will work them out again.

Other programs can read them too, with `tags.of("goldnode/tensrun")` in Rust or Python. They come from what's inside the files,
never from a model's name, and a tag is left out where the file doesn't say.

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

`tags.of("goldnode/tensrun").version()` is 4 at the moment. It goes up whenever these change, so a program can check it's reading
the version it was written for. Please treat them as tensrun's notes: they can change, so work out anything you depend on
yourself.
