# Chatting: options, GPU use and speed

Part of the guide to [tensrun](../README.md). `tensrun chat --help` lists every option.

## The basics

A `<model>` is a .gguf file or a Hugging Face model directory, or a name (see [Finding and downloading models](models.md)),
given with `-m` (`--model`) to every command that takes one. `tensrun chat` without `-m` lists the models on this
machine to choose from: type a number, or words to narrow the list. A name that matches several models gives the
same choice among them.

`inspect` reads GGUF files, safetensors files and Hugging Face model directories; `devices` lists the CPU and the
NVIDIA GPUs, with their memory (and, in a container with a memory limit, that limit and what is available within
it). For example:

```text
$ tensrun chat -m qwen2.5-0.5b-instruct-q4_k_m.gguf --system "Be brief."
Loaded qwen2.5-0.5b-instruct-q4_k_m.gguf in 1.5 s: 0.4 GiB in GPU memory (cuda:0)
qwen2: 24 layers, width 896, context 8192 tokens, on cuda:0 (NVIDIA GeForce RTX 5060 Ti), 8 CPU threads, fast mode
Type a message and press Enter. /help lists commands.
> What is the capital of France?
Paris
[23 prompt tokens 2599.5/s, 1 generated 396.2/s, context 24/8192]
```

While a model loads, a line shows how far it has got and where the weights are going (`Loading ... into GPU memory
(cuda:0): 45%`); weights that stay in CPU memory are read in from the file then, rather than during the first
reply. `-q` (`--quiet`) shows only the replies, warnings and errors: no loading line, model summary, speed line or
download progress.

`tensrun chat --help` lists the options: context size, threads, sampling (`--temp`, `--top-k`, `--top-p`, `--min-p`,
`--typical-p`, `--top-n-sigma`, `--dynatemp-range`, `--mirostat`, `--repeat-penalty`, `--seed`), a system prompt, a
replacement chat template and a reply length limit. Sampling options you leave out take the model file's recommended
values, then the defaults that go with its format. At the prompt, `/help` lists the commands (`/reset`, `/system`, `/params`,
`/model`, `/models`, `/memory`, `/plan`, `/save`, `/load`, `/exit`). `/model` shows what the model is: its file,
architecture, size, number format and context; `/model <name>` changes to another model, keeping the conversation,
and `/models [words]` lists the models to change to. `/memory` shows where memory goes: the weights and the cache on
the GPU or in CPU memory, the draft model's, what tensrun holds on the GPU and what is free there, and the CPU
memory available (within a container's limit, when there is one). `/plan` shows how the model was placed between CPU
and GPU, the other ways considered and their predicted speeds. Ctrl-C stops a reply.

## Colour

On a terminal, warnings are yellow, errors red, and the lines about the model, its loading and its
speed dim, so that the replies stand out. `--color never` (or the NO_COLOR environment variable) turns colour off,
`--color always` keeps it when the output goes elsewhere.

## GPU

With an NVIDIA GPU, or on a Mac with Apple silicon, `chat` uses it without being asked (`--device auto`).
`--device cpu` keeps to the CPU, `--device cuda:N` (or `--device metal` on a Mac) asks for a GPU and fails if it
cannot be used, and
`tensrun devices` lists what there is. In the exact mode (`--mode exact`) replies are the same on every device, to
the last bit of every logit. A model that fits runs entirely on the GPU. A mixture-of-experts model too large for it
keeps some of its experts on the CPU and runs everything else on the GPU. On an NVIDIA GPU, part of the memory is
then kept for the experts a reply is using, from the blocks whose experts are in CPU memory: a token uses a few of
each block's experts and mostly the ones the tokens before it used, so the GPU computes most of them and the CPU the
rest (Qwen3-30B-A3B Q4_K_M on a 16 GB card generates at 143 tokens a second so, against 78 without).
`--expert-store off` leaves that out, and `--expert-store <GiB>` sets the memory for it. In the fast mode the CPU and
the GPU round an expert's result differently, so a reply can depend on which experts the GPU held when it began;
the exact mode's replies do not. Any other model too large
keeps what does not fit in CPU memory and runs everything else on the GPU: those weights are copied to the
GPU for each prompt, which keeps prompts nearly as fast as a model that fits, and computed by the CPU when
generating, which is slower. A long prompt is read block by block then, so that what is copied crosses to the GPU once
for all of it, whichever kind of model it is. Only when its cache does not fit on the GPU either is a model split with
the rest of the work on the CPU, more slowly still. `--gpu-memory <GiB>` sets a lower limit.

## Reasoning

Models that reason before answering (Qwen3's `<think>` blocks, gpt-oss's analysis channel,
K2-Horizon's `<ifm|think>` blocks, which its prompt opens) are shown with the reasoning dimmed and the markers left
out; without colour (the output not a terminal, or colour off), the reply is written as the model wrote it.

## Modes

`--mode fast` is the default. `--mode exact` computes every matrix product exactly in float32, in one
defined order: the reply does not depend on the device, and the numbers follow the model's own definition as closely
as float32 allows. `--mode fast` rounds the input of each product to 8-bit integers per small block before
multiplying, and on a GPU (RTX 30 series or later) rounds a prompt's attention to half precision. That makes prompts
faster on the CPU (1.4 to 2.3 times) and on a GPU (3 to 9 times, on an RTX 30 series card or later), and generation
faster on a GPU (1.04 to 1.23 times, measured on 20 models); on the CPU generation is limited by how fast memory
delivers the weights, in either mode. It changes the numbers a little: the logits move by about 0.2 to 1.2 on most
models. In the fast mode a reply can differ between devices and from the exact mode, usually from the point where
two next words were almost equally likely. Choose fast for speed, exact
for reproducible results or for checking a model.

`--mode fp4` is the fast mode with prompts read in 4 bits, for model files whose weights are NVFP4 or MXFP4, on an
RTX 50 series GPU. Products of those weights in a call of 32 tokens or more (reading a prompt), the experts of a
mixture included, round their input to the same 4-bit format and run on the GPU's 4-bit tensor cores; generating,
and checking drafts, stays at 8 bits. On an RTX 5060 Ti, Llama-3.1-8B in NVFP4 reads prompts at 6,099 tokens a
second, against 2,377 in the fast mode, and gpt-oss-20b (MXFP4 experts) at 6,256 against 4,842. It moves the numbers
further than the fast mode: after a prompt of 1,024 tokens read so, the next-token distributions of a reply differ
from the exact mode's by a KL divergence of 0.0015 on average on Llama-3.1-8B (the fast mode: 0.0002) and 0.051 on
gpt-oss-20b (the fast mode: 0.036), and its results are not the same on other hardware. Everything else is the fast
mode: other weights, tensors the file marks to keep 8 bits, and any other GPU, where tensrun says when the model
loads that the mode is off.

## The KV cache at 8 bits

In the fast mode tensrun stores the attention's keys and values at 8 bits (Q8_0) by default,
in about half the memory of 16 bits, so that twice the context fits beside the model, and long conversations slow
down less. Llama-3.1-8B Q4_K_M on a 16 GB card, tokens per second generated after a prompt of each length:

| context | F16 cache | Q8_0 (the default) | Q4_0 |
|---|---|---|---|
| 1,000 | 79.6 | 77.7 | 78.2 |
| 8,000 | 65.7 | 70.0 | 73.5 |
| 32,000 | 42.1 | 50.7 | 58.3 |
| 64,000 | 28.7 | 37.1 | 45.1 |

The cache is rotated before it is quantised (a Hadamard transform that spreads each head's outliers over its block),
which keeps the loss small: on the same model the next-token probabilities move by a KL divergence of 0.0005 with
Q8_0 and 0.004 with Q4_0 after 16,000 tokens (a Q4_K_M file of the model moves them by about 0.09). `--cache-type-k
f16 --cache-type-v f16` gives the 16-bit cache, `q4_0` a quarter of its memory. The exact mode keeps 16 bits, and so
does a model that does not run wholly on the GPU, or whose heads do not suit the quantised blocks; so do embeddings
and scores, whose vectors are the model's own. With a context too long for a 16-bit cache beside the model, the
quantised one keeps everything on the GPU: Llama-3.1-8B with a context of 131,072 tokens and an 11,000-token prompt
ran at 4.1 tokens/s with F16 (only its matrix products on the GPU) and 55 with Q8_0.

## Draft tables

A model has phrasings of its own that it uses again and again. A draft table lists, for runs of 2
to 8 tokens, what the model most often wrote next, learnt from its own replies; tensrun proposes from it where prompt
lookup has nothing, and the model checks every proposal in one pass. Llama-3.1-8B and Llama-3.2-1B generate 1.19 times
as fast with their tables (82.6 to 97.9 tokens a second for the 8B; how-to answers 1.25, writing 1.08). A table is a
file of tens of MB that comes with a model: in the GGUF file's metadata (other programs load the file as usual and
ignore it), beside it as `<model name>.tdt`, or as `draft-table.tdt` in a Hugging Face directory. `--draft-table FILE`
names one, `--draft-table off` uses none. One table serves every quantisation of a model, and its directory: a table
from Llama-3.2-1B Q4_K_M's replies gave its BF16 weights the same 1.20. In the fast mode only; the exact mode gains
too little from it.

## Learning from your chats: off unless you turn it on

tensrun can learn from your chats to answer faster later.
**Nothing from your chats is kept on disk unless you turn learning on.** The first time you chat at a terminal,
tensrun asks whether to, and keeps your answer in its config file (`~/.config/tensrun/config.toml`, or
`%APPDATA%\tensrun\config.toml` on Windows: `learn = true` or `learn = false`). `--learn` or `--no-learn` decides for one
run, whatever the file says. A script, a server, or anything not at a terminal is not asked, and does not learn
unless the file or a flag says so.

With learning on, tensrun keeps two things, on this computer and readable by you alone:

- **Long prompts it has seen twice.** A beginning of 1,000 tokens or more (an agent's instructions, a document asked
  about again) is kept in `~/.cache/tensrun/prompts` (`$XDG_CACHE_HOME/tensrun/prompts` where that is set;
  `%LOCALAPPDATA%\tensrun\prompts` on Windows), and a later run that begins the same way starts from it instead of
  reading it again: `tensrun run` with the same 2,700-token instructions took 2.4 s, then 1.6 s from the third run (6.0
  and 1.9 s in the exact mode, the same reply). The files hold your prompts in the model's own form; they take at
  most `--prompt-cache-disk` GiB (10), the least recently used going first. The exact mode's reply is the same either
  way; the fast mode's can differ a little, as it does wherever a prompt is read in parts. Not for models with a
  recurrent state (Qwen 3.5, LFM2), pictures, or an MTP head.
- **The phrases each model writes to you.** A draft table for each model, built from its own replies to you, so that
  it gets quicker at the kind of thing you ask for: Llama-3.1-8B, after answering 150 questions, generated new answers
  1.08 times as fast; after 600, 1.12 times (83.9 to 94.0 tokens a second; code 1.19 times). After each reply,
  tensrun notes which token followed each run of 2 to 8 tokens in it; it proposes from runs it has seen at least
  twice, where nothing else proposes, and the model checks every proposal, so the reply is the model's own. (In the
  fast mode, any drafting can change a reply now and then: the GPU adds up a check of several tokens in another order
  than one token, and where two words are nearly equally likely the other can win. The exact mode does not propose
  from tables.) The tables are in `~/.cache/tensrun/draft-tables/` (`%LOCALAPPDATA%\tensrun\draft-tables\` on
  Windows), one for each model, below about 40 MB each. They hold token numbers and hashes of runs of them, no text as
  written, but they are a summary of what the model wrote to you: treat them as you would your chat history.

`tensrun cache` says whether learning is on, what is kept and where; `tensrun cache clear` removes it all. Turning
learning off stops tensrun using and adding to what is kept; `tensrun cache clear` removes it. (tensrun 0.1.0 kept long
prompts on disk without asking; a later version leaves what it kept where it is, unused, and says so when it asks.)

## Prompts read once in a server

A server (`tensrun serve`, and the one `--keep` starts) keeps the conversations a
model moves on from in the computer's memory, never on disk (`--prompt-cache`, 4 GiB a model), and starts a request
from the one it begins as: two conversations with 2,800-token instructions in turn, Llama-3.1-8B, read their prompts in
30 ms instead of 860 from the second round. They go when the server stops.

## Prompt lookup

By default tensrun looks back through the conversation for the last place where the reply's
latest three or four tokens appeared, and proposes the tokens that followed there for the model to check, several in one
step, the way a draft model's are checked (below). The reply is the same, token for token in the exact mode; only the
speed changes. Where a reply repeats what is already in the conversation (returning code or text with a few changes,
quoting, rewriting) it is two to three times as fast; elsewhere it proposes little and costs next to nothing.
`--lookup N` sets the most tokens proposed at a time (14 by default), `--lookup 0` turns it off, and a draft model
proposes instead where there is one. On a mid-range RTX 50 series GPU (16 GB), in tokens per second, alone and with
lookup:

| model | mode | a 300-token essay | returning a 50-line module with one name changed |
|---|---|---|---|
| Llama-3.1-8B Q4_K_M | exact | 73.6 / 73.3 | 72.6 / 152 |
| Llama-3.1-8B Q4_K_M | fast | 82.0 / 82.7 | 81.2 / 248 |
| Qwen3.5-0.8B Q4_K_M | exact | 377 / 367 | 396 / 905 |
| Qwen3.5-0.8B Q4_K_M | fast | 410 / 408 | 434 / 1,331 |

It is not used, with a warning, where several tokens' check costs more than it saves: the exact mode with a model
partly on the CPU, and a mixture of experts not wholly on the GPU.

## The model's own MTP block

Some Qwen 3.5, 3.6 and Qwen4 files keep a multi-token-prediction block (files
converted from the publisher's directory, or published with "MTP" in their name). `--mtp` drafts with it, three tokens
at a time by default (`--mtp N` for N): no second file, the same reply.
Where the block comes as a file of its own beside the model (unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`), give that
file as `--draft`. On Qwen3.5-4B Q8_0 in the fast mode (on the GPU above) generation goes from about 79 to 91-140 tokens
per second, depending on the reply; on very small models a step costs too little for it to pay. It needs the GPU, is
not used where some of a mixture's experts are on the CPU (the check of several tokens then costs more than it
saves), and a draft model (`--draft`) proposes instead where there is one. `tensrun run -v` shows how many drafted tokens were kept.

## A draft model

`--draft <model>` names a small model of the same family (the same vocabulary), which proposes a
few tokens at a time (`--draft-max`, 3 by default) for the model to check in one step: speculative decoding. The
reply is the one the model gives alone, token for token, with any sampling settings: each token is still drawn from
the model's own probabilities, in the same order, and a proposal is kept only where it is what was drawn. Only the
speed changes. (In the fast mode, a model larger than the GPU has less room beside its draft, so a few more of its
weights are computed by the CPU, which rounds differently: its reply can differ from the reply without a draft
unless both runs are given the same `--gpu-memory`.) It pays where the model is slow to step and the draft is good
at guessing it, for example:

<!-- speed:tensrun drafts -->
(Measured 2026-11-17 on a mid-range RTX 50 series GPU (16 GB) and an 8-core 10th-generation Intel desktop CPU; 300-token essays, greedy; tokens per second.)

| model | draft | mode | alone | with `--draft` (3 at most) |
|---|---|---|---|---|
| llama-3.1-8b-instruct-q4_k_m | llama-3.2-1b-instruct-q4_k_m | fast | 80.5 | 130 |
| llama-3.1-8b-instruct-q4_k_m | llama-3.2-1b-instruct-q4_k_m | exact | 69.7 | 103 |
| qwen3.5-4b-bf16 | qwen3.5-0.8b-q4_k_m | exact | 44.1 | 62.3 |
| qwen3.5-4b-bf16 | qwen3.5-0.8b-q4_k_m | fast | 43.9 | 62.4 |
| qwen2.5-32b-instruct-q4_k_m | qwen2.5-0.5b-instruct-q4_k_m | fast | 3.7 | 5.7 |
<!-- speed:end -->

It is not used, with a warning that says why, where it would be slower or cannot work: a draft of more than a
quarter of the model's size, a mixture-of-experts model whose experts do not all fit on the GPU, the exact mode
with a model too large for the GPU, Qwen3.5 and LFM2 models running on the CPU, a draft with another
vocabulary, or a draft that does not fit wholly on the GPU.

## A Gemma 4 assistant

Google publishes small assistant models for Gemma 4 (`google/gemma-4-E2B-it-assistant`
and others, as `gemma4-assistant` GGUF files, some shipped in a model's repository as "MTP" files). Give one as the
draft, `--draft <assistant file>`, to a Gemma 4 model: it reads the model's own cache instead of keeping one, and
proposes `--draft-max` tokens at a time. On gemma-4-E2B-it in the fast mode, `--draft-max 1` or `2` takes generation
from about 131 to 164 tokens per second on the GPU above; in
the exact mode this small model is slower with it. The reply is the same either way.

## A DSpark draft

Inkling-2-Mini is published with a DSpark draft model (`dspark-Inkling-2-Mini-*.gguf`, the
`dflash` architecture). Give it as the draft, `--draft <dspark file>`, to an Inkling-2 model on the GPU: it reads the
model's hidden states of every position and proposes `--draft-max` tokens (7 at most) in one pass. About six in ten of
three proposals are kept, and the reply is the model's own; it is not faster with this model, whose check of several
tokens costs more than it saves: on the GPU above in the fast mode generation goes from 64 to between 53 and 58
tokens per second (a file small enough to be wholly on the GPU). It is used in the fast mode only, and not in the
exact mode. The other `dflash` drafts (DFlash,
DFlash2) are refused.

## What it is doing

`-v` says what tensrun decided (where the model runs and how much of it went where, the
context, and every automatic recovery), `-vv` why (the free memory it found, the sizes, the speeds it predicted for
each way of splitting a model), `-vvv` step by step. Without it tensrun prints warnings only: one line when it
recovers from something in a way that changes how the model runs. `--log-level` (off, error, warn, info, debug,
trace) or the `TENSRUN_LOG` environment variable choose the level by name. The messages go to standard error. `-q`
says less than the default (above).
