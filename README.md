# tensrun

Run AI models on your own machine: chat in the terminal, answer scripts, or serve the OpenAI-compatible API to
other programs. tensrun is a single program: it loads the model itself, with nothing else to install or start.

**Nothing from your chats is kept on disk unless you turn learning on.** The first time you chat at a terminal,
tensrun asks; with learning on, it remembers long prompts and the phrases each model writes to you, on this computer
alone, and answers faster for it. `--learn` and `--no-learn` decide for one run ("Learning from your chats" below).

tensrun is the command-line program of the [tenslib](https://github.com/tenslib/tenslib) libraries (tenslib's
README, "The libraries it is built from").

```bash
cargo install tensrun
```

`cargo install` builds it from source ([Rust](https://rustup.rs) needed). The
[GitHub Releases](https://github.com/goldnode/tensrun/releases) have it built for Linux (x86-64 and ARM), macOS (Apple
silicon and Intel) and Windows, as archives to unpack and run, and for Linux as `.deb` and `.rpm` packages too. The
Linux and Windows builds have NVIDIA GPU support where NVIDIA's driver is there, and the macOS build for Apple silicon
uses the Mac's GPU (nothing else to install for either).

On Debian, Ubuntu, Fedora, RHEL and its clones, and openSUSE, [packages.goldnode.org](https://packages.goldnode.org/)
has the same packages in signed repositories, so that tensrun is updated with the rest of the system: once the
repository is added as that page shows, `sudo apt install tensrun` (or `dnf`, or `zypper`).

```text
tensrun chat [-m <model>] [options]         talk to a model
tensrun inspect -m <model>                  show what is in a model file
tensrun models [words]                      list the models on this machine
tensrun pull -m <org/name[:quant]>          download a model from the Hugging Face Hub
tensrun devices                             list the CPU and the GPUs
tensrun run -m <model> [prompt]             answer one prompt (or standard input) and leave: for scripts
tensrun serve [-m <model>] [options]        serve the models on this machine to other programs (the OpenAI API)
tensrun embed -m <model> [text]...          the embeddings of texts, for a model made for them
tensrun rerank -m <model> <query> <document>...   score documents against a query, with a reranking model
tensrun ps                                  list the models kept loaded in the background (--keep)
tensrun stop [-m <text> | --all]            stop the only one, every one whose name holds the text, or all
tensrun cache [clear]                       what learning from your chats keeps (off unless turned on), or remove it
```

A `<model>` is a .gguf file or a Hugging Face model directory, or a name (see "Finding and downloading models"),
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

**Colour.** On a terminal, warnings are yellow, errors red, and the lines about the model, its loading and its
speed dim, so that the replies stand out. `--color never` (or the NO_COLOR environment variable) turns colour off,
`--color always` keeps it when the output goes elsewhere.

**GPU.** With an NVIDIA GPU, or on a Mac with Apple silicon, `chat` uses it without being asked (`--device auto`).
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
generating, which is slower. Only when its cache does not fit on the GPU either is a model split with the
rest of the work on the CPU, more slowly still. `--gpu-memory <GiB>` sets a lower limit.

**Reasoning.** Models that reason before answering (Qwen3's `<think>` blocks, gpt-oss's analysis channel,
K2-Horizon's `<ifm|think>` blocks, which its prompt opens) are shown with the reasoning dimmed and the markers left
out; without colour (the output not a terminal, or colour off), the reply is written as the model wrote it.

**Modes.** `--mode fast` is the default. `--mode exact` computes every matrix product exactly in float32, in one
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

**The KV cache at 8 bits.** In the fast mode tensrun stores the attention's keys and values at 8 bits (Q8_0) by default,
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

**Draft tables.** A model has phrasings of its own that it uses again and again. A draft table lists, for runs of 2
to 8 tokens, what the model most often wrote next, learnt from its own replies; tensrun proposes from it where prompt
lookup has nothing, and the model checks every proposal in one pass. Llama-3.1-8B and Llama-3.2-1B generate 1.19 times
as fast with their tables (82.6 to 97.9 tokens a second for the 8B; how-to answers 1.25, writing 1.08). A table is a
file of tens of MB that comes with a model: in the GGUF file's metadata (other programs load the file as usual and
ignore it), beside it as `<model name>.tdt`, or as `draft-table.tdt` in a Hugging Face directory. `--draft-table FILE`
names one, `--draft-table off` uses none. One table serves every quantisation of a model, and its directory: a table
from Llama-3.2-1B Q4_K_M's replies gave its BF16 weights the same 1.20. In the fast mode only; the exact mode gains
too little from it.

**Learning from your chats: off unless you turn it on.** tensrun can learn from your chats to answer faster later.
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

**Prompts read once in a server.** A server (`tensrun serve`, and the one `--keep` starts) keeps the conversations a
model moves on from in the computer's memory, never on disk (`--prompt-cache`, 4 GiB a model), and starts a request
from the one it begins as: two conversations with 2,800-token instructions in turn, Llama-3.1-8B, read their prompts in
30 ms instead of 860 from the second round. They go when the server stops.

**Prompt lookup.** By default tensrun looks back through the conversation for the last place where the reply's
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

**The model's own MTP block.** Some Qwen 3.5, 3.6 and Qwen4 files keep a multi-token-prediction block (files
converted from the publisher's directory, or published with "MTP" in their name). `--mtp` drafts with it, three tokens
at a time by default (`--mtp N` for N): no second file, the same reply.
Where the block comes as a file of its own beside the model (unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`), give that
file as `--draft`. On Qwen3.5-4B Q8_0 in the fast mode (on the GPU above) generation goes from about 79 to 91-140 tokens
per second, depending on the reply; on very small models a step costs too little for it to pay. It needs the GPU, is
not used where some of a mixture's experts are on the CPU (the check of several tokens then costs more than it
saves), and a draft model (`--draft`) proposes instead where there is one. `tensrun run -v` shows how many drafted tokens were kept.

**A draft model.** `--draft <model>` names a small model of the same family (the same vocabulary), which proposes a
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

**A Gemma 4 assistant.** Google publishes small assistant models for Gemma 4 (`google/gemma-4-E2B-it-assistant`
and others, as `gemma4-assistant` GGUF files, some shipped in a model's repository as "MTP" files). Give one as the
draft, `--draft <assistant file>`, to a Gemma 4 model: it reads the model's own cache instead of keeping one, and
proposes `--draft-max` tokens at a time. On gemma-4-E2B-it in the fast mode, `--draft-max 1` or `2` takes generation
from about 131 to 164 tokens per second on the GPU above; in
the exact mode this small model is slower with it. The reply is the same either way.

**A DSpark draft.** Inkling-2-Mini is published with a DSpark draft model (`dspark-Inkling-2-Mini-*.gguf`, the
`dflash` architecture). Give it as the draft, `--draft <dspark file>`, to an Inkling-2 model on the GPU: it reads the
model's hidden states of every position and proposes `--draft-max` tokens (7 at most) in one pass. About six in ten of
three proposals are kept, and the reply is the model's own; it is not faster with this model, whose check of several
tokens costs more than it saves: on the GPU above in the fast mode generation goes from 64 to between 53 and 58
tokens per second (a file small enough to be wholly on the GPU). It is used in the fast mode only, and not in the
exact mode. The other `dflash` drafts (DFlash,
DFlash2) are refused.

**What it is doing.** `-v` says what tensrun decided (where the model runs and how much of it went where, the
context, and every automatic recovery), `-vv` why (the free memory it found, the sizes, the speeds it predicted for
each way of splitting a model), `-vvv` step by step. Without it tensrun prints warnings only: one line when it
recovers from something in a way that changes how the model runs. `--log-level` (off, error, warn, info, debug,
trace) or the `TENSRUN_LOG` environment variable choose the level by name. The messages go to standard error. `-q`
says less than the default (above).

## Scripts, other programs, and keeping a model loaded

**One prompt, one reply.** `tensrun run` answers a prompt and leaves. The prompt comes from the command line or
from standard input; the answer goes to standard output and nothing else does, so it can be piped on. The model's
reasoning is left out (`--reasoning` shows it on standard error); `-v` shows the loading and the token counts.

```text
tensrun run -m qwen3 "Name three colours."
git diff | tensrun run -m qwen3 --system "Write a commit message for this diff."
```

**An answer a program can read.** `--json-schema` holds the answer to a JSON schema (given itself, or as a file):
the answer is JSON that fits it, with its properties in the schema's order, whatever the model would have written
otherwise. A model that reasons still reasons first. `--json-schema '{}'` asks for any JSON object. `--grammar`
holds the whole reply to a grammar in GBNF (a form of BNF). Both work with `--api` and `--keep` too.

```text
$ tensrun run -m qwen3 --json-schema '{"type":"object","properties":{"city":{"type":"string"},
    "country":{"type":"string"},"founded_year":{"type":"integer"}},
    "required":["city","country","founded_year"]}' "Tell me about Paris."
{ "city": "Paris", "country": "France", "founded_year": 1066 }
$ tensrun run -m qwen3 --grammar 'root ::= "yes" | "no"' "Is water wet?"
no
```

**Tools.** `--tools` gives the model functions it may call (OpenAI's function objects as JSON: one, or a list, or
a file that holds them). When the model calls one, the call is printed as a line of JSON after any answer; running
the function, and telling the model its result, is the calling program's. `--tool-choice required` makes the model
call, `--tool-choice <name>` makes it call that function, `none` forbids it. Each model family writes its calls in
its own way, and tensrun reads each family's form. A model whose chat template knows no tools (many small models)
is given them in a generic form, as text in the system message with the reply held to a call or an answer, so
tools work with it too; how well is up to the model.

```text
$ tensrun run -m qwen3 --tools '{"name":"get_weather","description":"Get the current weather for a city",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}' \
    "What is the weather in Paris right now?"
{"name":"get_weather","arguments":{"city":"Paris"}}
```

A model that must call (`required`, or a name) and will not can write text until its limit: give such a run
`--max-tokens`.

The JSON is always well formed and fits the schema. Whether its values are right is the model's doing: that was a
small model's answer, and another run gave 1805. A reply cut short by `--max-tokens` can end before the JSON does.

**Pictures.** A model with a vision tower can be shown pictures: `--image` shows a PNG or JPEG with the prompt, and
can be given more than once. Qwen3.5's models, Qwen3-VL, Qwen2.5-VL and Gemma 4's so far (E2B, E4B and the 26B A4B). The tower is a second file, the
model's *projector*, published beside the model as `mmproj-...gguf`. tensrun finds it on its own among the
projector files in the stores it reads, where one is surely that model's (it names the same model, and its kind and
size fit; one in the model's own folder is preferred), takes the most precise one where there are several number
formats, and says which it took; `tensrun models` shows in its `pictures` column which models have one. Where a
projector only may be the model's (it fits, and names another model), nothing is guessed: at a terminal tensrun
asks, elsewhere it lists them. `--mmproj <file>` names the projector yourself, and is needed for a model given as a
path with its projector elsewhere. A model that is a Hugging Face directory (Qwen3.5, Gemma 4) needs no projector
file at all: its vision weights are in the directory, and tensrun uses them from there (they give the very values of
a converted projector file).

```text
$ tensrun run -m Qwen3.5-0.8B-Q4_K_M --image diagram.png "Describe this image in one sentence."
pictures: using the projector .../Qwen3.5-0.8B-GGUF/mmproj-F32.gguf (ALL_F32)
This image displays a collection of black, rectangular shapes arranged in a grid-like pattern against a white background.
```

A picture's EXIF orientation is applied. A GGUF model sees a picture at the size its file's settings give it, a
model read from its publisher's directory at the size the publisher's processor gives it in transformers.

`tensrun serve` loads the model's projector at its start where one is surely the model's (or `--mmproj <file>`),
and takes images in requests the way OpenAI's API carries them (an `image_url` part
with a `data:` URL). In `tensrun chat`, `/image <file>` shows a picture with your next message, also when talking
to a server whose model takes pictures (`--api`, `--keep`).

**Keeping the model loaded.** Loading takes seconds, and a script that asks ten questions should pay for it once.
With `--keep <time>` (on `run` and `chat`; 10 minutes when no time is given) the model is held by a background
tensrun, started by the first run (which shows its loading as usual), which leaves by itself when no request has
come for that long:

```text
tensrun run --keep 10m -m llama-3.1-8b "..."    2.9 s: starts the background server, which loads the model
tensrun run --keep 10m -m llama-3.1-8b "..."    0.6 s: the model is there
tensrun ps                                      the models kept: where each runs, its memory, when it leaves
tensrun stop                                    end it now (with several kept: -m <text> ends every one whose
                                                name holds the text, --all every one)
```

The replies are the same as without `--keep` (the same code answers), and a chat with `--keep` reuses the server's
cache from turn to turn. Runs share a server when they use the same model with the same device, mode, context and
other settings fixed at loading (`--ctx`, `--cache-type-k`, `--lookup`, `--draft` ...); sampling options (`--temp`,
`--seed` ...) go with each request. A run waits while the server loads its model, for 30 minutes at most. The
servers listen only on Unix sockets in a folder of yours alone (`$XDG_RUNTIME_DIR/tensrun`, else `tensrun-<user>`
in the temporary directory; owned by you, and open to nobody else), not on the network; each server's output is
kept in a log file beside its socket.

**Serving other programs.** `tensrun serve` serves the models on this machine over the API that OpenAI's services
speak, so that programs written for it can use them: OpenAI's own libraries, chat front ends, editors, `curl`.

```text
$ tensrun serve
serving the 97 models on this machine at http://127.0.0.1:8080/v1, each loaded when a request names it (Ctrl-C stops)

$ curl http://127.0.0.1:8080/v1/chat/completions \
    -d '{"model":"qwen3 0.6b q8","messages":[{"role":"user","content":"Why is the sky blue?"}]}'
```

`GET /v1/models` lists every model the server can be asked for: the language models, and the models for embeddings
and reranking, that `tensrun models` lists, each with its kind, size and whether it is the one in memory (`meta`). A
request's `model` names one as `-m` would: its id as listed, a nickname, a Hugging Face repository already
downloaded, or a few words (a path is not taken from a request). Each endpoint looks among the models that can answer
it: chat and completions among language models, `/v1/embeddings` among models for embeddings, `/v1/rerank` among
rerankers. The model asked for is loaded then, and the request waits while it loads. It is loaded beside the models
already in memory where it is expected to fit (its files, a tenth more and 1 GiB, against the GPU's free memory, or
the CPU's on a machine without one); where it does not, or where 3 models are in memory already (`--max-models N`; 1
keeps one at a time), the least recently used leave first. A model larger than the GPU has it to itself. A model no
request has used for 5 minutes leaves memory, and the next request that names it loads it again; `--unload-after
<time>` sets that time (`90s`, `10m`, `2h`, or `never`). A name no model has is answered with status 404, and one
that several models match with 400 and their ids. `tensrun serve -m <model>` loads that model at the start; it
answers a request that names no model, or a name no model on this machine has, where it is a model for that
endpoint (a request for embeddings that names no model is refused with 400 when the `-m` model is a chat model);
its draft, `--mmproj` and `--chat-template` are its own; and it stays in memory however long it is unused, unless
`--unload-after` is given. Every other setting (the mode, the context, the device, sampling defaults) applies to
every model. Without `-m`, a request that names no model goes to the only model in memory that can answer it, and
is refused with 400 where there is not exactly one.

With OpenAI's Python library: `OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")`. It serves chat
completions and plain completions, whole or streamed, and the model list; a reply's reasoning comes apart from its
answer (`reasoning_content`), and the next turn of a conversation reuses the cache of the one before.

By default the server listens on 127.0.0.1, so only programs on this machine can connect. It refuses a request
whose `Host` or `Origin` header names another site, so a web page open in a browser cannot call it; but any other
user of this machine can, unless you give a key with `--api-key` or listen with `--socket <path>` on a Unix socket of
yours alone. A key on the command line can be seen by other users of the machine (`ps` shows it): set the
TENSRUN_API_KEY environment variable instead, which `serve` reads when `--api-key` is not given. `--host 0.0.0.0`
opens the server to other machines: give it a key then. `--idle-exit <time>` stops the server when no request has
come for that long. Sampling options given to `serve` are the defaults for requests that give
none. Every answer carries `Server: tensrun/<version> (goldnode)`, as `tensrun -V` names the program. The server
listens from the start: a request that comes while a model is loading waits for it, and
`/tensrun/v1/info` says how far the loading has got. Tool calling is served as OpenAI's API has it (`tools`, `tool_choice`, the
reply's `tool_calls`, whole or streamed, and `tool` messages with the results), and structured output: OpenAI's
`response_format` (a JSON schema, or `json_object`) and the `json_schema` and `grammar` fields other local servers
take. Whether a
model reasons when a request does not say is its chat template's choice; `"chat_template_kwargs":
{"enable_thinking": true}` (or `false`) in a request says. With `--embeddings` and a model made for them
(Qwen3-Embedding: its file says how it pools its hidden states into one vector; or an encoder such as
bge-small-en-v1.5, bge-m3 or nomic-embed-text-v1.5, which serves embeddings alone; a plain BERT file says nothing of how it pools: `--pooling mean`, `cls` or `last` does) it also answers `POST /v1/embeddings`,
a vector for each input, as numbers or base64, normalised (the Euclidean norm by default); `dimensions` shortens
the vectors of a model whose publisher documents that (Qwen3-Embedding) and is refused for any other, rather than
ignored. Images in chat requests are taken where the model's projector is loaded (see "Pictures" above); a request
with an image for a model without one is refused with a message, not answered as if it had not asked. The server is
the tensserve library, the API's types tensapi's.

**Reranking.** `tensrun rerank -m <reranker> "query" "document one" "document two"` (the query, then the
documents) prints one line of JSON for each
document, best first: its index and score, as the model computes it (no sigmoid); `--top-n N` keeps the best. `tensrun serve
--reranking` answers `POST /v1/rerank` (also `/rerank`, `/v1/reranking`) in Jina's form (`documents`) and TEI's (`texts`, a
bare array, `return_text`). A reranker is a cross-encoder with a classification head: a BERT one (made keeping the pooler as
`cls`), an XLM-RoBERTa one such as bge-reranker-v2-m3 (a Hugging Face directory or a GGUF file) or a Qwen3 one
(Qwen3-Reranker-0.6B: the score is the probability of "yes", between 0 and 1). A BERT cross-encoder file converted
without its pooler, with the document's tokens given type 0, scores the documents in the opposite order to the
published model (the answering document last); tensrun refuses such a file and says how to convert it, rather than
return those scores.

**Embeddings.** `tensrun embed -m Qwen3-Embedding-0.6B "text" "another text"` prints one line of JSON for each text,
the vector as an array of numbers (a text on each line of standard input without arguments; `--normalize N` and
`--dimensions N` as above; `--api URL` asks a server started with `--embeddings`). The vectors agree with reference
implementations on the same file to within 5e-5 per value, and a GPU gives the CPU's bits.

**Another server's model.** `tensrun chat --api <address>` and `tensrun run --api <address>` talk to any
OpenAI-compatible server and load nothing here: `--api http://host:8080/v1`, with `--api-key` (or TENSRUN_API_KEY)
where the server asks for one. OPENAI_API_KEY is used for OpenAI's own API (`--api https://api.openai.com/v1`) and
never sent to another server. `-m` then names the model to that server.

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
the sockets and logs of the servers `--keep` starts (above), the conversations `/save` writes where you say, and,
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

## Alternatives

[llama.cpp](https://github.com/ggml-org/llama.cpp) is the most widely used program for running GGUF files, on more
kinds of hardware than tensrun (Vulkan, ROCm). tensrun reads the same files and the same model caches, takes
the same file for a Hugging Face repository name as its `-hf` option does, and its server takes the same extra request
fields (`json_schema`, `grammar`, sampling options). [Ollama](https://ollama.com) and [LM Studio](https://lmstudio.ai)
keep their own stores of models, which tensrun reads too. For serving many users on large GPUs,
[vLLM](https://github.com/vllm-project/vllm) and similar servers batch requests together, which tensrun does not.

The speed of the two on the same files:

<!-- speed:tensrun -->
(Measured 2026-11-19 to 2026-12-12 on a mid-range RTX 50 series GPU (16 GB) and an 8-core 10th-generation Intel desktop CPU; tokens per second.)

| | generation, exact / fast / llama.cpp | 500-token prompt, exact / fast / llama.cpp |
|---|---|---|
| Qwen2.5-0.5B Q4_K_M, GPU | 512 / 714 / 526 | 10,676 / 46,120 / 29,999 |
| Llama-3.2-1B Q4_K_M, GPU | 356 / 415 / 409 | 4,655 / 24,574 / 22,920 |
| Llama-3.1-8B Q4_K_M, GPU | 71.8 / 83.2 / 83.5 | 660 / 3,603 / 3,625 |
| gpt-oss-20b, GPU | 110 / 140 / 132 | 1,026 / 4,842 / 4,897 |
| Qwen3-30B-A3B Q4_K_M, larger than the GPU (2.6 of 17.1 GiB on the CPU) | 70.9 / 77.2 / 83.4 | 576 / 960 / 1,047 |
| Qwen2.5-32B Q4_K_M, larger than the GPU (4.0 of 18.1 GiB on the CPU) | 4.8 / 5.3 / 5.7 | 128 / 404 / 444 |
| Llama-3.2-1B Q4_K_M, CPU (8 threads) | 27 / 29 / 30 | 142 / 327 / 327 |
<!-- speed:end -->

In the fast mode tensrun is about as fast as the other program on most models; the exact mode generates at 65 to
110% of its speed and reads prompts more slowly, the price of the same result on every device. A Hugging Face
directory (BF16) runs at 92 to 100% of its generation speed on the same weights (converted to GGUF for it) and 1.2
to 7.5 times Hugging Face transformers'.

## Building

```bash
cargo build --release                         # with NVIDIA GPU support
cargo build --release --no-default-features   # without: no GPU code is compiled
cargo build --release --no-default-features --features metal   # on a Mac with Apple silicon: its GPU
```

It needs Rust 1.99 or later; in this directory rustup takes the version `rust-toolchain.toml` names. GPU
support needs nothing extra to build: no CUDA toolkit, Xcode or GPU. The program finds the NVIDIA
driver (or the Mac's GPU) when it runs, and on a machine without one it uses the CPU.

## A note on model files

tensrun maps model files into memory instead of copying them. Do not change or delete a model file while
tensrun is using it: the operating system cannot protect a mapped file from other programs, and tensrun
may crash.

## Working on it

```bash
make check
```

The comment standard is in [COMMENTING.md](COMMENTING.md).

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
