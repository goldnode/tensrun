# Changelog

## 0.7.6

- **Replies no longer go wrong after an emoji.** With some emoji in some places, `tensrun chat` and the server stopped showing the reply until it had ended, and
  then showed the rest with a piece of a word written twice ("shorterrter"). The model had written it properly. Every version before this one could
  do it, with many models. It was easiest to see with Nemotron 3.5 Lightning, which likes to end its thinking with a tick.
- NVIDIA's own folder of Nemotron Cascade 3 is no longer taken for a model of 4 layers. At 59 GB it is too large for us to have tried it whole; our GGUF
  files of it were never affected.

## 0.7.5

- **2-bit (Q2_0) files are much faster**, on NVIDIA cards, on Macs and on the processor, in the fast mode. On an RTX 5060 Ti, a 10.4 GB file of Nemotron
  Cascade 3 with most of its experts in Q2_0 writes at 177 tokens a second where it was 103, and reads a prompt of 3,579 tokens at 4,810 where it was
  1,650. With only 7 GB free it writes at 103 where it was 67. On an M6 Mac mini, Ternary-Bonsai-2-9B writes at 17 where it was 9.7.
- **Nemotron models write a little faster on an NVIDIA card**: Nemotron 3.5 Lightning by 3 to 5%.
- **Tool calls of models such as Gemma 4 no longer go wrong** when a tool has no parameters, when an argument is a list or an object, or when an optional
  argument comes after another one.
- **The server's answer to a refused request always arrives.** With a wrong API key or too large a request, a program could see a broken connection
  in place of the reason, most often on Windows.
- The exact mode's results are the same.

## 0.7.4

- **Mixtures of experts that don't quite fit on an NVIDIA card read long prompts much faster**, in the fast mode. Tokens a second before and after, on an
  RTX 5060 Ti, prompts of 3,500 to 3,900 tokens: with 15 GiB free, Qwen4-35B-A3B 950 and 2,750, Nemotron 3.5 Lightning 1,000 and 1,900,
  Qwen3-30B-A3B 2,670 and 3,180; Qwen3.5-35B-A3B with 13 GiB 1,880 and 2,760; Gemma 4 26B with 7 GiB 1,680 and 2,500. Qwen4 also writes faster,
  80 and 86, and Qwen3.5's mixtures by 3 to 4%. The exact mode's results are the same.
- The guides' speeds are measured again, beside llama.cpp b13842. The one for Gemma 4's assistants said to give `--draft` Google's folder, which tensrun
  can't read: it has to be a GGUF file.
- The Linux packages have manual pages: `man tensrun`, and one for each command, such as `man tensrun-chat`.
- `tensrun --version` prints the name and the version alone, without "(goldnode)" after them.

## 0.7.3

- **GLM-4.7-Flash, DeepSeek-V2 and Ling 3.0 read long prompts much faster** on an RTX 30 series card or later. On an RTX 5060 Ti, with prompts
  of 3,600 to 3,900 tokens, tokens a second before and after: GLM 861 to 2,180 with 15 GB free and 741 to 1,736 with 11, DeepSeek-V2-Lite 2,900 to
  6,010, and Ling-3.0-tiny 6,070 to 9,880. GLM also writes faster after a long prompt (56 to 76 with 15 GB free).

## 0.7.2

- **Macs are a good deal faster at changing a text you give them**, and at reading short messages. On an M6, Gemma 4 E2B gives a text back
  with changes at 118 tokens a second, where it was 68. Guessing ahead no longer slows down new writing.
- **Macs from before the M5 should read prompts much faster**, with most kinds of quantised file. With many of them they were hardly faster at
  reading than at writing. (Tried on an M6 with its newest hardware turned off, not on an older Mac yet.)
- **gpt-oss is much faster on an NVIDIA card that can't hold all of it.** With 9 GB free on an RTX 5060 Ti, gpt-oss-20b writes at 121 tokens a
  second where it was 52, and reads 4,000 tokens at 3,468 where it was 413.
- **Nemotron 3.5 Lightning reads long prompts about twice as fast** where it doesn't all fit on the card (488 to 1,000 tokens a second on the same
  card). It writes 3 to 5% slower, as some of the card is kept for that.
- **Inkling-2-Mini is a good deal faster on an NVIDIA card that can't hold all of it**, both writing and reading long prompts. On an RTX
  5060 Ti with 10 GB free, tokens a second before and after: writing 18 to 35, reading 4,000 tokens 100 to 665.

## 0.7.1

- **Changing a text or code you give it is a good deal faster**: tensrun now guesses up to 48 tokens at a time from what is already in
  the chat, where it was 14. Tokens a second before and after: on an RTX 5060 Ti, Gemma 4 26B 259 to 440 and Llama-3.1-8B 209 to 346;
  on an M6 Mac, Gemma 4 E2B 21 to 68 and Llama-3.1-8B 25 to 61. Other replies are as fast as before. `--lookup` sets the most it guesses.
- **MoE models too big for the card no longer guess ahead**, as it made such replies slower there (Qwen3-30B-A3B 92, and 121 now).
- **Muse Glimmer takes pictures**, with the picture file (`mmproj-...gguf`) published beside it, or from its Hugging Face folder.
- **Mistral's models, gpt-oss, Kimi K2 and about twenty others read words with accents and other scripts as they were trained to.** A word with an
  accented capital could be cut into the wrong pieces.
- NemoChonk sees a transparent picture on white, and Spark X2.5 follows its publisher's model more closely.
- On Windows a model downloaded over an SSH connection is found again. It wasn't, where Developer Mode is on.
- A download is checked while it arrives, so there is no wait at the end.
- `docs/chat.md` said that guessing never changes a reply, but for MoE models in fast mode. In fast mode it can change the wording of any
  model's reply a little. In exact mode it's always the same.
- The comparison with llama.cpp is measured again: on everyday requests, with both programs as they come.
- `tensrun run` says so when a reply is cut off while the model is still thinking. It printed nothing at all.

## 0.7.0

New:

- **`tensrun start`, for a first chat.** It looks at the computer, says if something is in the way (an NVIDIA card without a
  driver, one older than tensrun can use, other programs holding the card's memory, a full disk), suggests a Gemma 4 model of the
  right size, and with an Enter downloads it and starts the chat. `--check` only says what it found. `tensrun chat` offers the
  same where there is no model on the machine yet.
- **`tensrun serve` has a page to chat in a browser**, at the address it prints (http://127.0.0.1:8080/). Pick a model, write,
  add pictures. The chat stays in the open tab and isn't saved unless you press Save. `--no-chat-page` leaves the page out.
- **NemoChonk Nano works** (also called Mistral 5 Nano), from GGUF files, pictures included.
- **Pictures work with Qwen4-35B-A3B.** For a model split into several files, the picture file (`mmproj-...gguf`) is also looked
  for in the folder above it, where publishers often put it.

Faster:

- **Pictures on an NVIDIA GPU**, about seven times for a large one with Qwen3.5 or Qwen3-VL, and small ones on a Mac too.
- **Replies of mixture-of-experts models too large for an NVIDIA GPU**, most of all with little GPU memory. On an RTX 5060 Ti,
  tokens a second before and after: LFM2.5-8B-A1B with 2.5 GB free 41 to 105, Qwen3-30B-A3B with 6 GB 33 to 68, GLM-4.7-Flash with
  7 GB 21 to 40.
- **A chat with a picture in it** is no longer read again from the start at every turn by Qwen3.5.

Fixed:

- **Nemotron 3.5 Lightning and Inkling-2-Mini ran at about half their speed** where they don't fit on an NVIDIA GPU, in 0.5.0 to
  0.6.0. On an RTX 5060 Ti 16 GB, tokens a second before and after: Nemotron UD-Q4_K_M 21 to 50, Inkling-2-Mini with 10 GB free 12.7 to
  21.3.
- **On Windows a downloaded model was stored twice**, unless Developer Mode was on. It is stored once now. (What an earlier
  release left twice stays: the file in the cache's `blobs` folder is the spare.)
- **A public model could not be downloaded** ("access refused") on a computer with an expired Hugging Face token.
- **Downloads say when they are checking the file**, which looked like a hang at 99%, and messages are wrapped between words.
- **`tensrun devices` says how much memory there is on Windows and macOS**, where it said "unknown".

## 0.6.0

- **Long prompts are read faster by mixture-of-experts models too large for an NVIDIA GPU**, at many sizes of GPU memory
  where 0.5.1's faster way of reading had no room. In a chat on an RTX 5060 Ti, tokens a second before and after: Qwen4-35B-A3B
  with 7 GB free 224 to 817, Gemma 4 26B Q4_K_M with 8 GB free 458 to 1,369 and with 12 GB free 757 to 1,892. To make the
  room, less memory is kept for the experts in use, and replies are written up to 12% more slowly (most often under 5%).
  `--expert-store` with a size of your own keeps it all for them.
- **A chat with Qwen4 no longer reads the whole conversation again every turn.**
- **`tensrun serve` stops reading a long prompt when the program that sent it has gone**, so the next request does not wait
  for it.
- In the fast mode a reply can differ from 0.5.2's where a long prompt is read in other parts. The exact mode's are the same.

## 0.5.2

- **Fixed: 0.5.1 could read a long prompt more slowly than 0.5.0** with a model much too large for an NVIDIA GPU
  (Gemma 4 26B Q4_K_M with 7 GB free: 249 tokens a second against 411). The faster way of reading, new in 0.5.1, is now
  used only where it pays: in 61 combinations of model and free memory, 50 are 1.2 to 4.7 times as fast as before it
  and none is slower. In a few cases with little room, 0.5.1's gain is given up.
- **Fixed: a long prompt could move to the CPU while the GPU still had memory to give** (Qwen3.5-35B-A3B Q4_K_M with
  11 GB free: 54 tokens a second in 0.5.0, now about 470).
- **Fixed: an error in place of a reply** where another program took the last of the GPU's memory just before the first
  message.
- **`tensrun devices` lists the Mac's GPU** in the build for Apple silicon. `chat` used it before too; the list said
  that there was only the CPU.
- Built on tenslib 0.4.2.

## 0.5.1

- **Long prompts are read 1.5 to 3.5 times as fast by most models that do not fit on an NVIDIA GPU.** What stays in CPU
  memory is now copied to the GPU once for a long prompt, not once for each part of it. On an RTX 5060 Ti (Linux, fast
  mode), prompts of 3,482 tokens, tokens a second before and after: Gemma 4 26B with the free memory of an 8 GB card
  869 to 2,135, of a 12 GB card 1,186 to 2,377, of a 16 GB card 1,641 to 2,535; Qwen3-30B-A3B (2,673 tokens) 426 to
  1,513 with `--gpu-memory 8`. Dense models that do not fit gain too (Llama-3.1-8B, 2,613 tokens, with
  `--gpu-memory 3`: 1,806 to 2,852). Generation is as fast as before, and so are short prompts, except that the first
  one after a long one takes about 0.08 s longer. The exact mode's replies are unchanged; a fast-mode reply can differ
  where little GPU memory is free. Not for Qwen4, Inkling-2 and Nemotron models yet. `TENSLIB_BY_BLOCK=0` in the
  environment turns it off.
- **Ctrl-C stops the reading of a long prompt sooner** for those models.
- The README starts with a one-line install for each system; what it said about options, scripts, the server, models
  and speeds is in `docs/`.
- Built on tenslib 0.4.1.

## 0.5.0

- **Faster generation on mixtures of experts larger than an NVIDIA GPU.** Part of the GPU's memory now holds the
  experts a reply is using, from the blocks whose experts are in CPU memory; the CPU computes only the others, and
  an expert it computes takes the place on the GPU of the one unused longest. A long prompt still copies to the GPU
  the experts it lacks, and no others. On an RTX 5060 Ti (16 GB), fast mode, tokens a second without and with:
  Qwen3-30B-A3B Q4_K_M 78 to 143, Qwen3.5-35B-A3B Q4_K_M 62 to 93, Qwen4-35B-A3B Q3_K_XL 65 to 80, Gemma 4 26B
  Q4_K_M 84 to 114 and Q8_0 28 to 71. Prompts are between 4% faster and 11% slower (Qwen3.5-35B-A3B, 504 tokens:
  561 to 497; its 3,864-token prompt 891 to 915). The exact mode's replies are the same as before; in the fast mode
  a reply can depend on which experts the GPU held when it began. `--expert-store off` leaves it out,
  `--expert-store <GiB>` sets its memory. Not for models whose experts have biases or scales of their own
  (gpt-oss), which run as before.
- **qwen4exp and inkling2_loop models reply on the GPU again with default settings**: 0.4.0 gave them the fast
  mode's 8-bit cache, which their GPU passes do not read, and every reply on the GPU failed ("keeps its keys and
  values in F16 only").
- Built on tenslib 0.4.0 and tensserve 0.3.0.

## 0.4.0

- **Faster prompts for files with Q4_1 and Q5_1 weights** in the fast mode (the default), on the CPU, NVIDIA GPUs and
  Apple GPUs. Gemma 4 26B's files have them: its prompts on an RTX 5060 Ti are 7 to 9% faster. Generation is
  unchanged.
- **Faster long prompts on mixtures of experts larger than the GPU, for Gemma 4**: the experts kept in CPU memory are
  copied to the GPU for a prompt, as other mixtures' are. Gemma 4 26B Q4_K_M on a 16 GB card: a 459-token prompt went
  from 1,056 to 1,175 tokens a second (323 to 588 in the exact mode).
- **Gemma 4 12B** (`gemma-4-12B-it`) runs from its Hugging Face directory, as the other Gemma 4 sizes do.
- **DFlash2 draft models** with `--draft` (Muse Glimmer 1.5's, published beside it): several tokens drafted in one
  pass.
- Built on tenslib 0.3.0 and tensserve 0.2.0.

## 0.3.1

- **A fix for mixtures of experts larger than the GPU.** In 0.3.0 such a model (for example Gemma 4 26B's Q4_K_M on a
  16 GB card) could run out of GPU memory on a long prompt, of about 650 tokens or more, and the reply then went on on
  the CPU, many times more slowly. Loading measured how fast weights copy to the GPU and left the measurement's copy in
  GPU memory, unaccounted for; it is now given back. Generation there is a little faster too (75.8 to 79.3 tokens a
  second on that file).
- If the GPU runs out of memory part-way through a reply (another program took some), the call is tried once more on
  the GPU before tensrun moves to the CPU.
- Built on tenslib 0.2.1 and tensserve 0.1.3.

## 0.3.0

- **Apple GPUs.** On a Mac with Apple silicon, tensrun runs models on the Mac's GPU: the macOS download for Apple
  silicon is built for it, and `chat`, `run` and `serve` use the GPU without being asked (`--device auto`;
  `--device metal` asks for it, `--device cpu` keeps to the CPU). Dense models, mixtures of experts and the other
  families run their whole pass there; in the exact mode replies are the CPU's, to the last bit. Intel Macs keep to
  the CPU. To build it yourself: `cargo build --release --no-default-features --features metal`.
- **Less GPU memory for Gemma 3 and Gemma 4.** Their sliding-window layers keep only the tokens they can see in GPU
  memory, rather than the whole context: about 1 GB less for Gemma 4 12B at the default 8,192-token context (Q4_K_M:
  8.9 to 7.9 GiB in use), so larger models and longer contexts fit the same card. Replies are unchanged.
- THIRD-PARTY-LICENSES.txt covers every build's crates, the macOS build's for Apple GPUs included.
- Built on tenslib 0.2.0 and tensserve 0.1.2 (was 0.1.1 and 0.1.1).

## 0.2.0

- **Nothing from your chats is kept on disk unless you turn learning on.** One switch, `learn`, covers both kinds of
  data tensrun can keep to answer faster later: long prompts seen twice (on disk by default in 0.1.0) and the draft
  tables learnt from a model's replies to you (0.1.0's `--learn-drafts`). The first chat at a terminal asks, and the
  answer is kept in tensrun's config file (`~/.config/tensrun/config.toml`, `%APPDATA%\tensrun\config.toml` on
  Windows); `--learn` and `--no-learn` decide for one run; scripts and servers are not asked and do not learn unless
  told. `tensrun cache` says whether learning is on. What 0.1.0 kept is left in place, unused; `tensrun cache clear`
  removes it. `--learn-drafts` still works, as `--learn`.
- Quieter for a working model: warnings are only what is wrong, slower than it could be, or not as asked; the rest
  (how a model's files were written, a Hugging Face directory's config.json completed from tenslib's defaults table,
  a tokenizer with tokens past the embedding's rows, a context made smaller so that the model fits, experts kept on
  the CPU) is shown with -v only. The speed and token lines, the loading lines and the model's summary are as before.
- On a GPU's first run, or after a driver update, a line says the GPU's kernels are being prepared, while the driver
  compiles them.
- **Linux packages:** each release has a `.deb` and an `.rpm` for x86-64 and ARM, each installed and run on Debian,
  Ubuntu, RHEL (8 to 10), Fedora and openSUSE before the release, and the same packages are in the signed repositories
  of [packages.goldnode.org](https://packages.goldnode.org/) (`apt`, `dnf` and `zypper` keep tensrun up to date). Each
  release also has `SHA256SUMS` and a build attestation of its files (`gh attestation verify <file> --repo
  goldnode/tensrun`).
- Help that reads more easily: wrapped to the terminal (at most 100 columns), each option's text under it; `-h` gives
  each option and command in one short line, `--help` the full explanations.
- The model's summary line says "greedy replies" where replies always take the most likely token (the model's own
  setting, or `--temp 0`).
- With `-v`, and in `tensrun devices`: a note when Windows' power plan is Power saver, which holds the CPU at low
  speeds (a model with part of its weights on the CPU ran about a third slower).

## 0.1.0

The first public release. tensrun runs AI models on your own machine, as one program with nothing else to install:

- **Commands:** `chat` in the terminal; `run` for one prompt and a reply (scripts); `serve`, the OpenAI-compatible
  API for other programs, serving the models on the machine on demand; `embed` and `rerank`; `models`, `pull` (the
  Hugging Face Hub, sharing huggingface_hub's cache), `inspect`, `devices`; `ps` and `stop` for models kept loaded
  (`--keep`).
- **Models:** GGUF files in every GGUF number format, and Hugging Face model directories read as they are, for
  dozens of families: Llama, Qwen (to Qwen4), Gemma, Phi, Mistral, DeepSeek, gpt-oss, GLM, Granite, LFM, Nemotron and
  more, dense and mixtures of experts; pictures for Qwen3.5, Qwen3-VL, Qwen2.5-VL and Gemma 4; embedding and
  reranking models.
- **NVIDIA GPUs without setup:** only the driver is needed. A model larger than the GPU keeps what does not fit in CPU
  memory, its experts first for a mixture.
- **Exact or fast:** `--mode exact` gives the same reply on every device, to the last bit; `fast`, the default, rounds
  activations to 8 bits for speed; `fp4` reads prompts in 4 bits on RTX 50 series GPUs.
- **Faster replies with the same model:** prompt lookup, draft tables (from the model's files, or learnt as you use
  it with `--learn-drafts`), a model's own MTP block, a draft model, Gemma 4's assistants; prompts kept on disk to be
  read once; an 8-bit KV cache.
- **Chat:** tool calls and structured output (JSON schemas, grammars) in the server, reasoning shown apart, the
  model's own chat template and sampling defaults.
- **Installed** by `cargo install tensrun`, or from the GitHub Release's archives for Linux (x86-64, AArch64), macOS
  (Apple silicon, Intel) and Windows. On Windows, `--keep` (models kept loaded in the background) is not available
  yet: it needs Unix sockets.
