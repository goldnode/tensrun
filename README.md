# tensrun

Run AI models on your own computer. Chat in the terminal, use them in scripts, or let your other programs use them
through an OpenAI-style API. It's one program that loads the model itself, so there's nothing else to install or start.

- Works on **Windows, Linux and macOS**.
- Uses an **NVIDIA GPU** (Windows and Linux) or **Apple silicon** (Mac) by itself, and the processor where there is
  neither.
- Runs models **larger than your graphics card**, with the rest in system memory.
- **Quick at changing things.** Give it a letter or some code and ask for a change, and it copies the parts that stay the same
  several times faster than it writes. (MoE models have to fit on the card for this.)
- **Private.** Models run on your computer, and nothing from your chats is kept on disk unless you turn learning on.

## Why this exists

I started this to learn the maths behind LLMs, all of it, from pre-training (on tiny datasets, just to see what happens)
through to running them. Writing the code was how I made sense of it, and it grew into this.

It's a spare time project, and the purpose of continuing to develop it is continuing to learn. So although AI helps more
these days, trying to keep hold of how everything works is still the most important aim, as that was the whole point.

If something's broken, slow or confusing on your machine, please
[open an issue](https://github.com/goldnode/tensrun/issues). I only have a few computers to test on, so it really helps.

**Install on:** [Windows](#windows) | [macOS](#macos) | [Linux](#linux) | [with Cargo](#with-cargo)

## Install

One line downloads the latest release, checks it and installs it. Run it again whenever you want to update. The scripts
are short if you'd like to read them first: [Windows](https://tensrun.org/install.ps1),
[macOS and Linux](https://tensrun.org/install.sh).

### Windows

Paste into PowerShell:

```powershell
irm https://tensrun.org/install.ps1 | iex
```

<details>
<summary>Or do it manually</summary>

In PowerShell:

```powershell
Invoke-WebRequest https://github.com/goldnode/tensrun/releases/download/v0.7.6/tensrun-0.7.6-win32-x64.zip -OutFile tensrun.zip
Expand-Archive tensrun.zip -DestinationPath .
cd tensrun-0.7.6-win32-x64
.\tensrun.exe devices
```

The last line lists your processor and any GPU tensrun can use. Run it from this folder as `.\tensrun.exe`, or add the
folder to your `Path` to use `tensrun` anywhere.

You can also download the `win32-x64.zip` file from the
[latest release](https://github.com/goldnode/tensrun/releases/latest) and unpack it yourself. tensrun is not signed
yet, so Windows may show a warning the first time you open a copy downloaded with a browser.

</details>

### macOS

Paste into Terminal:

```bash
curl -fsSL https://tensrun.org/install.sh | sh
```

<details>
<summary>Or do it manually</summary>

In Terminal. Apple silicon (M1 and later):

```bash
curl -L https://github.com/goldnode/tensrun/releases/download/v0.7.6/tensrun-0.7.6-darwin-arm64.tar.gz | tar xz
sudo mkdir -p /usr/local/bin
sudo mv tensrun-0.7.6-darwin-arm64/tensrun /usr/local/bin/
tensrun devices
```

Intel (runs on the processor only):

```bash
curl -L https://github.com/goldnode/tensrun/releases/download/v0.7.6/tensrun-0.7.6-darwin-x64.tar.gz | tar xz
sudo mkdir -p /usr/local/bin
sudo mv tensrun-0.7.6-darwin-x64/tensrun /usr/local/bin/
tensrun devices
```

</details>

### Linux

Paste into a terminal:

```bash
curl -fsSL https://tensrun.org/install.sh | sh
```

<details>
<summary>Or use apt, dnf or zypper, to update it with the rest of your system</summary>

**Debian and Ubuntu** (updated with the rest of your system):

```bash
sudo curl -fsSLo /usr/share/keyrings/goldnode-archive-keyring.gpg \
  https://packages.goldnode.org/goldnode-archive-keyring.gpg
echo "deb [signed-by=/usr/share/keyrings/goldnode-archive-keyring.gpg] \
https://packages.goldnode.org/deb $(. /etc/os-release && echo "$VERSION_CODENAME") main" \
  | sudo tee /etc/apt/sources.list.d/goldnode.list
sudo apt update
sudo apt install tensrun
```

**Fedora, RHEL, Rocky, AlmaLinux and openSUSE:** add the repository as
[packages.goldnode.org](https://packages.goldnode.org/) shows for your system, then `sudo dnf install tensrun` or
`sudo zypper install tensrun`.

</details>

<details>
<summary>Or do it manually</summary>

Unpack the archive:

```bash
curl -L https://github.com/goldnode/tensrun/releases/download/v0.7.6/tensrun-0.7.6-linux-x64.tar.gz | tar xz
sudo mv tensrun-0.7.6-linux-x64/tensrun /usr/local/bin/
tensrun devices
```

On a 64-bit ARM machine, use `linux-arm64` in place of `linux-x64`.

</details>

### With Cargo

If you use [Rust](https://rustup.rs), this builds tensrun from source:

```bash
cargo install tensrun
```

On a Mac with Apple silicon, `cargo install tensrun --no-default-features --features metal` includes its GPU.

## Your first chat

```bash
tensrun start
```

It looks at your computer, tells you if something is in the way (a missing graphics driver, say), and suggests a model
that suits it. Press Enter and it downloads that and starts the chat. Nothing is downloaded before you agree.

Type a message and press Enter. `/help` lists the commands, and `/exit` leaves.

<details>
<summary>Or choose a model yourself</summary>

```bash
tensrun chat -m goldnode/gemma-4-E4B-it-gnde-GGUF:Q4_K_M --download
```

| Your GPU | Model | Download |
|---|---|---|
| None, or 3 GB | `goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S` | 2.5 GB |
| 4 GB | `goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_M` | 3.4 GB |
| 6 GB | `goldnode/gemma-4-E4B-it-gnde-GGUF:Q4_K_M` | 5.3 GB |
| 8 GB (with 16 GB of system memory) to 12 GB | `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ3_XXS` | 10.7 GB |
| 16 GB | `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ4_XS` | 13.4 GB |
| 24 GB | `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:Q4_K_M` | 16.6 GB |

</details>

Any GGUF model on [Hugging Face](https://huggingface.co/models?library=gguf) of a
[supported family](https://github.com/goldnode/tensrun/blob/main/docs/models.md#what-it-runs) works the same way. It also finds models you already have from Ollama, LM Studio or
the Hugging Face cache: just run `tensrun chat` and pick one from the list.

## Commands

| Command | What it does |
|---|---|
| `tensrun start` | find a model that suits your computer, and chat with it |
| `tensrun chat` | talk to a model |
| `tensrun run -m <model> "question"` | answer once and leave, for scripts |
| `tensrun serve` | serve your models to other programs (the OpenAI API), and a page to chat in a browser |
| `tensrun models` | list the models on this computer |
| `tensrun pull -m <org/name>` | download a model from Hugging Face |
| `tensrun devices` | list the processor and the GPUs |
| `tensrun inspect -m <model>` | show what is in a model file |
| `tensrun embed`, `tensrun rerank` | embeddings, and scoring documents against a query |
| `tensrun ps`, `tensrun stop` | list or stop the models kept loaded with `--keep` |
| `tensrun cache` | show or clear what learning from your chats has kept |

`tensrun <command> --help` lists the options of each.

## What you need

- **Windows** (64-bit Intel or AMD), **Linux** (64-bit Intel, AMD or ARM) or **macOS** (Apple silicon or Intel).
- For an NVIDIA GPU: an RTX 20 series card or later, with a driver from 525.60 (December 2022) or later. CUDA does
  not need to be installed.
- Enough memory for the model: about the size of its file, counting the graphics card and system memory together.

## More detail

- [Chatting: options, GPU use and speed](https://github.com/goldnode/tensrun/blob/main/docs/chat.md): the fast and exact modes, models larger than the GPU,
  draft models, and learning from your chats.
- [Scripts and serving](https://github.com/goldnode/tensrun/blob/main/docs/scripts-and-server.md): JSON answers, tools, pictures, the API server, embeddings and
  reranking.
- [Finding and downloading models](https://github.com/goldnode/tensrun/blob/main/docs/models.md): names, folders, and the model families that run.
- [Other programs, and speeds beside llama.cpp](https://github.com/goldnode/tensrun/blob/main/docs/comparison.md).

## Your chats stay yours

The first time you chat, tensrun asks if it may learn from your chats, which helps it answer faster. Say no and nothing
from them is kept on disk. Say yes and what it learns stays on your computer, and `tensrun cache clear` wipes it whenever
you like. [What is kept, and where](https://github.com/goldnode/tensrun/blob/main/docs/chat.md#learning-from-your-chats-off-unless-you-turn-it-on).

## One thing to watch out for

Try not to change or delete a model file while tensrun is using it, as it may crash. It reads the file where it is
rather than making a copy.

## Building from source

```bash
cargo build --release                         # with NVIDIA GPU support
cargo build --release --no-default-features   # without any GPU support
cargo build --release --no-default-features --features metal   # on a Mac with Apple silicon
```

You'll need Rust 1.99 or later, and nothing extra for GPU support. `make check` runs the tests, and
[COMMENTING.md](https://github.com/goldnode/tensrun/blob/main/COMMENTING.md) says how the code is commented.

Most of the work happens in [tenslib](https://github.com/tenslib/tenslib), a set of Rust libraries you can use in your own
programs. If you're curious about the maths, that's the place to look.

## Licence

Copyright (c) 2026-2027 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/goldnode/tensrun/blob/main/LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](https://github.com/goldnode/tensrun/blob/main/LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
