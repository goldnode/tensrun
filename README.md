# tensrun

Run AI models on your own computer. Chat in the terminal, use them in scripts, or serve them to other programs
through the OpenAI-compatible API. tensrun is one program that loads the model itself, with nothing else to install or
start.

- Works on **Windows, Linux and macOS**.
- Uses an **NVIDIA GPU** (Windows and Linux) or **Apple silicon** (Mac) by itself, and the processor where there is
  neither.
- Runs models **larger than your graphics card**, with the rest in system memory.
- **Private.** Models run on your computer, and nothing from your chats is kept on disk unless you turn learning on.

**Install on:** [Windows](#windows) | [macOS](#macos) | [Linux](#linux) | [with Cargo](#with-cargo)

## Install

One line downloads the latest release, checks it and installs it. Run it again whenever you want to update. The scripts
are short if you would like to read them first: [Windows](https://tensrun.org/install.ps1),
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
Invoke-WebRequest https://github.com/goldnode/tensrun/releases/download/v0.5.2/tensrun-0.5.2-win32-x64.zip -OutFile tensrun.zip
Expand-Archive tensrun.zip -DestinationPath .
cd tensrun-0.5.2-win32-x64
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
curl -L https://github.com/goldnode/tensrun/releases/download/v0.5.2/tensrun-0.5.2-darwin-arm64.tar.gz | tar xz
sudo mkdir -p /usr/local/bin
sudo mv tensrun-0.5.2-darwin-arm64/tensrun /usr/local/bin/
tensrun devices
```

Intel (runs on the processor only):

```bash
curl -L https://github.com/goldnode/tensrun/releases/download/v0.5.2/tensrun-0.5.2-darwin-x64.tar.gz | tar xz
sudo mkdir -p /usr/local/bin
sudo mv tensrun-0.5.2-darwin-x64/tensrun /usr/local/bin/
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
curl -L https://github.com/goldnode/tensrun/releases/download/v0.5.2/tensrun-0.5.2-linux-x64.tar.gz | tar xz
sudo mv tensrun-0.5.2-linux-x64/tensrun /usr/local/bin/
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

This downloads a model the first time, then starts a chat:

```bash
tensrun chat -m goldnode/gemma-4-E4B-it-gnde-GGUF:Q4_K_M --download
```

Type a message and press Enter. `/help` lists the commands, and `/exit` leaves.

That model suits a graphics card with 6 GB or more. For others:

| Your GPU | Model | Download |
|---|---|---|
| None, or 4 GB | `goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_M` | 3.4 GB |
| 6 GB or 8 GB | `goldnode/gemma-4-E4B-it-gnde-GGUF:Q4_K_M` | 5.3 GB |
| 12 GB | `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ3_XXS` | 10.7 GB |
| 16 GB or more | `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ4_XS` | 13.4 GB |

Any GGUF model on [Hugging Face](https://huggingface.co/models?library=gguf) of a
[supported family](https://github.com/goldnode/tensrun/blob/main/docs/models.md#what-it-runs) works the same way. Models you already have from Ollama, LM Studio or
the Hugging Face cache are found too: `tensrun chat` on its own lists them to choose from.

## Commands

| Command | What it does |
|---|---|
| `tensrun chat` | talk to a model |
| `tensrun run -m <model> "question"` | answer once and leave, for scripts |
| `tensrun serve` | serve your models to other programs (the OpenAI API) |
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
- Enough memory for the model, about the size of its file, in the graphics card and system memory together.

## The guide

- [Chatting: options, GPU use and speed](https://github.com/goldnode/tensrun/blob/main/docs/chat.md): the fast and exact modes, models larger than the GPU,
  draft models, and learning from your chats.
- [Scripts and serving](https://github.com/goldnode/tensrun/blob/main/docs/scripts-and-server.md): JSON answers, tools, pictures, the API server, embeddings and
  reranking.
- [Finding and downloading models](https://github.com/goldnode/tensrun/blob/main/docs/models.md): names, folders, and the model families that run.
- [Other programs, and speeds beside llama.cpp](https://github.com/goldnode/tensrun/blob/main/docs/comparison.md).

## Your chats stay yours

The first time you chat, tensrun asks whether it may learn from your chats to answer faster. If you say no, or it
cannot ask, nothing from them is kept on disk. If you say yes, what it learns stays on your computer, and
`tensrun cache clear` removes it. [What is kept, and where](https://github.com/goldnode/tensrun/blob/main/docs/chat.md#learning-from-your-chats-off-unless-you-turn-it-on).

## A note on model files

Do not change or delete a model file while tensrun is using it. tensrun reads model files in place instead of copying
them, so it may crash if one changes.

## Building from source

```bash
cargo build --release                         # with NVIDIA GPU support
cargo build --release --no-default-features   # without any GPU support
cargo build --release --no-default-features --features metal   # on a Mac with Apple silicon
```

It needs Rust 1.99 or later, and nothing extra for GPU support. `make check` runs the checks, and the comment standard
is in [COMMENTING.md](https://github.com/goldnode/tensrun/blob/main/COMMENTING.md). tensrun is the command-line program of the
[tenslib](https://github.com/tenslib/tenslib) libraries.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/goldnode/tensrun/blob/main/LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](https://github.com/goldnode/tensrun/blob/main/LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
