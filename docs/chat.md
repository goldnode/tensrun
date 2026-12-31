# Chatting: options, GPU use and speed

Part of the guide to [tensrun](../README.md).

You don't need any of this to have a chat. It's here for when you want to change something, or you're curious about what
tensrun is doing.

## The basics

Pick a model with `-m`, or leave it out and choose from a list:

```text
$ tensrun chat -m qwen2.5-0.5b-instruct-q4_k_m.gguf --system "Be brief."
Loaded qwen2.5-0.5b-instruct-q4_k_m.gguf in 1.5 s: 0.4 GiB in GPU memory (cuda:0)
qwen2: 24 layers, width 896, context 8192 tokens, on cuda:0 (NVIDIA GeForce RTX 5060 Ti), 8 CPU threads, fast mode
Type a message and press Enter. /help lists commands.
> What is the capital of France?
Paris
[23 prompt tokens 2599.5/s, 1 generated 396.2/s, context 24/8192]
```

A model can be a .gguf file, a Hugging Face model folder, or just a name
([Finding and downloading models](models.md) explains names). If a name matches several models, you get a list of those
to choose from.

Press Ctrl-C to stop a reply. These work while you chat:

| Command | What it does |
|---|---|
| `/help` | lists all the commands |
| `/reset` | starts a new conversation |
| `/system <text>` | sets the system prompt, and starts a new conversation |
| `/params` | shows the model and sampling settings |
| `/model` | shows which model you're using, and `/model <name>` swaps to another and keeps the conversation |
| `/models` | lists models you can swap to, and `/models <words>` narrows the list |
| `/memory` | shows where the model's memory has gone |
| `/plan` | shows how the model was shared between your processor and graphics card, and what else was considered |
| `/save <file>`, `/load <file>` | saves a conversation (its text) and picks it up again |
| `/exit` | leaves |

`tensrun chat --help` lists every option: how much text the model can remember (`--ctx`), sampling (`--temp`, `--top-k`,
`--top-p` and more), a system prompt, a limit on reply length, and so on. For anything you don't set, tensrun uses what the
model's makers recommend, if the file says.

Want less on screen? `-q` shows only the replies, warnings and errors. `--color never` turns the colours off.

## Your graphics card

You don't normally need to set anything. If you have an NVIDIA card or an Apple silicon Mac, tensrun uses it.

- **The model fits on your card:** all of it runs there. This is the fastest.
- **It doesn't fit:** the rest goes in your computer's memory. It still works, just slower.
- **It's a mixture-of-experts (MoE) model:** these cope best with not fitting, because each word only uses a small part of
  the model.

If you want to choose for yourself:

| Option | What it does |
|---|---|
| `--device cpu` | use the processor only |
| `--device cuda:0` | use this NVIDIA card, and stop if it can't be used |
| `--device metal` | the same for a Mac |
| `--gpu-memory <GiB>` | use no more than this much of the card's memory |

`tensrun devices` lists what you have.

### How a model that doesn't fit is shared out

What doesn't fit stays in your computer's memory. While it reads your prompt, tensrun copies those parts to the card as it
needs them, once for the whole prompt, so long prompts stay fairly quick. While it writes a reply, your processor works
those parts out instead, and that is where it slows down.

With an MoE model on an NVIDIA card, tensrun also sets some of the card's memory aside for the experts it's using. A word
mostly needs the same experts as the words before it, so the card ends up doing most of the work. On a 16 GB card,
Qwen3-30B-A3B writes 149 tokens a second this way, against 70 without. `--expert-store off` turns that off, and
`--expert-store <GiB>` sets how much memory it gets.

## Fast mode and exact mode

**Fast mode is the default, and it's what you want for chatting.** It rounds some numbers on the way through, which makes a
big difference to how fast a prompt is read: 3 to 9 times faster on an RTX 30 series card or later, and 1.4 to 2.3 times on
a processor. Writing is up to 1.23 times faster on a graphics card.

**Exact mode (`--mode exact`) gives the same reply on any device, down to the last bit.** It's there for testing, for
comparing models, and for when you need a result you can repeat.

The rounding changes the model's scores a little (by about 0.2 to 1.2 on most models). You'd rarely notice, but where two
words were almost equally likely, fast mode may pick the other one. So a reply in fast mode can differ between two
computers.

### 4-bit prompts on an RTX 50 series card

Some model files store their weights as NVFP4 or MXFP4. On an RTX 50 series card, `--mode fp4` reads prompts for those in
4 bits, which is a lot faster:

| | Fast mode | `--mode fp4` |
|---|---|---|
| Llama-3.1-8B (NVFP4) | 2,384 tokens a second | 6,107 |
| gpt-oss-20b (MXFP4) | 4,948 | 6,422 |

(Reading a prompt on an RTX 5060 Ti.) It rounds harder than fast mode, so replies drift further from the exact ones. For the
curious: the KL divergence from exact mode is 0.0015 against 0.0002 on Llama-3.1-8B, and 0.051 against 0.036 on
gpt-oss-20b. Writing the reply is the same as in fast mode. If the mode can't be used with your model or card, tensrun says
so when it loads.

## Models that think first

Some models reason before they answer. That part is shown dimmed, so the answer stands out. If the output isn't going to a
terminal, or colours are off, you get the reply exactly as the model wrote it.

## Long conversations

The model keeps notes on everything said so far (the KV cache), and those take up memory. In fast mode tensrun stores them in
8 bits rather than 16, so about twice as much conversation fits, and long chats slow down less. This is Llama-3.1-8B Q4_K_M on
a 16 GB card, in tokens a second written after a prompt of each length:

| context | F16 cache | Q8_0 (the default) | Q4_0 |
|---|---|---|---|
| 1,000 | 81.2 | 81.2 | 81.7 |
| 8,000 | 66.9 | 72.8 | 76.4 |
| 32,000 | 42.5 | 51.9 | 59.6 |
| 64,000 | 28.6 | 37.5 | 45.6 |

The numbers are shuffled before they're rounded (a Hadamard transform, if you want to look it up), which keeps the loss
small. After 16,000 tokens it moves the model's next-word probabilities by a KL divergence of 0.0005 with Q8_0 and 0.004 with
Q4_0. Using a Q4_K_M file in the first place moves them by about 0.09.

To choose for yourself, use `--cache-type-k` and `--cache-type-v` with `f16`, `q8_0` or `q4_0`. Exact mode always uses 16
bits. So do models that don't run wholly on the card, and a few whose shape doesn't suit it.

## Learning from your chats: off unless you turn it on

**Nothing from your chats is kept on disk unless you say so.** The first time you chat, tensrun asks if it may learn from
your chats to answer faster, and remembers your answer. Scripts and servers aren't asked, and don't learn unless you tell
them to.

`--learn` or `--no-learn` decides for one run. To change your mind for good, edit `learn = true` or `learn = false` in the
config file: `~/.config/tensrun/config.toml`, or `%APPDATA%\tensrun\config.toml` on Windows.

If you say yes, it keeps two things. Both stay on your computer, where only your account can read them.

**Long prompts it has seen twice.** If you often start with the same long text, such as a document or a set of
instructions, tensrun keeps its notes on it and doesn't have to read it again. With a 2,700-token set of instructions,
`tensrun run` went from 2.4 seconds to 1.6 from the third time on.

- It only does this for 1,000 tokens or more.
- They're kept in `~/.cache/tensrun/prompts` (`%LOCALAPPDATA%\tensrun\prompts` on Windows).
- They use up to 10 GiB, oldest out first. `--prompt-cache-disk` changes that.
- It doesn't work with Qwen 3.5, LFM2 and others that keep a running state, or with pictures.

**Phrases each model uses with you.** tensrun notes which words tend to follow which in a model's replies to you, and uses
that to guess ahead. After 600 questions, Llama-3.1-8B wrote new answers 1.12 times as fast, and code 1.19 times.

- The model checks every guess, so the reply is still its own.
- They're kept in `~/.cache/tensrun/draft-tables/` (`%LOCALAPPDATA%\tensrun\draft-tables\` on Windows), under about 40 MB
  for each model.
- There's no readable text in them, but they do sum up what the model wrote to you, so treat them like your chat history.

`tensrun cache` shows what is kept and where, and `tensrun cache clear` deletes all of it. Turning learning off stops
tensrun using what it kept, but doesn't delete it.

(Version 0.1.0 kept long prompts without asking. Later versions leave those files alone, and tell you about them when they
ask.)

## Making replies faster: guessing ahead

The slow part of writing a reply is that the model works out one token (a word, or part of one) at a time. If something can
guess the next few, the model can check them all in one go, which takes about as long as working out one. Wrong guesses are
thrown away.

**In exact mode you get the same reply with or without guessing**, just sooner. In fast mode the wording can come out a little
different, where the model had two words about as likely as each other. It's still the model's own choice each time.

There are several ways to guess. The first is always on, and the rest are there to try.

### From the conversation itself

tensrun looks back for the last place the same few words came up, and guesses that what followed will follow again. It costs
next to nothing, and it's great for things like "here's my code, change this name", where most of the reply is a copy.

In tokens a second, without and with it, on an RTX 5060 Ti (three replies of each kind):

| model | mode | answering a question | giving a text back with a few changes |
|---|---|---|---|
| Llama-3.1-8B Q4_K_M | fast | 84 / 85 | 83 / 337 |
| Llama-3.1-8B Q4_K_M | exact | 74 / 73 | 72 / 123 |
| Qwen3.5-4B BF16 | fast | 46 / 46 | 46 / 257 |
| Qwen3.5-0.8B Q4_K_M | fast | 491 / 481 | 487 / 1,021 |

`--lookup 0` turns it off, and `--lookup N` sets how many tokens it guesses at a time (48 if you don't say, and never more than
14 in exact mode). It turns itself off when checking guesses would cost more than it saves. That's exact mode with a model that
isn't wholly on the card, and MoE models that aren't wholly on the card.

### With a smaller model

`--draft <model>` uses a small model from the same family to guess for a bigger one:

<!-- speed:tensrun drafts -->
(Measured 2026-12-31 on a mid-range RTX 50 series GPU (16 GB) and an 8-core 10th-generation Intel desktop CPU; 300-token essays, greedy; tokens per second.)

| model | draft | mode | alone | with `--draft` (3 at most) |
|---|---|---|---|---|
| llama-3.1-8b-instruct-q4_k_m | llama-3.2-1b-instruct-q4_k_m | fast | 83.9 | 131 |
| llama-3.1-8b-instruct-q4_k_m | llama-3.2-1b-instruct-q4_k_m | exact | 74.2 | 104 |
| qwen3.5-4b-bf16 | qwen3.5-0.8b-q4_k_m | exact | 46.2 | 66.4 |
| qwen3.5-4b-bf16 | qwen3.5-0.8b-q4_k_m | fast | 45.9 | 66 |
| qwen2.5-32b-instruct-q4_k_m | qwen2.5-0.5b-instruct-q4_k_m | fast | 4.7 | 6.5 |
<!-- speed:end -->

It works best when the big model is slow and the small one is good at guessing it. `--draft-max` sets how many tokens it
guesses at a time (3 if you don't say).

tensrun won't use a draft model where it would be slower or can't work, and tells you why. That's when:

- the draft is more than a quarter of the model's size, has a different vocabulary, or doesn't fit wholly on the card
- the model is an MoE that doesn't fit wholly on the card
- you're in exact mode with a model too big for the card
- it's a Qwen3.5 or LFM2 model running on the processor

One oddity: a draft model takes up room on the card, so slightly less of a model that doesn't fit will be on it. In fast mode
that can change the reply. Give both runs the same `--gpu-memory` if you want to compare them.

### With the model's own guesser (MTP)

Some Qwen 3.5, 3.6 and Qwen4 files come with a part made for guessing ahead. `--mtp` uses it, and `--mtp N` sets how many
tokens it guesses. If it comes as a separate file (such as `mtp-Qwen4-35B-A3B-Q8_0.gguf`), give that to `--draft` instead.

On an RTX 5060 Ti, Qwen3.5-4B Q8_0 goes from about 82 tokens a second to between 97 and 145, depending on the reply. It needs
a graphics card, and isn't used when some of an MoE model's experts are in your computer's memory. It isn't worth it on very
small models.

### With a Gemma 4 assistant

Google makes small helper models for Gemma 4, called assistants, such as the one for gemma-4-E2B-it. Give one to `--draft` as a GGUF
file (search Hugging Face for `gemma-4-E2B-it-assistant GGUF`). tensrun can't read Google's original folder for these yet. With
`--draft-max 1` or `2`, gemma-4-E2B-it goes from about 129 tokens a second to between 149 and 193 on an RTX 5060 Ti, depending on the
reply. It's slower in exact mode, so don't use it there.

### With a draft table

A draft table is a list of phrases a model often uses, made ahead of time from its own replies. It's a file of a few tens of
MB. Llama-3.1-8B writes 1.22 times as fast with one (86.4 to 105.0 tokens a second).

If your model comes with one, tensrun uses it by itself. It can be inside the GGUF file, or beside it as
`<model name>.tdt`, or as `draft-table.tdt` in a Hugging Face folder. `--draft-table FILE` picks one and `--draft-table off`
uses none. One table works for every size of the same model. They're for fast mode only.

### With a DSpark draft

Inkling-2-Mini comes with one of these (`dspark-Inkling-2-Mini-*.gguf`). You can give it to `--draft`, but it isn't worth it
with this model yet: it's usually slower (about 45 tokens a second, and between 34 and 51 with it), as checking the guesses often
costs more than it saves. It works in fast mode on a graphics card.

## Chats kept ready in a server

`tensrun serve`, and the server `--keep` starts, remember the conversations a model has moved on from, so going back to one is
quick. With two conversations that each start with 2,800 tokens of instructions, Llama-3.1-8B was ready in 30 ms instead of
860. This is kept in memory, never on disk, and goes when the server stops. `--prompt-cache` sets how much it may use (4 GiB
for each model).

## Seeing what it's doing

| Option | What you see |
|---|---|
| (none) | only warnings |
| `-v` | what tensrun decided: where the model went, and anything it had to work around |
| `-vv` | why: the memory it found, the sizes, and the speeds it expected |
| `-vvv` | every step |

`--log-level` or the `TENSRUN_LOG` environment variable do the same by name: off, error, warn, info, debug or trace.
