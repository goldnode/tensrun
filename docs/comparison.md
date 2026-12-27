# Other programs, and speeds beside llama.cpp

Part of the guide to [tensrun](../README.md).

There are plenty of good ways to run models at home, so here's how tensrun fits in with them.

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** is the one most people use, and it runs on more kinds of hardware than
  tensrun does (AMD and Intel graphics cards, for example). tensrun reads the same files, and its server takes the same extra
  fields (`json_schema`, `grammar` and the sampling options).
- **[Ollama](https://ollama.com)** and **[LM Studio](https://lmstudio.ai)** keep their own stores of models. tensrun can use the
  models you have in either.
- **[vLLM](https://github.com/vllm-project/vllm)** and similar are made for serving lots of people at once from big graphics
  cards. tensrun answers one request at a time for each model, so it isn't the tool for that.

## Speeds

These are tensrun 0.7.1 and llama.cpp (build b13729, 27 December 2026), given the same files and the same nine requests: three fresh
questions, three about a page of text, and three that ask for a page of text or code back with a few changes. I've shown each kind
separately, because it makes a big difference.

Both can guess ahead when a reply repeats what's already in the chat. tensrun does it unless you tell it not to. llama.cpp doesn't
unless you ask, so it has two columns: as it comes, and with its better guessing option for each result.

**Models that fit on the graphics card,** writing speed in tokens a second, tensrun / llama.cpp / llama.cpp guessing ahead:

<!-- speed:tensrun -->
| | a question | about a document | changing a text |
|---|---|---|---|
| Gemma 4 26B, gnde IQ4_XS | 111 / 111 / 111 | 109 / 109 / 109 | **396** / 108 / 335 |
| Gemma 4 12B, gnde Q4_K_M | 51 / 50 / 50 | **53** / 50 / 49 | **285** / 49 / 211 |
| gpt-oss-20b | 138 / 129 / 141 | **140** / 127 / 126 | **270** / 127 / 233 |
| Llama-3.1-8B Q4_K_M | 85 / 84 / 83 | **93** / 83 / 84 | **338** / 83 / 253 |

**MoE models too big for the card.** Here llama.cpp has `--moe-cache-fit` on, which helps it a lot, so turn it on if you use it. tensrun
doesn't guess ahead with these, as it would be slower:

| | a question | about a document | changing a text |
|---|---|---|---|
| Nemotron 3.5 Lightning 30B UD-Q4_K_M | **63** / 44 / 44 | **63** / 42 / 41 | **63** / 42 / 34 |
| Qwen3-30B-A3B Q4_K_M | **145** / 124 / 123 | **135** / 124 / 113 | **122** / 105 / 95 |
| Qwen4-35B-A3B Q3_K_XL | 79 / 83 / **84** | 78 / 83 / **84** | 75 / 80 / **84** |
| Gemma 4 26B, gnde IQ4_XS, with 7 GB of the card free | **71** / 42 / 42 | **71** / 41 / 41 | **75** / 43 / 64 |

**Without a graphics card** (8 threads):

| | a question | about a document | changing a text |
|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 36 / 35 / 35 | **39** / 34 / 34 | 69 / 34 / 66 |
<!-- speed:end -->

(Measured on 27 December 2026 with an RTX 5060 Ti (16 GB) and an 8-core 10th-generation Intel desktop processor. Bold is where one is
at least 5% ahead of the other's best.)

So for a fresh question there isn't much between them, unless the model is too big for your card. For changing text or code, tensrun is a
good deal faster. With Qwen4, llama.cpp is ahead.

Reading what you send it, in tokens a second for the document requests, tensrun / llama.cpp, each at its best:

| | |
|---|---|
| Gemma 4 26B, gnde IQ4_XS | 2,820 / 2,647 |
| Gemma 4 12B, gnde Q4_K_M | 1,875 / 1,674 |
| gpt-oss-20b | 4,217 / 3,595 |
| Llama-3.1-8B Q4_K_M | 3,717 / 3,641 |
| Nemotron 3.5 Lightning 30B UD-Q4_K_M | 299 / 212 |
| Qwen3-30B-A3B Q4_K_M | 755 / 878 |
| Qwen4-35B-A3B Q3_K_XL | 581 / 646 |

These were all with normal settings: fast mode, and nothing learned from earlier chats. llama.cpp's guessing options were
`--spec-default` and `--spec-type ngram-simple`. Guessing ahead didn't hurt the
changed texts: 23 of the 24 came out word for word the same as without it, and the other one had as many mistakes either way.

### Exact mode

[Exact mode](chat.md) gives the same answer on every device, and you pay for that in speed. With Llama-3.1-8B it writes at 74
tokens a second (85 in fast mode), changes a text at 123 (338), and reads at 660 (3,717). Most people won't need it, so it's off unless you ask.

### Hugging Face folders

A Hugging Face model folder (BF16) writes at 92 to 100% of llama.cpp's speed on the same weights converted to GGUF, and at 1.2
to 7.5 times the speed of Hugging Face's transformers.
