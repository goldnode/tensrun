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

These are tensrun and llama.cpp given the same files and the same nine requests: three fresh questions, three about a page of text, and three
that ask for a page of text or code back with a few changes. I've shown each kind separately, because it makes a big difference.

Both can guess ahead when a reply repeats what's already in the chat. tensrun does it unless you tell it not to. llama.cpp doesn't
unless you ask, so it has two columns: as it comes, and with its better guessing option for each result.

**Models that fit on the graphics card,** writing speed in tokens a second, tensrun / llama.cpp / llama.cpp guessing ahead:

| | a question | about a document | changing a text |
|---|---|---|---|
| Gemma 4 26B, gnde IQ4_XS | 111 / 115 / 115 | 109 / 113 / 113 | **397** / 112 / 377 |
| Gemma 4 12B, gnde Q4_K_M | 51 / 50 / 50 | **53** / 49 / 50 | **284** / 49 / 210 |
| gpt-oss-20b | **146** / 133 / 133 | **139** / 131 / 131 | 284 / 131 / **302** |
| DeepSeek-V2-Lite Q4_K_M | 181 / 181 / 181 | 172 / 177 / 176 | 470 / 175 / 463 |
| Llama-3.1-8B Q4_K_M | 85 / 85 / 85 | **94** / 84 / 86 | **337** / 84 / 262 |

**MoE models too big for the card.** Here llama.cpp has `--moe-cache-fit` on, which helps it a lot, so turn it on if you use it. tensrun
doesn't guess ahead with these, as it would be slower:

| | a question | about a document | changing a text |
|---|---|---|---|
| GLM-4.7-Flash Q4_K_M | 84 / 82 / 82 | 84 / 87 / 87 | 77 / 75 / 73 |
| Nemotron 3.5 Lightning 30B UD-Q4_K_M | **62** / 45 / 45 | **62** / 43 / 41 | **62** / 42 / 35 |
| Qwen3-30B-A3B Q4_K_M | **143** / 130 / 130 | 136 / 131 / 118 | **122** / 111 / 98 |
| Qwen4-35B-A3B Q3_K_XL | 85 / 87 / 88 | 86 / 88 / 89 | 82 / 84 / **89** |
| Gemma 4 26B, gnde IQ4_XS, with 7 GB of the card free | **72** / 43 / 43 | **71** / 42 / 42 | **75** / 44 / 66 |

**Without a graphics card** (8 threads):

| | a question | about a document | changing a text |
|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 36 / 35 / 35 | **39** / 34 / 34 | 68 / 33 / 68 |

(Measured on 31 December 2026 with tensrun 0.7.4 and llama.cpp b13842, on an RTX 5060 Ti (16 GB) and an 8-core 10th-generation Intel
desktop processor. Bold is where one is at least 5% ahead of the other's best.)

So for a fresh question there isn't much between them, unless the model is too big for your card. For changing text or code, tensrun is
usually ahead, and a long way ahead of llama.cpp as it comes. With Qwen4, llama.cpp is a little ahead.

### Reading what you send it

In tokens a second for the document requests, tensrun / llama.cpp, each at its best:

| | |
|---|---|
| Gemma 4 26B, gnde IQ4_XS | 2,984 / 2,645 |
| Gemma 4 12B, gnde Q4_K_M | 1,859 / 1,668 |
| gpt-oss-20b | 4,399 / 3,557 |
| DeepSeek-V2-Lite Q4_K_M | 6,115 / 5,480 |
| Llama-3.1-8B Q4_K_M | 3,709 / 3,651 |
| GLM-4.7-Flash Q4_K_M | 718 / 629 |
| Nemotron 3.5 Lightning 30B UD-Q4_K_M | 295 / 213 |
| Qwen3-30B-A3B Q4_K_M | 760 / 898 |
| Qwen4-35B-A3B Q3_K_XL | 693 / 654 |

And a longer prompt, of about 3,500 to 3,900 tokens. tensrun is as it comes, and llama.cpp has the better of its normal settings and
`--moe-cache-fit`:

| | tensrun | llama.cpp |
|---|---|---|
| Qwen4-35B-A3B Q3_K_XL | **2,759** | 2,315 |
| Nemotron 3.5 Lightning 30B UD-Q4_K_M | **1,888** | 1,455 |
| GLM-4.7-Flash Q4_K_M | **2,504** | 1,738 |
| Qwen3-30B-A3B Q4_K_M | **3,176** | 3,005 |
| Gemma 4 26B, gnde IQ4_XS, with 7 GB of the card free | **2,506** | 1,537 |
| Gemma 4 26B, gnde IQ4_XS | **3,647** | 3,431 |
| Gemma 4 12B, gnde Q4_K_M | 1,986 | 2,051 |
| DeepSeek-V2-Lite Q4_K_M | **6,509** | 4,757 |
| Llama-3.1-8B Q4_K_M | 3,661 | 3,647 |
| gpt-oss-20b | 5,137 | **5,770** |
| gpt-oss-20b, `--mode fp4` | **6,986** | 5,770 |

(With the same versions, on the same computer.) gpt-oss is there twice because the two programs don't do the same thing with it. On an RTX 50 series card
llama.cpp rounds what it reads to 4 bits for that file, and tensrun keeps 8 unless you ask for [4](chat.md#4-bit-prompts-on-an-rtx-50-series-card).

These were all with normal settings: fast mode, and nothing learned from earlier chats. llama.cpp's guessing options were
`--spec-default` and `--spec-type ngram-simple`. On 27 December I also checked that guessing ahead didn't hurt the changed texts:
23 of the 24 came out word for word the same as without it, and the other one had as many mistakes either way.

### Exact mode

[Exact mode](chat.md) gives the same answer on every device, and you pay for that in speed. With Llama-3.1-8B it writes at 73
tokens a second (85 in fast mode), changes a text at 123 (337), and reads at 660 (3,709). Most people won't need it, so it's off unless you ask.

### Hugging Face folders

A Hugging Face model folder (BF16) writes at 93 to 101% of llama.cpp's speed on the same weights converted to GGUF, and at 1.2
to 7.8 times the speed of Hugging Face's transformers.
