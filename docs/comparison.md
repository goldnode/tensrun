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

tensrun 0.5.2 and llama.cpp (b13598) on the same files:

<!-- speed:tensrun -->
(Measured 2026-12-24 on a mid-range RTX 50 series GPU (16 GB) and an 8-core 10th-generation Intel desktop CPU; tokens per second.)

| | generation, exact / fast / llama.cpp | 500-token prompt, exact / fast / llama.cpp |
|---|---|---|
| Qwen2.5-0.5B Q4_K_M, GPU | 525 / 670 / 601 | 10,697 / 44,569 / 26,793 |
| Llama-3.2-1B Q4_K_M, GPU | 356 / 425 / 412 | 4,659 / 24,146 / 22,830 |
| Llama-3.1-8B Q4_K_M, GPU | 72.3 / 82.7 / 83.7 | 664 / 3,634 / 3,638 |
| gpt-oss-20b, GPU | 112 / 140 / 134 | 1,021 / 4,830 / 4,908 |
| Qwen3-30B-A3B Q4_K_M, larger than the GPU | 123 / 145 / 138 | 644 / 1,023 / 1,359 |
| Qwen2.5-32B Q4_K_M, larger than the GPU | 5.1 / 5.5 / 5.7 | 129 / 425 / 442 |
| Llama-3.2-1B Q4_K_M, CPU (8 threads) | 30.6 / 33.9 / 33.5 | 139 / 350 / 330 |
<!-- speed:end -->

So in fast mode there isn't much between them. tensrun is a little quicker at writing on some and a little slower on others, and
llama.cpp is a third faster at reading a prompt with Qwen3-30B-A3B. Exact mode writes at 84 to 91% of llama.cpp's speed, and is a good
deal slower at reading prompts. That's the price of getting the same answer on every device.

I've tried to give llama.cpp its best settings. For Qwen3-30B-A3B that's `--moe-cache-fit`, which makes a big difference (83 to 138
tokens a second), so it's worth turning on if you use it. For Qwen2.5-32B it's as many layers on the card as fit. tensrun works out its
own. Guessing ahead was turned off in tensrun, as it can make a test like this look better than it is.

A Hugging Face model folder (BF16) writes at 92 to 100% of llama.cpp's speed on the same weights converted to GGUF, and at 1.2
to 7.5 times the speed of Hugging Face's transformers.
