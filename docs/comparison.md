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

tensrun and llama.cpp on the same files:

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

So in fast mode, tensrun is about as fast as llama.cpp on most of these. Exact mode writes at 65 to 110% of its speed and is a
good deal slower at reading prompts. That's the price of getting the same answer on every device.

A Hugging Face model folder (BF16) writes at 92 to 100% of llama.cpp's speed on the same weights converted to GGUF, and at 1.2
to 7.5 times the speed of Hugging Face's transformers.
