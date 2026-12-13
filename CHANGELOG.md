# Changelog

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
