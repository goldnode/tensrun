# Scripts, other programs, and keeping a model loaded

Part of the guide to [tensrun](../README.md).

- [One question, one answer](#one-question-one-answer)
- [Answers a program can read](#answers-a-program-can-read)
- [Letting the model call functions (tools)](#letting-the-model-call-functions-tools)
- [Pictures](#pictures)
- [Keeping the model loaded](#keeping-the-model-loaded)
- [Serving other programs](#serving-other-programs)
- [Embeddings and reranking](#embeddings)
- [Talking to another server](#talking-to-another-server)

## One question, one answer

`tensrun run` answers once and leaves. Only the answer goes to standard output, so you can pipe it on:

```text
tensrun run -m qwen3 "Name three colours."
git diff | tensrun run -m qwen3 --system "Write a commit message for this diff."
```

If the model thinks first, that part is left out (`--reasoning` shows it, on standard error). `-v` shows the loading and the
token counts.

## Answers a program can read

`--json-schema` makes the model answer with JSON that fits your schema. `--grammar` does the same for any format you can
describe in GBNF (a way of writing grammars):

```text
$ tensrun run -m qwen3 --json-schema '{"type":"object","properties":{"city":{"type":"string"},
    "country":{"type":"string"},"founded_year":{"type":"integer"}},
    "required":["city","country","founded_year"]}' "Tell me about Paris."
{ "city": "Paris", "country": "France", "founded_year": 1066 }
$ tensrun run -m qwen3 --grammar 'root ::= "yes" | "no"' "Is water wet?"
no
```

**The format will be right, but the facts might not be.** Paris wasn't founded in 1066: that was a small model's answer, and
another run said 1805.

The schema can be a file. `--json-schema '{}'` asks for any JSON object. A reply cut short by `--max-tokens` can stop halfway
through its JSON.

## Letting the model call functions (tools)

Tell the model which functions it may use with `--tools`, in the same JSON that OpenAI's API uses (one, a list, or a file).
When it wants to call one, tensrun prints the call:

```text
$ tensrun run -m qwen3 --tools '{"name":"get_weather","description":"Get the current weather for a city",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}' \
    "What is the weather in Paris right now?"
{"name":"get_weather","arguments":{"city":"Paris"}}
```

Running the function, and telling the model what came back, is up to your program.

`--tool-choice required` makes the model call something, `--tool-choice <name>` makes it call that one, and `none` stops it. A
model that's told to call something but won't can ramble on, so give those a `--max-tokens`.

This works even with small models that were never taught about tools, as tensrun explains it to them. How well they do is
another matter.

## Pictures

```text
$ tensrun run -m Qwen3.5-0.8B-Q4_K_M --image diagram.png "Describe this image in one sentence."
pictures: using the projector .../Qwen3.5-0.8B-GGUF/mmproj-F32.gguf (ALL_F32)
This image displays a collection of black, rectangular shapes arranged in a grid-like pattern against a white background.
```

`--image` takes a PNG or JPEG, and you can use it more than once. In a chat, `/image <file>` shows a picture with your next
message. It works with Qwen3.5, Qwen3-VL, Qwen2.5-VL and Gemma 4 (E2B, E4B and 26B A4B).

A GGUF model needs a second file to see pictures, called a projector (`mmproj-...gguf`), which is usually published beside it.
tensrun finds it if you have it, and `tensrun models` shows which models have one. If it isn't sure which file goes with your
model, it asks or lists them rather than guessing, and `--mmproj <file>` settles it. Hugging Face model folders don't need
one, as that part is already in the folder.

## Keeping the model loaded

Loading takes a few seconds. If your script asks ten questions, you only want to wait for that once, so add `--keep`:

```text
tensrun run --keep 10m -m llama-3.1-8b "..."    2.9 s: loads the model, and keeps it
tensrun run --keep 10m -m llama-3.1-8b "..."    0.6 s: it's already there
tensrun ps                                      show what's being kept, and until when
tensrun stop                                    let it go now
```

The model stays until nobody has used it for that long (10 minutes if you don't say). It works for `chat` too. With several
kept, `tensrun stop -m <words>` picks which, and `--all` stops them all.

You get the same replies as without `--keep`. Two runs share the loaded model if they use the same model and the same loading
settings (`--ctx`, `--device`, `--mode` and so on). Things like `--temp` can be different each time.

It isn't on the network: only your own account can reach it.

## Serving other programs

`tensrun serve` lets other programs use your models, through the same API as OpenAI's. Chat apps, editors, OpenAI's own
libraries and plain `curl` all work:

```text
$ tensrun serve
serving the 97 models on this machine at http://127.0.0.1:8080/v1, each loaded when a request names it (Ctrl-C stops)

$ curl http://127.0.0.1:8080/v1/chat/completions \
    -d '{"model":"qwen3 0.6b q8","messages":[{"role":"user","content":"Why is the sky blue?"}]}'
```

With OpenAI's Python library, that's `OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")`.

It does chat and plain completions (whole or streamed), tools, JSON answers (`response_format`, `json_schema` and `grammar`),
pictures, embeddings and reranking. If a model thinks first, that part comes separately, as `reasoning_content`.

### Chatting in a browser

`tensrun serve` also has a page of its own to chat on. Open the address it prints:

```text
to chat in a browser, open http://127.0.0.1:8080/
```

Pick a model at the top and write. The first message can take a while if the model isn't loaded yet. You can add pictures (PNG or
JPEG) if the model takes them, stop a reply, or ask for another try. Instructions, thinking and temperature are under Settings.

The chat stays in that tab. It isn't saved anywhere, so it's gone when you close or reload the page, unless you press Save.

The page comes from tensrun itself and loads nothing from the internet. If you'd rather not have it, use `--no-chat-page`.

### Which model answers

A request names the model, the same way `-m` does (but not by file path). `GET /v1/models` lists what's available. The model is
loaded when it's first asked for, and that request waits for it.

- Up to 3 models stay loaded, if there's room. `--max-models` changes that.
- When there isn't room, the one used longest ago goes first.
- One that nobody has used for 5 minutes is unloaded. `--unload-after` changes that (`90s`, `10m`, `2h` or `never`).
- `tensrun serve -m <model>` loads one at the start and keeps it. It also answers requests that don't name a model.

Other settings you give to `serve`, such as `--ctx` or `--temp`, apply to every model. A request can set its own sampling.

To turn a model's thinking on or off, put `"chat_template_kwargs": {"enable_thinking": true}` (or `false`) in the request.

### Who can use it

**Only programs on your own computer can connect**, and web pages open in your browser can't reach it. Other people with an
account on the same computer can, though. If that matters, use one of these:

- **A key:** set the `TENSRUN_API_KEY` environment variable. There's also `--api-key`, but other users can see that one in the
  list of running programs.
- **A private socket:** `--socket <path>`, which only your account can open.

`--host 0.0.0.0` lets other computers connect. Please set a key if you do that.

`--idle-exit <time>` stops the server when nobody has used it for that long. `/tensrun/v1/info` shows what it's doing, such as
how far a model has got with loading.

## Embeddings

An embedding turns a piece of text into a list of numbers, so that texts with similar meanings end up close together. It's what
most "search my documents" tools use.

```bash
tensrun embed -m Qwen3-Embedding-0.6B "text" "another text"
```

That prints a line of JSON for each text. With no text given, it reads one from each line of standard input. To serve them,
use `tensrun serve --embeddings`, which answers at `/v1/embeddings`.

It works with Qwen3-Embedding, and with BERT-style models such as bge-small-en-v1.5, bge-m3 and nomic-embed-text-v1.5.

- `--normalize N` chooses how the vectors are scaled (to length 1, unless you say otherwise).
- `--dimensions N` shortens them, for models made to allow it (Qwen3-Embedding).
- `--pooling mean`, `cls` or `last` is only needed for a plain BERT file that doesn't say which it uses.

## Reranking

A reranker scores how well each document answers a question, which is handy for sorting search results:

```bash
tensrun rerank -m <reranker> "query" "document one" "document two"
```

That prints a line of JSON for each document, best first, and `--top-n N` keeps only the best few. To serve it, use `tensrun
serve --reranking`, which answers at `/v1/rerank` in the forms Jina and TEI use.

It works with BERT rerankers, XLM-RoBERTa ones such as bge-reranker-v2-m3, and Qwen3-Reranker-0.6B. The scores are the model's
own, so their range depends on the model. (Qwen3's are between 0 and 1.)

Some BERT rerankers were converted to GGUF with a part missing, which makes them put the best answer last. tensrun refuses
those, and tells you how to convert them properly.

## Talking to another server

`tensrun chat --api <address>` and `tensrun run --api <address>` use a model on another server and load nothing here:

```bash
tensrun chat --api http://host:8080/v1 -m <model>
```

Any OpenAI-style server works, including OpenAI's own (`--api https://api.openai.com/v1`). If it needs a key, use `--api-key`
or `TENSRUN_API_KEY`. `OPENAI_API_KEY` is only ever sent to OpenAI.

If you're writing your own server or client in Rust, tensrun's are libraries you can use:
[tensserve](https://github.com/tenslib/tensserve) and [tensapi](https://github.com/tenslib/tensapi).
