# Scripts, other programs, and keeping a model loaded

Part of the guide to [tensrun](../README.md).

## One prompt, one reply

`tensrun run` answers a prompt and leaves. The prompt comes from the command line or
from standard input; the answer goes to standard output and nothing else does, so it can be piped on. The model's
reasoning is left out (`--reasoning` shows it on standard error); `-v` shows the loading and the token counts.

```text
tensrun run -m qwen3 "Name three colours."
git diff | tensrun run -m qwen3 --system "Write a commit message for this diff."
```

## An answer a program can read

`--json-schema` holds the answer to a JSON schema (given itself, or as a file):
the answer is JSON that fits it, with its properties in the schema's order, whatever the model would have written
otherwise. A model that reasons still reasons first. `--json-schema '{}'` asks for any JSON object. `--grammar`
holds the whole reply to a grammar in GBNF (a form of BNF). Both work with `--api` and `--keep` too.

```text
$ tensrun run -m qwen3 --json-schema '{"type":"object","properties":{"city":{"type":"string"},
    "country":{"type":"string"},"founded_year":{"type":"integer"}},
    "required":["city","country","founded_year"]}' "Tell me about Paris."
{ "city": "Paris", "country": "France", "founded_year": 1066 }
$ tensrun run -m qwen3 --grammar 'root ::= "yes" | "no"' "Is water wet?"
no
```

## Tools

`--tools` gives the model functions it may call (OpenAI's function objects as JSON: one, or a list, or
a file that holds them). When the model calls one, the call is printed as a line of JSON after any answer; running
the function, and telling the model its result, is the calling program's. `--tool-choice required` makes the model
call, `--tool-choice <name>` makes it call that function, `none` forbids it. Each model family writes its calls in
its own way, and tensrun reads each family's form. A model whose chat template knows no tools (many small models)
is given them in a generic form, as text in the system message with the reply held to a call or an answer, so
tools work with it too; how well is up to the model.

```text
$ tensrun run -m qwen3 --tools '{"name":"get_weather","description":"Get the current weather for a city",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}' \
    "What is the weather in Paris right now?"
{"name":"get_weather","arguments":{"city":"Paris"}}
```

A model that must call (`required`, or a name) and will not can write text until its limit: give such a run
`--max-tokens`.

The JSON is always well formed and fits the schema. Whether its values are right is the model's doing: that was a
small model's answer, and another run gave 1805. A reply cut short by `--max-tokens` can end before the JSON does.

## Pictures

A model with a vision tower can be shown pictures: `--image` shows a PNG or JPEG with the prompt, and
can be given more than once. Qwen3.5's models, Qwen3-VL, Qwen2.5-VL and Gemma 4's so far (E2B, E4B and the 26B A4B). The tower is a second file, the
model's *projector*, published beside the model as `mmproj-...gguf`. tensrun finds it on its own among the
projector files in the stores it reads, where one is surely that model's (it names the same model, and its kind and
size fit; one in the model's own folder is preferred), takes the most precise one where there are several number
formats, and says which it took; `tensrun models` shows in its `pictures` column which models have one. Where a
projector only may be the model's (it fits, and names another model), nothing is guessed: at a terminal tensrun
asks, elsewhere it lists them. `--mmproj <file>` names the projector yourself, and is needed for a model given as a
path with its projector elsewhere. A model that is a Hugging Face directory (Qwen3.5, Gemma 4) needs no projector
file at all: its vision weights are in the directory, and tensrun uses them from there (they give the very values of
a converted projector file).

```text
$ tensrun run -m Qwen3.5-0.8B-Q4_K_M --image diagram.png "Describe this image in one sentence."
pictures: using the projector .../Qwen3.5-0.8B-GGUF/mmproj-F32.gguf (ALL_F32)
This image displays a collection of black, rectangular shapes arranged in a grid-like pattern against a white background.
```

A picture's EXIF orientation is applied. A GGUF model sees a picture at the size its file's settings give it, a
model read from its publisher's directory at the size the publisher's processor gives it in transformers.

`tensrun serve` loads the model's projector at its start where one is surely the model's (or `--mmproj <file>`),
and takes images in requests the way OpenAI's API carries them (an `image_url` part
with a `data:` URL). In `tensrun chat`, `/image <file>` shows a picture with your next message, also when talking
to a server whose model takes pictures (`--api`, `--keep`).

## Keeping the model loaded

Loading takes seconds, and a script that asks ten questions should pay for it once.
With `--keep <time>` (on `run` and `chat`; 10 minutes when no time is given) the model is held by a background
tensrun, started by the first run (which shows its loading as usual), which leaves by itself when no request has
come for that long:

```text
tensrun run --keep 10m -m llama-3.1-8b "..."    2.9 s: starts the background server, which loads the model
tensrun run --keep 10m -m llama-3.1-8b "..."    0.6 s: the model is there
tensrun ps                                      the models kept: where each runs, its memory, when it leaves
tensrun stop                                    end it now (with several kept: -m <text> ends every one whose
                                                name holds the text, --all every one)
```

The replies are the same as without `--keep` (the same code answers), and a chat with `--keep` reuses the server's
cache from turn to turn. Runs share a server when they use the same model with the same device, mode, context and
other settings fixed at loading (`--ctx`, `--cache-type-k`, `--lookup`, `--draft` ...); sampling options (`--temp`,
`--seed` ...) go with each request. A run waits while the server loads its model, for 30 minutes at most. The
servers listen only on Unix sockets in a folder of yours alone (`$XDG_RUNTIME_DIR/tensrun`, else `tensrun-<user>`
in the temporary directory; owned by you, and open to nobody else), not on the network; each server's output is
kept in a log file beside its socket.

## Serving other programs

`tensrun serve` serves the models on this machine over the API that OpenAI's services
speak, so that programs written for it can use them: OpenAI's own libraries, chat front ends, editors, `curl`.

```text
$ tensrun serve
serving the 97 models on this machine at http://127.0.0.1:8080/v1, each loaded when a request names it (Ctrl-C stops)

$ curl http://127.0.0.1:8080/v1/chat/completions \
    -d '{"model":"qwen3 0.6b q8","messages":[{"role":"user","content":"Why is the sky blue?"}]}'
```

`GET /v1/models` lists every model the server can be asked for: the language models, and the models for embeddings
and reranking, that `tensrun models` lists, each with its kind, size and whether it is the one in memory (`meta`). A
request's `model` names one as `-m` would: its id as listed, a nickname, a Hugging Face repository already
downloaded, or a few words (a path is not taken from a request). Each endpoint looks among the models that can answer
it: chat and completions among language models, `/v1/embeddings` among models for embeddings, `/v1/rerank` among
rerankers. The model asked for is loaded then, and the request waits while it loads. It is loaded beside the models
already in memory where it is expected to fit (its files, a tenth more and 1 GiB, against the GPU's free memory, or
the CPU's on a machine without one); where it does not, or where 3 models are in memory already (`--max-models N`; 1
keeps one at a time), the least recently used leave first. A model larger than the GPU has it to itself. A model no
request has used for 5 minutes leaves memory, and the next request that names it loads it again; `--unload-after
<time>` sets that time (`90s`, `10m`, `2h`, or `never`). A name no model has is answered with status 404, and one
that several models match with 400 and their ids. `tensrun serve -m <model>` loads that model at the start; it
answers a request that names no model, or a name no model on this machine has, where it is a model for that
endpoint (a request for embeddings that names no model is refused with 400 when the `-m` model is a chat model);
its draft, `--mmproj` and `--chat-template` are its own; and it stays in memory however long it is unused, unless
`--unload-after` is given. Every other setting (the mode, the context, the device, sampling defaults) applies to
every model. Without `-m`, a request that names no model goes to the only model in memory that can answer it, and
is refused with 400 where there is not exactly one.

With OpenAI's Python library: `OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")`. It serves chat
completions and plain completions, whole or streamed, and the model list; a reply's reasoning comes apart from its
answer (`reasoning_content`), and the next turn of a conversation reuses the cache of the one before.

By default the server listens on 127.0.0.1, so only programs on this machine can connect. It refuses a request
whose `Host` or `Origin` header names another site, so a web page open in a browser cannot call it; but any other
user of this machine can, unless you give a key with `--api-key` or listen with `--socket <path>` on a Unix socket of
yours alone. A key on the command line can be seen by other users of the machine (`ps` shows it): set the
TENSRUN_API_KEY environment variable instead, which `serve` reads when `--api-key` is not given. `--host 0.0.0.0`
opens the server to other machines: give it a key then. `--idle-exit <time>` stops the server when no request has
come for that long. Sampling options given to `serve` are the defaults for requests that give
none. Every answer carries `Server: tensrun/<version> (goldnode)`, as `tensrun -V` names the program. The server
listens from the start: a request that comes while a model is loading waits for it, and
`/tensrun/v1/info` says how far the loading has got. Tool calling is served as OpenAI's API has it (`tools`, `tool_choice`, the
reply's `tool_calls`, whole or streamed, and `tool` messages with the results), and structured output: OpenAI's
`response_format` (a JSON schema, or `json_object`) and the `json_schema` and `grammar` fields other local servers
take. Whether a
model reasons when a request does not say is its chat template's choice; `"chat_template_kwargs":
{"enable_thinking": true}` (or `false`) in a request says. With `--embeddings` and a model made for them
(Qwen3-Embedding: its file says how it pools its hidden states into one vector; or an encoder such as
bge-small-en-v1.5, bge-m3 or nomic-embed-text-v1.5, which serves embeddings alone; a plain BERT file says nothing of how it pools: `--pooling mean`, `cls` or `last` does) it also answers `POST /v1/embeddings`,
a vector for each input, as numbers or base64, normalised (the Euclidean norm by default); `dimensions` shortens
the vectors of a model whose publisher documents that (Qwen3-Embedding) and is refused for any other, rather than
ignored. Images in chat requests are taken where the model's projector is loaded (see "Pictures" above); a request
with an image for a model without one is refused with a message, not answered as if it had not asked. The server is
the tensserve library, the API's types tensapi's.

## Reranking

`tensrun rerank -m <reranker> "query" "document one" "document two"` (the query, then the
documents) prints one line of JSON for each
document, best first: its index and score, as the model computes it (no sigmoid); `--top-n N` keeps the best. `tensrun serve
--reranking` answers `POST /v1/rerank` (also `/rerank`, `/v1/reranking`) in Jina's form (`documents`) and TEI's (`texts`, a
bare array, `return_text`). A reranker is a cross-encoder with a classification head: a BERT one (made keeping the pooler as
`cls`), an XLM-RoBERTa one such as bge-reranker-v2-m3 (a Hugging Face directory or a GGUF file) or a Qwen3 one
(Qwen3-Reranker-0.6B: the score is the probability of "yes", between 0 and 1). A BERT cross-encoder file converted
without its pooler, with the document's tokens given type 0, scores the documents in the opposite order to the
published model (the answering document last); tensrun refuses such a file and says how to convert it, rather than
return those scores.

## Embeddings

`tensrun embed -m Qwen3-Embedding-0.6B "text" "another text"` prints one line of JSON for each text,
the vector as an array of numbers (a text on each line of standard input without arguments; `--normalize N` and
`--dimensions N` as above; `--api URL` asks a server started with `--embeddings`). The vectors agree with reference
implementations on the same file to within 5e-5 per value, and a GPU gives the CPU's bits.

## Another server's model

`tensrun chat --api <address>` and `tensrun run --api <address>` talk to any
OpenAI-compatible server and load nothing here: `--api http://host:8080/v1`, with `--api-key` (or TENSRUN_API_KEY)
where the server asks for one. OPENAI_API_KEY is used for OpenAI's own API (`--api https://api.openai.com/v1`) and
never sent to another server. `-m` then names the model to that server.
