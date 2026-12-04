# M15 · Serve & integrate

**Builds on M14.** Your rewrite assistant is now one file, `outputs/m14/rewrite-q4_k_m.gguf`. In M15 it becomes a **service**: a program other programs send requests to, the way apps talk to ChatGPT or Claude. You write the **client** side, which is what every app that uses a model needs, then measure what serving costs and buys, and whether your fine-tune was worth it compared with just prompting a stock model. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** you write the pieces of a model client: the **request**, reading a **streamed** reply, keeping a long chat inside the **context**, **latency percentiles**, **checking a reply** automatically, and **retrying** when the server is briefly unavailable. Then one command, `bench.py`, serves your model with `llama-server` and tests it with your code; `chat.py` is a terminal chat built on the same pieces.

**Time:** about 3½ hours.

**Install:** nothing new. `llama-server` came with llama.cpp in M14 (`brew install llama.cpp`). The client uses only Python's standard library.

**Download:** Qwen2.5-1.5B-Instruct (about 3 GB), if M9 or M13 didn't already fetch it: `bench.py` exports it with your M14 code to compare with your fine-tune.

**Memory:** `bench.py` peaked at about 9 GB in the reference run (exporting the Instruct model); the served model itself takes about 1.3 GB. The lesson peaks at about 2 GB.

**Builds on your code:** `bench.py` serves your M14 file (from a real, not `--tiny`, `export.py` run), writes the comparison file with your M14 exercises, and scores the comparison with your M5 `chrf` and `count_buzzwords` and your M11 `bootstrap_ci` and `paired_difference`.

## The idea in one picture

```
            your chat_request ──▶  POST /v1/chat/completions  ──▶ llama-server, 8 slots
   chat.py / bench.py                                              (your M14 file)
            your read_stream  ◀──  data: {"delta": "Plain"} ...  ◀──┘
   your fit_history keeps the chat inside a slot's 1024 tokens
   your with_retries waits out a server that is still loading
   your validate_reply and percentile turn replies and timings into a verdict
```

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M15's first step: a 5-minute narrated animation of the whole module, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m15_serve/lesson.ipynb
   ```

   | § | Section | You learn |
   |---|---|---|
   | 0 | From a file to a service | what a model server does |
   | 1 | One request by hand | the OpenAI chat-completions format |
   | 2 | Streaming | server-sent events, a few words at a time |
   | 3 | Latency | time to the first word, tokens per second, percentiles |
   | 4 | Throughput vs latency | slots and continuous batching |
   | 5 | Prompt caching | reusing the work for a prompt's start |
   | 6 | Context length limits | what happens when a chat outgrows its slot |
   | 7 | When things go wrong | timeouts, retries, checking replies |
   | 8 | Fine-tune, prompt, or retrieve? | your model vs a prompted stock model; RAG |
   | 9 | Other servers | Ollama, `mlx_lm.server`, vLLM: the same API |
   | 10 | Your task | the exercises, `bench.py` and `chat.py` |

2. **Do the exercises** in [`exercises.py`](exercises.py). Each one says in plain words what it is and lists numbered steps as comments.

   | # | You write | What it teaches | Lesson § |
   |---|---|---|---|
   | 1 | `chat_request(messages, max_tokens, stream, temperature)` | the request every server takes | 1 |
   | 2 | `read_stream(lines)` | a reply that arrives a few words at a time | 2 |
   | 3 | `fit_history(messages, count_tokens, budget)` | long chats in a short context | 6 |
   | 4 | `percentile(values, q)` | p50 and p95, not just an average | 3 |
   | 5 | `validate_reply(response, max_tokens)` | checking replies automatically | 7 |
   | 6 | `with_retries(call, attempts, base_delay)` | which errors to try again | 7 |

   Check your progress any time with `make check M=15`. None of the exercise tests needs a model or a server.

3. **Answer the understanding checks** in [`answers.toml`](answers.toml): six questions on streaming, throughput and latency, the cache, retries, and fine-tuning vs prompting vs retrieval.

4. **Serve and test your model:**
   ```bash
   uv run python modules/m15_serve/bench.py
   ```
   1. Starts `llama-server` with your M14 file: 8 **slots** (requests served at once) sharing 8192 tokens, 1024 each.
   2. **Smoke test:** 12 requests (8 sentences, one streamed, a 3-exchange conversation, one cut off at 5 tokens, one too long for a slot). Each reply is checked by your `validate_reply` and by the course; they must agree, and yours must catch the cut-off one.
   3. **Streaming:** M5's 50 test sentences, streamed and not, one at a time: the same text?
   4. **Throughput vs latency:** 48 sentences with 1, 4 and 8 users at once.
   5. **Prompt caching:** a system prompt with 15 examples (816 tokens), with the cache off, then on.
   6. **Context:** a 20-exchange conversation, too long for a slot; your `fit_history` trims it.
   7. **Fine-tuning vs prompting:** your model, and Qwen2.5-1.5B-Instruct (exported with your M14 code) told the format, then also given 15 examples, on M5's 50 test sentences.
   8. **`chat.py`** answers two sentences.
   9. `outputs/m15/run.json`, `report.md`, and a line in `runs.jsonl`. The server is always stopped at the end.

   About a minute, plus the Instruct model's download if it isn't on your Mac yet. The Instruct file is made once and kept until your M14 exercises change.

   Then chat with it yourself:
   ```bash
   uv run python modules/m15_serve/chat.py
   ```

5. **Pass the checkpoint:** run `make check M=15`. M15 turns green when every exercise passes, your answers are right, and your latest `bench.py` run, with your current code and M14 file:
   - passed the smoke test: every reply fine by the course's checks **and** yours, yours caught the cut-off reply, and the too-long conversation was refused (HTTP 400) and then answered once trimmed
   - streamed the same text as not streamed, for all 50 sentences
   - got at least **1.5×** the throughput with 8 users at once as with 1
   - with the cache on, read at most **10%** of the long prompt per request
   - kept your model in the `Plain:` format at least **95%** of the time
   - ran `chat.py` (both replies came back) and left no server running

## What the reference run measured

`llama-server`, 8 slots, greedy, at most 96 tokens a reply.

| users at once | tokens/s (all users) | requests/s | latency p50 | p95 | same as one user |
|---|---|---|---|---|---|
| 1 | 227 | 8.7 | 115 ms | 148 ms | 48 of 48 |
| 4 | 498 | 19.1 | 201 ms | 260 ms | 47 of 48 |
| 8 | 754 | 29.0 | 260 ms | 354 ms | 46 of 48 |

- **Streaming:** the first word after 23 ms (p50); streamed text the same as not streamed for 50 of 50 sentences.
- **Prompt caching:** an 816-token prompt read in full without the cache (94 ms of prompt work per request); with it, 25 tokens (23 ms): 3.1% of the work.
- **Context:** a 20-exchange conversation of 1209 tokens was refused by a 1024-token slot; `fit_history` kept the newest 15 exchanges (917 tokens) and the reply was fine.

Fine-tuning vs prompting, M5's 50 test sentences:

| | in the format | chrF | buzzword-free | prompt tokens | latency p50 |
|---|---|---|---|---|---|
| your fine-tuned model | 100% | 61.6 (57.9–64.9) | 88% | 78 | 107 ms |
| Instruct, told the format | 6% | 53.8 (50.7–57.1) | 56% | 78 | 156 ms |
| Instruct + 15 examples | 0% | 56.9 (53.4–60.4) | 68% | 816 | 108 ms |

Fine-tuned minus Instruct with examples, chrF: +4.7 (+0.9 to +8.1). The whole run took 64 seconds, making the Instruct file included; peak 8.7 GB.

Four things to read in it:

- **More users, more work done, slower for each.** Eight at once got 3.3× the tokens per second, but each person waited 2.3× as long (p50). A server for many people runs batched; a model on your own laptop, for you alone, is fastest one at a time.
- **Batching changes a few replies.** With 8 at once, 2 of 48 replies differed slightly from the one-at-a-time ones: the arithmetic of a batch isn't exactly the arithmetic of one. Greedy isn't a promise of identical text across servers or loads.
- **The cache pays for long, shared prompts.** Fifteen examples cost 816 prompt tokens per request; the cache reads them once. Without it, prompting with examples costs real time on every request.
- **The fine-tune was worth it here.** The stock Instruct model never produced the two-line format, even with 15 examples, and its rewrites were worse (chrF 56.9 vs 61.6, the interval of the difference above 0), at 10× the prompt. Examples got it part of the way on content. For a format and a style, fine-tune; for facts that change, retrieve (lesson section 8).

Speeds are from this Mac with other apps open; yours will differ.

## Ollama (optional)

Ollama runs GGUF files too, behind the same API. With the Ollama app (or `ollama serve`) running, put a file named `Modelfile` in the course folder:
```
FROM ./outputs/m14/rewrite-q4_k_m.gguf
PARAMETER temperature 0
PARAMETER num_ctx 4096
PARAMETER stop <|im_end|>
```
```bash
ollama create rewrite -f Modelfile      # copies the file into Ollama's own store (about 1 GB)
uv run python modules/m15_serve/chat.py --url http://localhost:11434/v1 --model rewrite
ollama rm rewrite                       # when you're done
```
Ollama reads the chat template from your file. Its first reply is slower: it loads the model when it's first asked.

The `openai` Python package talks to any of these servers (not installed by the course):
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
reply = client.chat.completions.create(model="rewrite", messages=messages, max_tokens=96)
```

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **model server** | A program that keeps a model loaded and answers requests over HTTP. | 0 |
| **OpenAI-compatible API** | The request and reply shapes OpenAI made common; most servers accept them. | 1 |
| **streaming** | Sending the reply a few tokens at a time as it's written. | 2 |
| **server-sent events (SSE)** | The `data: …` lines a streamed reply arrives in. | 2 |
| **time to first token** | How long until the first word of a reply appears. | 3 |
| **latency** | How long one request takes. | 3 |
| **percentile (p50, p95)** | The time half (or 95%) of requests were faster than. | 3 |
| **throughput** | How much work the server gets done per second, all users together. | 4 |
| **slot** | One request the server can work on at once, with its share of the context. | 4 |
| **continuous batching** | Running every slot's next token in one pass of the model; requests join and leave the batch at every step. | 4 |
| **prompt caching** | Reusing the server's work for the start of a prompt it has seen. | 5 |
| **context length** | How many tokens a request (prompt plus reply) may have. | 6 |
| **retry with backoff** | Trying again after a wait that grows each time. | 7 |
| **smoke test** | A quick end-to-end check that the whole thing works at all. | 7 |
| **RAG (retrieval-augmented generation)** | Looking up relevant text and putting it in the prompt. | 8 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `json.loads(text)`, `json.dumps(obj)` | Text to Python and back. | Exercises 1 and 2. |
| `yield piece` | Hand back one value at a time, from a generator. | Exercise 2. |
| `line.startswith("data: ")`, `line[len("data: "):]` | Check a prefix; drop it. | Exercise 2. |
| `messages[:1]`, `messages[1:-1]`, `messages[-1:]` | First, middle, last as lists. | Exercise 3. |
| `math.ceil(x)` | Round up. | Exercise 4. |
| `try: … except urllib.error.HTTPError as e: e.code` | Catch an error code from a server. | Exercise 6. |
| `base_delay * 2**k` | 0.5, 1, 2, … seconds. | Exercise 6. |

## Stretch

- Run `chat.py` and talk to it for a long time: watch it forget the oldest exchanges.
- Change `SLOTS` in `bench.py` to 2 and 16. Where does throughput stop growing, and what happens to p95?
- Move the 15 examples to the end of the system prompt, after a line that changes on every request (say, the time). What does the cache save now?
- Serve the Q8_0 file instead and compare speed and replies.

## Stuck?

- `make hint M=15 EX=2` gives a nudge for exercise 2 (`EX=q2` for question 2).
- `make solution M=15 EX=2` shows the reference answer for just that exercise.

Both are logged on your dashboard. Try for a while first. To redo the module from scratch, run `make reset M=15`, which also puts the lesson notebook back to unrun.
