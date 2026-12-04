# M15 · Serve & integrate — design

Chosen in chat on 2026-12-05: approach 1 below ("yes"), after the user had handed technical choices
to Claude ("please proceed with what you feel right"). Calls not quoted from COURSE.md are
*Claude's call*.

## Why
COURSE.md M15: use your model like a real product. Serve it behind an OpenAI-compatible API (Ollama
or `mlx_lm.server`), plus a small chat UI or CLI that calls it. Concepts: throughput vs latency,
context length limits, prompt caching, when to fine-tune vs when to use RAG or prompting.
Checkpoint: an end-to-end smoke test hits the local API and validates its responses.

After M14 the learner has `outputs/m14/rewrite-q4_k_m.gguf`, a file any llama.cpp-based tool runs.
M15 turns it into a service and teaches the client side of serving: what a request is, how a
streamed reply arrives, what concurrency costs and buys, what caching saves, what to do when a
conversation outgrows the context, how to check replies automatically, and when a fine-tune was
worth it compared with prompting.

## Goals / non-goals / anti-goals
- Goals: same beginner-first shape as M1–M14 (video first, concept-first lesson with **What each
  line does** boxes, glossary, syntax table, numbered steps and "In plain words" in exercises,
  Predict cells, hints, `make solution`). The learner writes the client pieces every served model
  needs; one command, `bench.py`, uses them to smoke-test and measure the served model; `chat.py`
  is a terminal chat app built on them.
- Non-goals: writing a server; a web UI; GPU/cloud serving (vLLM, TGI are named in the lesson);
  building a RAG system (explained and compared in the lesson, not built); authentication;
  running Ollama in the checkpoint (shown as an optional README step).
- Anti-goals: a smoke test that passes on a validator that accepts anything; latency numbers
  without percentiles; claiming the fine-tune won without the comparison; leaving a server running
  after a run; touching the learner's earlier outputs.

## Constraints
- Mac M5 Max, 36 GB, ~20 GB used by other apps: `bench.py` peak ≤ 16 GB (it is ~6 GB, while it
  builds the instruct GGUF), lesson ≤ 12 GB; one `llama-server` at a time, always stopped.
- No new Python dependency: the client is `urllib` + `json` (the lesson shows the `openai` package's
  equivalent as a snippet, not installed). llama.cpp from Homebrew, already required by M14.
- Prerequisites: the learner's M14 run (`outputs/m14/rewrite-q4_k_m.gguf` and `run.json`), their
  M14 exercises (to build the instruct comparison file), their M5 exercises (chrF, buzzwords), M5's
  test and train data, M10's `reply_format.py`. Missing ones get a plain "run M14's export.py
  first" message before anything loads.
- Never touch the learner's own files; build-time runs use `FTCOURSE_OUTPUTS` in scratch and
  `FTCOURSE_SOLUTIONS=1`.

## Approaches
1. **`llama-server` on the learner's M14 Q4_K_M (chosen).** The program M14 already uses; OpenAI
   API; its slots, continuous batching and prompt cache are visible and measurable. Ollama gets an
   optional step (`ollama create` from the same file; same API).
2. Ollama as the server: more product-like, but a background daemon with its own model copy, and
   its concurrency and caching are less visible to measure.
3. `mlx_lm.server` with the adapters: ignores M14's file; weaker at concurrent serving.

## Spike results (2026-12-05, throwaway code in the session scratchpad)
`llama-server -m rewrite-q4_k_m.gguf -c 8192 -np 8 -ngl 99` (8 slots share 8192 tokens: 1024
each), M5's test sentences, greedy, 96 tokens:

| users at once | tokens/s (all users) | requests/s | latency p50 | p95 | in the format |
|---|---|---|---|---|---|
| 1 | 207 | 8.0 | 122 ms | 149 ms | 100% |
| 4 | 429 | 16.5 | 236 ms | 288 ms | 100% |
| 8 | 606 | 23.3 | 329 ms | 410 ms | 100% |

- Streaming: first token after 23 ms, whole reply 150 ms. Streamed text equals the non-streamed
  reply on all 50 sentences (one at a time). With 8 at once, 48 of 50 replies were identical to the
  one-at-a-time ones (batched arithmetic differs slightly); repeating one at a time: 50 of 50.
- Prompt caching, a 750-token system prompt (style note + 15 examples): without the cache every
  request processed ~750 prompt tokens (~88 ms); with it ~25 (~23 ms); latency ~220 → ~145 ms.
- Context limit: a 3058-token request to a 1024-token slot gets HTTP 400,
  `exceed_context_size_error` with `n_prompt_tokens` and `n_ctx`.
- Multi-turn (checked after the builder check): conversations of 1, 2, 3, 6 and 9 exchanges with
  the model's own earlier replies; the last reply was in the format 10 of 10 each time (M10
  trained on chats of 1–3 exchanges). 9 exchanges are ~527 prompt tokens, so a conversation that
  overflows a 1024-token slot needs about 20 exchanges.
- Fine-tune vs prompting (Qwen2.5-1.5B-Instruct exported with M14's own code to Q4_K_M, 0.99 GB;
  15 examples from M5's *train* set):

| M5's 50 test sentences | format | chrF | buzzword-free | prompt tokens |
|---|---|---|---|---|
| fine-tuned (M14 Q4_K_M) | 100% | 61.6 | 88% | 78 |
| Instruct, told the format | 6% | 53.8 | 56% | 78 |
| Instruct + 15 examples | 0% | 56.9 | 68% | 816 |

The instruct model leaves out "Plain:" and puts "Removed:" on the same line even with examples:
prompting moved chrF and buzzwords part of the way, at 10× the prompt, and never got the format.

## The design
### What the learner writes (`exercises.py`, six)
1. `chat_request(messages, max_tokens, stream=False, temperature=0.0)` → the JSON body of an
   OpenAI chat-completions request (`messages`, `max_tokens`, `temperature`, `stream`).
2. `read_stream(lines)` → generator of text pieces from server-sent-event lines: only
   `data: ` lines; stop at `data: [DONE]`; skip blank lines and chunks with no `content` (the first
   chunk has only the role); raise `RuntimeError` with the message when a chunk carries `error`.
3. `fit_history(messages, count_tokens, budget)` → a shorter conversation that fits: keep the system
   message and the newest user message; drop the oldest user+assistant exchanges first; never split
   an exchange; `ValueError` if even system + newest message exceed the budget. `count_tokens`
   takes a whole list of messages and returns the prompt's length after the chat template
   *(Claude's call, builder check: per-message sums leave out the template's tokens)*; given by
   `client.py` (`/apply-template` then `/tokenize`), and by simple stand-ins in the tests.
4. `percentile(values, q)` → nearest-rank percentile (`q` in 0–100; sorted copy; the value at rank
   ceil(q/100·n), at least 1). Used for p50/p95.
5. `validate_reply(response, max_tokens)` → list of problems, empty when fine: has exactly one
   choice; `message.content` is a non-empty string; `finish_reason` is `"stop"` (a `"length"`
   finish is a problem: the reply was cut off at `max_tokens`; anything else is a problem too);
   the reply is in the `Plain:`/`Removed:` format (via `reply_format.parse_plain`, given);
   `usage.completion_tokens` ≤ `max_tokens`. *(Claude's call, builder check: a cut-off reply is a
   problem in itself, which is what lets the smoke test catch a validator that accepts
   everything.)*
6. `with_retries(call, attempts=3, base_delay=0.5, sleep=time.sleep)` → calls `call()`; on
   `ConnectionError`, `TimeoutError` or an HTTP 503 retries after base_delay·2^k; re-raises the last
   error; never retries any other HTTP error (a 400 won't fix itself). The errors are the ones the
   course's `client.py` raises: `ConnectionError`, `TimeoutError`, `urllib.error.HTTPError`.

Given: the HTTP plumbing (`client.py`, course-owned: `post_json`, `post_stream` returning lines,
`count_tokens` via `/tokenize`), the server start/stop (M14's `gguf_file.Server`, extended with the
slot and context flags).

### `bench.py` (one command, ~3 minutes)
Outputs in `outputs/m15/`:
1. **Preflight** (exercises called on tiny inputs, M14 run and file present, llama.cpp present).
2. **Smoke test** against the learner's served Q4_K_M, with their client and their
   `validate_reply`, and the course's own checks on the same replies (so a validator that accepts
   everything is caught): 12 requests — 8 M5 test sentences, one streamed, one multi-turn (3
   exchanges), one with `max_tokens` 5 (comes back `"length"`; their validator must report a
   problem), one deliberately oversized (must be a 400, then succeed after `fit_history`). The
   streamed reply has no `finish_reason`/`usage` from `read_stream`, so it is checked by the
   course for format and for equality with the same request non-streamed, not by
   `validate_reply` *(Claude's call, builder check)*.
3. **Streaming:** M5's 50 sentences streamed and non-streamed, one at a time; time to first token
   p50; streamed text must equal non-streamed text.
4. **Throughput vs latency:** 48 sentences at 1, 4 and 8 users at once; tokens/s, requests/s,
   p50/p95 latency (their `percentile`); replies identical to one-at-a-time, counted.
5. **Prompt caching:** the 15-example system prompt, 6 requests with `cache_prompt` off, then 1
   warm-up and 6 requests with it on; prompt tokens processed and prompt time per request (from
   the server's `timings`), averaged over the 6 measured requests of each pass. The warm-up is
   the cache being filled, reported, not averaged *(Claude's call, builder check)*. The off pass
   reuses nothing, so order doesn't leak cache into it.
6. **Context:** a 20-exchange conversation (M5 sentences and the model's own replies, about
   1100 tokens) that exceeds the slot; the raw request gets 400; `fit_history` with `count_tokens` and budget = slot − max_tokens
   makes it fit and the reply is valid.
7. **Fine-tune vs prompting:** build `instruct-q4_k_m.gguf` once (Qwen2.5-1.5B-Instruct, already
   cached since M9 and M13 (downloaded with a message if not), written with the learner's M14 exercises and `llama-quantize`; cached by their
   M14 exercises' sha); M5's 50 test sentences for fine-tuned, Instruct, Instruct + 15 examples;
   format, chrF, buzzword-free (their M5 code), prompt tokens, latency; intervals with their M11
   code.
8. **`chat.py` works:** run it non-interactively (two lines on stdin, then `/quit`) and record that
   both replies came back.
9. `run.json`, `report.md`, `runs.jsonl`. Cached by the M14 file's sha, the learner's
   `exercises.py` sha and the settings (measurements re-run each time; only the instruct GGUF is
   cached).

### `chat.py`
A terminal chat with the rewrite assistant: starts `llama-server` on the M14 Q4_K_M (or uses
`--url` for a running one, e.g. Ollama's), streams replies with `read_stream`, keeps history and
trims it with `fit_history`, retries with `with_retries`, prints time to first token and tokens/s
after each reply; `/reset`, `/quit`.

### Pass rule
Exercises pass; answers right; the latest `bench.py` run, with current code and the current M14
file:
- smoke test: every reply the course's checks call good, the learner's `validate_reply` also calls
  good, and on the `max_tokens` 5 reply it reports a problem; the oversized request got a 400 and
  the trimmed one succeeded;
- streamed text equals non-streamed on all 50;
- 8 users at once give ≥ 1.5× the tokens/s of 1 user;
- with the cache, prompt tokens processed per warm request ≤ 10% of without (spike: ~3%);
- the fine-tuned model in the format ≥ 95% (the comparison itself is reported, not required);
- `chat.py` returned both replies; no server left running (checked by the run).

### Lesson (≤ 12 GB, starts one `llama-server` on the learner's M14 Q4_K_M, stops it at the end)
0 From a file to a service · 1 One request by hand (the OpenAI chat-completions format) ·
2 Streaming (server-sent events) · 3 Latency: time to first token and tokens/s · 4 Throughput vs
latency (slots, continuous batching, why 2 of 50 replies change) · 5 Prompt caching · 6 Context
length limits and trimming history · 7 When things go wrong: timeouts, retries, validating replies
· 8 Fine-tune, prompt, or retrieve? (the comparison from the reference run; RAG in brief) ·
9 Other servers: Ollama, `mlx_lm.server`, vLLM (same API) · 10 Your task.

### Content
README (numbers from the reference run, glossary, syntax table, the Ollama step:
`ollama create rewrite -f Modelfile`, `ollama run`, and `chat.py --url
http://localhost:11434/v1`), answers.toml (six), hints, module.toml metrics (`latency_p50_ms`,
`ttft_p50_ms`, `throughput_8_tok_s`, `cache_speedup`, `format_rate`), `data/reference_run.json`,
video (≈ 5 min), content and bench tests, `test_module_solutions` tiny run (tiny mode: no
llama.cpp model can run the tiny model, so tiny mode exercises the client against a small fake
OpenAI-compatible server in-process, and skips the measurements with a recorded reason), CHANGELOG,
COURSE.md M15 line.

## Left to the builder
The fake server's exact shape for tiny mode; the 12-exchange conversation's construction; slot and
context flags beyond `-np 8 -c 8192`; chat.py's prompt string and colours; how the server-left-
running check is done.
