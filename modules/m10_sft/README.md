# M10 · Instruction & chat tuning (SFT)

**Builds on M5 to M9.** Every model you've tuned so far was an *instruct* model: Qwen had already taught it to chat. This module does that step yourself. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** turn a **base model**, Qwen2.5-1.5B, which has only ever continued text, into your rewrite assistant. It should answer in a fixed two-line **reply format**, handle a conversation of several turns, and stop when it's done. That's **supervised fine-tuning** (SFT) on chats: the same training as M5 to M9, with the loss on the assistant's replies only. You measure the base model before (it never stops), your tuned model after, and Qwen's own instruct model told the format, on the same 100 prompts.

**Time:** about 4 hours.

**Download:** [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), the base model (about 3 GB, Apache-2.0 licence), once, by `train.py` or the lesson. Qwen2.5-1.5B-Instruct is the one from M7.

**Memory:** `train.py` peaked at about 15 GB on the reference Mac (three models load one after another). The lesson peaks at about 9 GB. Close the lesson notebook (or restart its kernel) before you run `train.py`.

**Mac only for the runs:** MLX runs only on Apple-silicon Macs. The exercises run anywhere.

**Builds on your code:** `train.py` trains on your M9 dataset (`outputs/m09/`; run M9's `build.py` first), and uses your M7 `mlx_lora_config` and `load_mlx_adapter`.

## The reply format

Every reply of your assistant is two lines:

```
Plain: We want to start using the new sales plan across all twelve offices by the end of Q2.
Removed: operationalize
```

The `Removed` line lists the buzzwords from M5's list (`buzzwords.txt`) found in the user's text, in the order they appear, or `none`. Because the right answer is known, code can check every reply, not just its shape.

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M10's first step: a 4-minute narrated animation of the whole module, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m10_sft/lesson.ipynb
   ```

   | § | Section | You learn |
   |---|---|---|
   | 0 | Base vs instruct | the same prompt to both models |
   | 1 | Chat templates again | ChatML and its special tokens (M3) |
   | 2 | A reply format | why a format, and checking it with code |
   | 3 | Multi-turn chats | a system turn and several exchanges |
   | 4 | Learn from the replies only | the assistant-only loss mask |
   | 5 | The end token | why the base model never stops, and the fix |
   | 6 | Packing | less padding, more learning per step |
   | 7 | System prompts | what instructions can and can't do |
   | 8 | The same in trl | `SFTTrainer`, side by side |
   | 9 | The run | before, after, and the instruct model |
   | 10 | Your task | the exercises and the run |

2. **Do the exercises** in [`exercises.py`](exercises.py). Each one says in plain words what it is and lists numbered steps as comments.

   | # | You write | What it teaches | Lesson § |
   |---|---|---|---|
   | 1 | `format_reply(pair, buzzwords)` | the target reply, in the format | 2 |
   | 2 | `build_chat(pairs, system, buzzwords)` | a multi-turn chat | 3 |
   | 3 | `assistant_mask(ids, start_ids, end_id)` | learning from every reply, and its end | 4, 5 |
   | 4 | `pack(examples, max_len)` | whole chats in fewer rows | 6 |
   | 5 | `parse_reply(text)` | reading a reply, or rejecting it | 2 |
   | 6 | `format_report(replies, prompts, buzzwords)` | how often a model follows the format | 9 |

   Check your progress any time with `make check M=10`. The exercise tests run in seconds.

3. **Answer the understanding checks** in [`answers.toml`](answers.toml): six questions on base models, loss masks, the end token, packing, system prompts and checking formats. Predict first, then check yourself in the notebook.

4. **Train your assistant:**
   ```bash
   uv run python modules/m10_sft/train.py
   ```
   It groups your M9 training pairs into chats of 1 to 3 exchanges, with a system prompt that states the format; labels the assistant's replies with your exercise 3 and packs them into rows of 512 tokens with exercise 4; and trains rank-8 adapters (alpha 16) on `q_proj`, `k_proj`, `v_proj`, `o_proj` and the token embedding of the base model, for 150 steps at learning rate 2e-4. Before and after, it asks the model to rewrite M9's 50 test sentences, alone and as the second turn of a chat, and checks all 100 replies with your exercises 5 and 6. It asks the instruct model the same, told the format and not trained. Then it saves the adapter and loads it back with your M7 `load_mlx_adapter`. About 2 minutes.

5. **Pass the checkpoint:** run `make check M=10`. M10 turns green when every exercise passes, your answers are right, and your latest `train.py` run, with your current code and current M9 dataset:
   - trained the base model `Qwen/Qwen2.5-1.5B`
   - followed the format (two lines, and the model stopped) on at least **90%** of the held-out prompts
   - ended at least **90%** of its replies itself
   - named exactly the right buzzwords in at least **45%** of its Removed lines
   - gave the same reply after loading back from disk for at least **95%** of the prompts
   - peaked under **18 GB**

## What the reference runs measured

The same 100 held-out prompts (M9's 50 test sentences, alone and as a second turn):

| | format | stopped | Removed exactly right | held-out loss |
|---|---|---|---|---|
| base Qwen2.5-1.5B, untrained | 0% | 0% | 0% | 2.53 |
| base + your SFT (150 steps) | 100% | 100% | 62% | 0.62 |
| Qwen2.5-1.5B-Instruct, told the format | 52% | 97% | 1% | 1.55 |

Training took about 80 seconds of the 2-minute run. The untrained base model continues the user's text and never writes the end token. The instruct model follows the two-line shape about half the time, but almost never names the right buzzwords: nothing told it which words are on M5's list. Your tuned model learned both from your data.

**Why the token embedding is adapted too.** With adapters on q, k, v and o only, the format came out right after 150 steps, but the model **never stopped**: 0%, even with a rank of 16, the MLP layers, or a learning rate of 5e-4. The base model has hardly ever produced `<|im_end|>`; its embedding row is less than half as long as an ordinary token's, and in this model the embedding is also the output layer. One more adapter, on the embedding, fixed it: 100%. Lesson section 5 shows it.

The stretch runs:

| | format | stopped | answer tokens learned from in 150 steps |
|---|---|---|---|
| packing (the default) | 100% | 100% | 74,375 |
| no packing (`--no-packing`) | 100% | 100% | 54,048 |
| no end token in the labels (`--no-end-token`) | 0% | 0% | 71,130 |

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **base model** | A model trained only to continue text. | 0 |
| **instruct model** | A base model tuned on conversations, so it answers and stops. | 0 |
| **supervised fine-tuning** (SFT) | Training on examples of the answers you want. | 0 |
| **chat template** | The rule that turns a list of messages into one string of text with special tokens. | 1 |
| **special token** | A token for structure, like `<|im_start|>` or `<|im_end|>`, not for text. | 1 |
| **reply format** | A fixed shape every reply must have, so code can read it. | 2 |
| **multi-turn** | A chat with several user and assistant exchanges. | 3 |
| **loss mask** | Labels of -100 on the tokens the loss should skip. | 4 |
| **end token** | The token that ends a reply: `<|im_end|>` here. | 5 |
| **packing** | Putting several short examples in one row, instead of padding each. | 6 |
| **system prompt** | The first message of a chat: instructions for the whole conversation. | 7 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `{"role": "user", "content": text}` | One message of a chat. | Building chats. |
| `tok.apply_chat_template(messages)` | The chat as token ids, with the special tokens. | Before masking. |
| `add_generation_prompt=True` | Ends with the assistant's header, so the model answers next. | Asking for a reply. |
| `[-100] * len(ids)` | A label list that skips everything. | Starting a mask. |
| `ids[i : i + len(start)] == start` | Does the token list continue with start here? | Finding a reply's header. |
| `text.strip().split("\n")` | The lines of a reply, without the spaces around it. | Parsing a reply. |
| `line.startswith("Plain: ")` | Does the line begin with exactly that? | Checking the format. |
| `zip(replies, prompts)` | Walks two lists side by side. | The format report. |

## Stretch

- `train.py --no-end-token`: train without the end token in the labels, and read the replies in `outputs/m10/run.json`. (Run it again without the flag before `make check`.)
- `train.py --no-packing`: the same steps with padding instead of packing. Compare the answer tokens it learned from.
- Change the system prompt in `reply_format.py` and train again: does the tuned model still follow the format with a different prompt? (Put it back before `make check`.)

## Stuck?

- `make hint M=10 EX=3` gives a nudge for exercise 3 (`EX=q2` for question 2).
- `make solution M=10 EX=3` shows the reference answer for just that exercise.

Both are logged on your dashboard. Try for a while first. To redo the module from scratch, run `make reset M=10`, which also puts the lesson notebook back to unrun.
