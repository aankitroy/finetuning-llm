# $name

A small rewrite assistant: give it a sentence full of business jargon and it answers
`Plain: <the same sentence in plain English>`. Exported on $date as GGUF files for llama.cpp
and the tools built on it (Ollama, LM Studio, llama-server).

## Base model and licence

- Base model: $base.
- Licence: Apache-2.0, the base model's. It allows use, change and redistribution, also
  commercially, as long as the licence and its notices travel with the model and changes are
  stated. This card states the changes; when you share the files, include the licence text
  (https://www.apache.org/licenses/LICENSE-2.0) alongside them.

## What was trained

1. M9: a dataset of jargon sentences and plain rewrites, made and filtered for this course.
2. M10: supervised fine-tuning with a LoRA adapter ($m10_lora).
3. M12: preference tuning (DPO) with a second LoRA adapter ($m12_lora),
   on pairs of the model's own rewrites.

Both adapters are merged into the weights: one file, no adapter needed at run time.

## Files

- `rewrite-f16.gguf`: 16-bit weights, the reference.
- `rewrite-q8_0.gguf`: 8-bit (Q8_0), about half the size.
- `rewrite-q4_k_m.gguf`: about 4.5-bit (Q4_K_M), about a third of the size.

## How it was tested

$n_sentences held-out test sentences (in the `Plain:` format, chrF against a human rewrite) and
$n_mmlu MMLU questions (general knowledge, to see what fine-tuning and quantization cost). Each
number has its 95% bootstrap interval.

| | size | in the format | chrF | MMLU (95% interval) |
|---|---|---|---|---|
$table

## Intended use and limits

- For rewriting single sentences of jargon into plain English, in English.
- Small (1.5B parameters): it can drop or change facts in a sentence, and it knows less than a
  large model. Check what it writes before you rely on it.
- Trained on a small, synthetic dataset; not tested for safety, bias or other languages.
- Not a chat assistant: the system prompt it was trained with should be used.
