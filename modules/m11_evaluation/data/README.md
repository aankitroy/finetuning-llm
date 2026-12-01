# M11 data

`mmlu.jsonl`: M11's regression suite, 285 multiple-choice questions, 5 from each of MMLU's 57
subjects, picked at random with seed 0 from the test split. Each line is
`{"subject", "question", "choices": [four answers], "answer": "A" | "B" | "C" | "D"}`.

- Source: [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) on Hugging Face, the `all/test`
  file. MMLU is by Hendrycks et al., "Measuring Massive Multitask Language Understanding"
  (ICLR 2021).
- Licence: MIT, which allows copying it here with this notice.
- Rebuild it with `uv run --with pyarrow python modules/m11_evaluation/data/fetch_mmlu.py`. The
  same seed gives the same questions.
