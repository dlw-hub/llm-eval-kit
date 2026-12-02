# LLM Eval Kit

A lightweight, offline evaluation CLI for short-answer model predictions. Compare normalized exact match and token-level F1 without API keys or dependencies.

## Quick start

Requires Python 3.10+.

```sh
python evaluate.py sample.jsonl
python evaluate.py sample.jsonl --output report.json
python -m unittest discover -s tests -v
```

Each JSONL record needs a unique string `id` and string `reference` and `prediction` fields. The report includes aggregate averages and per-example results. Normalization is case-insensitive and ignores punctuation; repeated tokens count in F1. Empty normalized answers match each other.

## Limitations

Lexical overlap is not a measure of factual accuracy or semantic equivalence. Use these metrics for short, constrained answers and supplement them with expert review when needed. The sample is synthetic.

## Next steps

Add dataset categories, model comparisons, and a semantic scoring adapter.
