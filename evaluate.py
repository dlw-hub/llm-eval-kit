"""Evaluate JSONL predictions using exact match and token F1."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def token_f1(reference: str, prediction: str) -> float:
    a, b = tokens(reference), tokens(prediction)
    if not a or not b:
        return float(a == b)
    overlap = sum((Counter(a) & Counter(b)).values())
    return 2 * overlap / (len(a) + len(b))


def evaluate(path: Path) -> dict:
    rows = []
    seen = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or any(not isinstance(row.get(k), str) for k in ("id", "reference", "prediction")):
                raise ValueError("id, reference and prediction must be strings")
            if not row["id"] or row["id"] in seen:
                raise ValueError("id must be nonempty and unique")
            seen.add(row["id"])
            ref, pred = row["reference"], row["prediction"]
            rows.append({"id": row["id"], "exact_match": float(tokens(ref) == tokens(pred)), "token_f1": token_f1(ref, pred)})
        except ValueError as exc:
            raise ValueError(f"Line {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("No examples found")
    return {"count": len(rows), **{k: sum(row[k] for row in rows) / len(rows) for k in ("exact_match", "token_f1")}, "examples": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = json.dumps(evaluate(args.input), indent=2)
        if args.output:
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            print(result)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
