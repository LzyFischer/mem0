"""Compute F1 and BLEU-1 over LOCOMO results.

Operates on the result JSON files produced by search_answer.py. Can score a
single conversation or aggregate across all conversation files in a directory.

F1: token-level F1 between normalized prediction and gold (SQuAD-style).
BLEU-1: corpus-level unigram BLEU with smoothing.

Usage:
    # one file
    python -m src.evaluate --input results/results_conv0.json --output results/eval_conv0.json

    # all files in a directory (pattern: results_conv*.json)
    python -m src.evaluate --input_dir results --output results/eval_all.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import string
from collections import Counter, defaultdict
from typing import Any

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

# -----------------------------------------------------------------------------
# Normalization (SQuAD-style)
# -----------------------------------------------------------------------------
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(s: str) -> str:
    if s is None:
        return ""
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    s = " ".join(s.split())
    return s


def f1_score(pred: str, gold: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()

    if len(gold_tokens) == 0 or len(pred_tokens) == 0:
        # If either is empty, F1 is 1 iff they are both empty
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu1_score(pred: str, gold: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    smoother = SmoothingFunction().method1
    # weights=(1,0,0,0) -> pure unigram BLEU
    return sentence_bleu(
        [gold_tokens], pred_tokens,
        weights=(1.0, 0.0, 0.0, 0.0),
        smoothing_function=smoother,
    )


# -----------------------------------------------------------------------------
# Scoring
# -----------------------------------------------------------------------------
def score_results(items: list[dict]) -> dict[str, Any]:
    """Annotate each item with f1 and bleu1, then aggregate."""
    annotated: list[dict] = []
    per_cat_f1: dict[Any, list[float]] = defaultdict(list)
    per_cat_b1: dict[Any, list[float]] = defaultdict(list)

    for it in items:
        gold = it.get("ground_truth", "")
        pred = it.get("prediction", "")
        # LOCOMO `answer` field is occasionally not a string (e.g. numbers)
        if not isinstance(gold, str):
            gold = json.dumps(gold, ensure_ascii=False)
        f1 = f1_score(pred, gold)
        b1 = bleu1_score(pred, gold)
        cat = it.get("category", "unknown")

        annotated.append({**it, "f1": f1, "bleu1": b1})
        per_cat_f1[cat].append(f1)
        per_cat_b1[cat].append(b1)

    overall_f1 = (
        sum(s for lst in per_cat_f1.values() for s in lst)
        / max(1, sum(len(v) for v in per_cat_f1.values()))
    )
    overall_b1 = (
        sum(s for lst in per_cat_b1.values() for s in lst)
        / max(1, sum(len(v) for v in per_cat_b1.values()))
    )

    by_category = {}
    for cat in sorted(per_cat_f1.keys(), key=lambda x: str(x)):
        fs = per_cat_f1[cat]
        bs = per_cat_b1[cat]
        by_category[str(cat)] = {
            "count": len(fs),
            "f1": round(sum(fs) / len(fs), 4) if fs else 0.0,
            "bleu1": round(sum(bs) / len(bs), 4) if bs else 0.0,
        }

    return {
        "n": len(annotated),
        "overall": {
            "f1": round(overall_f1, 4),
            "bleu1": round(overall_b1, 4),
        },
        "by_category": by_category,
        "items": annotated,
    }


# -----------------------------------------------------------------------------
# IO
# -----------------------------------------------------------------------------
def load_results_file(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "results" in data:
        return data["results"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unrecognized results format in {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="Single results file to score")
    ap.add_argument("--input_dir", help="Directory containing results_conv*.json")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    all_items: list[dict] = []
    per_file: dict[str, dict] = {}

    if args.input:
        items = load_results_file(args.input)
        all_items.extend(items)
        per_file[os.path.basename(args.input)] = score_results(items)
    elif args.input_dir:
        paths = sorted(glob.glob(os.path.join(args.input_dir, "results_conv*.json")))
        if not paths:
            raise SystemExit(f"No results_conv*.json files in {args.input_dir}")
        for p in paths:
            items = load_results_file(p)
            all_items.extend(items)
            per_file[os.path.basename(p)] = score_results(items)
    else:
        raise SystemExit("Pass --input or --input_dir")

    overall = score_results(all_items)
    # Pretty per-file summary (drop the verbose `items` arrays)
    per_file_summary = {
        name: {k: v for k, v in s.items() if k != "items"} for name, s in per_file.items()
    }

    out = {
        "per_file": per_file_summary,
        "aggregate": {k: v for k, v in overall.items() if k != "items"},
        "scored_items": overall["items"],
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)

    print(f"Wrote scores -> {args.output}\n")
    print("Per-category (aggregate over all files):")
    for cat, s in overall["by_category"].items():
        print(f"  cat={cat:>8}  n={s['count']:>4}  F1={s['f1']:.4f}  BLEU-1={s['bleu1']:.4f}")
    print()
    print(f"Overall  n={overall['n']}  F1={overall['overall']['f1']:.4f}  "
          f"BLEU-1={overall['overall']['bleu1']:.4f}")


if __name__ == "__main__":
    main()
