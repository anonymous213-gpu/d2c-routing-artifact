"""
Dimension-level oracle analysis for HH/HA/AH/AA predictions.

Given an evaluation prediction CSV, this script asks how much four-way accuracy
would improve if either the content-origin dimension or the expression-origin
dimension were corrected by an oracle. This is a diagnostic for disentangled
text-origin detection; it does not change the model's official scores.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


LABELS = ["HH", "HA", "AH", "AA"]


def dims(label: str) -> tuple[int, int]:
    """Return content_ai, expression_ai."""
    return int(label in {"AH", "AA"}), int(label in {"HA", "AA"})


def label_from_dims(content_ai: int, expression_ai: int) -> str:
    if content_ai == 0 and expression_ai == 0:
        return "HH"
    if content_ai == 0 and expression_ai == 1:
        return "HA"
    if content_ai == 1 and expression_ai == 0:
        return "AH"
    return "AA"


def metrics(gold: list[str], pred: list[str]) -> dict:
    gold_ids = [LABELS.index(label) for label in gold]
    pred_ids = [LABELS.index(label) for label in pred]
    return {
        "accuracy": sum(g == p for g, p in zip(gold, pred)) / max(1, len(gold)),
        "macro_f1": f1_score(gold_ids, pred_ids, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(gold_ids, pred_ids),
        "confusion_matrix": confusion_matrix(gold_ids, pred_ids, labels=[0, 1, 2, 3]).tolist(),
    }


def analyze(predictions_csv: Path) -> dict:
    with open(predictions_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    gold = [row["gold_4way"] for row in rows]
    pred = [row["pred_4way"] for row in rows]
    oracle_content = []
    oracle_expression = []
    dimension_errors = Counter()
    cell_errors = Counter()

    for g, p in zip(gold, pred):
        gold_content, gold_expression = dims(g)
        pred_content, pred_expression = dims(p)
        content_wrong = gold_content != pred_content
        expression_wrong = gold_expression != pred_expression
        if content_wrong and expression_wrong:
            dimension_errors["both_wrong"] += 1
        elif content_wrong:
            dimension_errors["content_wrong_only"] += 1
        elif expression_wrong:
            dimension_errors["expression_wrong_only"] += 1
        else:
            dimension_errors["both_right"] += 1
        if g != p:
            cell_errors[f"{g}->{p}"] += 1

        oracle_content.append(label_from_dims(gold_content, pred_expression))
        oracle_expression.append(label_from_dims(pred_content, gold_expression))

    return {
        "input": str(predictions_csv),
        "num_samples": len(rows),
        "baseline": metrics(gold, pred),
        "oracle_content": {
            "description": "Use gold content-origin dimension plus predicted expression-origin dimension.",
            **metrics(gold, oracle_content),
        },
        "oracle_expression": {
            "description": "Use predicted content-origin dimension plus gold expression-origin dimension.",
            **metrics(gold, oracle_expression),
        },
        "dimension_error_counts": dict(dimension_errors),
        "top_cell_errors": dict(cell_errors.most_common(20)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_csv", required=True)
    parser.add_argument("--output_json", default=None)
    args = parser.parse_args()

    result = analyze(Path(args.predictions_csv))
    output_json = Path(args.output_json) if args.output_json else Path(args.predictions_csv).with_name(
        "dimension_oracle.json"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Samples: {result['num_samples']}")
    for key in ["baseline", "oracle_content", "oracle_expression"]:
        item = result[key]
        print(
            f"{key}: acc={item['accuracy']:.4f} "
            f"macro_f1={item['macro_f1']:.4f} "
            f"bal_acc={item['balanced_accuracy']:.4f}"
        )
    print(f"dimension errors: {result['dimension_error_counts']}")
    print(f"saved: {output_json}")


if __name__ == "__main__":
    main()
