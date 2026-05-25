"""Evaluate SpecDetect on HART four-way labels and official L1/L2/L3 tasks.

This script implements the core SpecDetect score from the official repository:
centered token log-likelihood sequence -> FFT half-spectrum energy -> -energy.

SpecDetect is a single scalar detector. For the official HART binary tasks we
use that scalar directly. For HH/HA/AH/AA we report a diagnostic 1D
dev-calibrated Gaussian classifier, because the original method has no native
four-way output.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional
    tqdm = None


LABELS = ["HH", "HA", "AH", "AA"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
TASK_DEFS = {
    "l1": {"name": "Level-1", "positive_types": [1, 2, 3]},
    "l2": {"name": "Level-2", "positive_types": [2, 3]},
    "l3": {"name": "Level-3", "positive_types": [3]},
}


@dataclass
class SplitData:
    rows: list[dict[str, str]]
    labels: np.ndarray
    texts: list[str]


def load_split(path: Path, limit: int | None = None) -> SplitData:
    rows: list[dict[str, str]] = []
    labels: list[int] = []
    texts: list[str] = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"text", "label"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise KeyError(f"{path} missing required columns: {sorted(missing)}")
        for idx, row in enumerate(reader):
            if limit is not None and idx >= limit:
                break
            label = row["label"].strip().upper()
            if label not in LABEL_TO_ID:
                raise ValueError(f"Unexpected HART label {label!r} in {path}")
            rows.append(row)
            labels.append(LABEL_TO_ID[label])
            texts.append(row["text"])
    return SplitData(rows=rows, labels=np.asarray(labels, dtype=np.int64), texts=texts)


def sanitize_model_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def specdetect_score_from_log_likelihood(seq: np.ndarray) -> float:
    """Return the official SpecDetect direction: larger means more AI-like."""
    if seq.size < 2:
        return 0.0
    centered = seq.astype(np.float64) - float(np.mean(seq))
    n_tokens = centered.shape[0]
    fft_values = np.fft.fft(centered)
    power_half = ((np.abs(fft_values) / n_tokens) ** 2)[: int(n_tokens / 2)]
    energy_total = float(np.sum(power_half))
    return -energy_total


def score_texts(
    texts: list[str],
    model_name: str,
    batch_size: int,
    max_length: int,
    device: str,
    torch_dtype: str,
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[torch_dtype]
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()

    scores: list[float] = []
    iterator = range(0, len(texts), batch_size)
    if tqdm is not None:
        iterator = tqdm(iterator, desc=f"SpecDetect scoring ({model_name})")

    for start in iterator:
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits[:, :-1, :]
            labels = encoded["input_ids"][:, 1:]
            mask = encoded["attention_mask"][:, 1:].bool()
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            token_ll = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

        for row_idx in range(token_ll.shape[0]):
            valid = token_ll[row_idx][mask[row_idx]].detach().cpu().numpy()
            scores.append(specdetect_score_from_log_likelihood(valid))

    return np.asarray(scores, dtype=np.float64)


def load_or_score_split(
    split_name: str,
    data: SplitData,
    args: argparse.Namespace,
    model_safe: str,
) -> np.ndarray:
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{split_name}_{model_safe}_max{args.max_length}"
    if args.limit is not None:
        suffix += f"_limit{args.limit}"
    cache_path = cache_dir / f"specdetect_scores_{suffix}.csv"
    if cache_path.exists() and not args.overwrite_scores:
        scores: list[float] = []
        with open(cache_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                scores.append(float(row["specdetect_score"]))
        if len(scores) != len(data.texts):
            raise ValueError(
                f"Cached score count mismatch for {cache_path}: "
                f"{len(scores)} vs {len(data.texts)}"
            )
        print(f"Loaded cached {split_name} scores: {cache_path}")
        return np.asarray(scores, dtype=np.float64)

    scores = score_texts(
        data.texts,
        model_name=args.model_name,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
        torch_dtype=args.torch_dtype,
    )
    with open(cache_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row_idx", "id", "label", "specdetect_score"])
        writer.writeheader()
        for idx, (row, score) in enumerate(zip(data.rows, scores)):
            writer.writerow(
                {
                    "row_idx": idx,
                    "id": row.get("id", idx),
                    "label": row["label"],
                    "specdetect_score": f"{score:.12g}",
                }
            )
    print(f"Saved {split_name} scores: {cache_path}")
    return scores


def labels_for_task(raw_labels: np.ndarray, task: str) -> np.ndarray:
    positives = set(TASK_DEFS[task]["positive_types"])
    return np.asarray([1 if int(label) in positives else 0 for label in raw_labels], dtype=np.int64)


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = np.where(fpr <= max_fpr)[0]
    if len(ok) == 0:
        return 0.0
    return float(tpr[ok].max())


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return 0.0, 0.0
    f1_values = (2 * precision[:-1] * recall[:-1]) / np.maximum(
        precision[:-1] + recall[:-1],
        1e-12,
    )
    best_idx = int(np.nanargmax(f1_values))
    return float(thresholds[best_idx]), float(f1_values[best_idx])


def binary_task_metrics(
    dev_labels: np.ndarray,
    dev_scores: np.ndarray,
    test_labels: np.ndarray,
    test_scores: np.ndarray,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for task, info in TASK_DEFS.items():
        y_dev = labels_for_task(dev_labels, task)
        y_test = labels_for_task(test_labels, task)
        threshold, dev_f1 = best_f1_threshold(y_dev, dev_scores)
        pred = (test_scores >= threshold).astype(np.int64)
        results[task] = {
            "name": info["name"],
            "score": "SpecDetect scalar (-FFT energy), higher means more AI-like",
            "threshold_source": "dev max-F1 threshold",
            "threshold": threshold,
            "dev_f1_at_threshold": dev_f1,
            "auroc": float(roc_auc_score(y_test, test_scores)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "tpr_at_5pct_fpr": tpr_at_fpr(y_test, test_scores, 0.05),
            "positive_count": int(y_test.sum()),
            "negative_count": int(len(y_test) - int(y_test.sum())),
        }
    return results


def fit_gaussian_1d(scores: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    means = np.zeros(4, dtype=np.float64)
    stds = np.zeros(4, dtype=np.float64)
    for class_id in range(4):
        class_scores = scores[labels == class_id]
        if class_scores.size == 0:
            raise ValueError(f"No dev examples for class {LABELS[class_id]}")
        means[class_id] = float(np.mean(class_scores))
        std = float(np.std(class_scores))
        stds[class_id] = max(std, 1e-6)
    return {"means": means, "stds": stds}


def gaussian_probs(scores: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    means = params["means"][None, :]
    stds = params["stds"][None, :]
    x = scores[:, None]
    logits = -0.5 * ((x - means) / stds) ** 2 - np.log(stds)
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)


def four_way_metrics(raw_labels: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    pred = probs.argmax(axis=1)
    onehot = np.eye(4, dtype=np.int64)[raw_labels]
    per_class_tpr = {
        label: tpr_at_fpr((raw_labels == idx).astype(np.int64), probs[:, idx], 0.01)
        for idx, label in enumerate(LABELS)
    }
    valid_tprs = [value for value in per_class_tpr.values() if value is not None]
    return {
        "calibration": "1D Gaussian class-conditional calibrator fitted on dev SpecDetect scores",
        "macro_auroc_ovr": float(roc_auc_score(onehot, probs, average="macro", multi_class="ovr")),
        "macro_f1": float(f1_score(raw_labels, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(raw_labels, pred)),
        "macro_tpr_at_1pct_fpr": float(np.mean(valid_tprs)) if valid_tprs else None,
        "per_class_tpr_at_1pct_fpr": per_class_tpr,
        "confusion_matrix": confusion_matrix(raw_labels, pred, labels=[0, 1, 2, 3]).tolist(),
        "per_class": classification_report(
            raw_labels,
            pred,
            labels=[0, 1, 2, 3],
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }


def write_predictions(
    output_path: Path,
    data: SplitData,
    scores: np.ndarray,
    probs: np.ndarray,
    official_tasks: dict[str, Any],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds = {task: metrics["threshold"] for task, metrics in official_tasks.items()}
    fields = [
        "row_idx",
        "id",
        "domain",
        "source_split",
        "gold_4way",
        "pred_4way",
        "specdetect_score",
        "prob_HH",
        "prob_HA",
        "prob_AH",
        "prob_AA",
        "pred_l1",
        "pred_l2",
        "pred_l3",
    ]
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx, (row, score, prob) in enumerate(zip(data.rows, scores, probs)):
            pred_id = int(np.argmax(prob))
            writer.writerow(
                {
                    "row_idx": idx,
                    "id": row.get("id", idx),
                    "domain": row.get("domain", ""),
                    "source_split": row.get("source_split", ""),
                    "gold_4way": row["label"],
                    "pred_4way": LABELS[pred_id],
                    "specdetect_score": f"{score:.12g}",
                    "prob_HH": f"{prob[0]:.12g}",
                    "prob_HA": f"{prob[1]:.12g}",
                    "prob_AH": f"{prob[2]:.12g}",
                    "prob_AA": f"{prob[3]:.12g}",
                    "pred_l1": int(score >= thresholds["l1"]),
                    "pred_l2": int(score >= thresholds["l2"]),
                    "pred_l3": int(score >= thresholds["l3"]),
                }
            )


def write_tasks_csv(path: Path, official_tasks: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "task",
        "auroc",
        "f1",
        "tpr_at_5pct_fpr",
        "positive_count",
        "negative_count",
        "threshold",
        "threshold_source",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for task, metrics in official_tasks.items():
            row = {field: metrics.get(field) for field in fields}
            row["task"] = task
            writer.writerow(row)


def append_experiment_log(path: Path, results: dict[str, Any], output_prefix: Path) -> None:
    four = results["four_way"]
    tasks = results["official_tasks"]
    lines = [
        "",
        "### SpecDetect HART reproduction",
        "",
        f"- Data: `{results['data_dir']}` RACE-compatible dev/test.",
        f"- Method: SpecDetect scalar using `{results['model_name']}`; score is centered token log-likelihood FFT half-spectrum `-energy`.",
        "- Four-way note: SpecDetect is scalar, so HH/HA/AH/AA is a 1D dev-calibrated diagnostic, not a native four-way model.",
        f"- Output prefix: `{output_prefix.as_posix()}`.",
        (
            f"- Four-way diagnostic: Macro AUROC {four['macro_auroc_ovr']:.4f}, "
            f"Avg TPR@1%FPR {four['macro_tpr_at_1pct_fpr']:.4f}, "
            f"Macro-F1 {four['macro_f1']:.4f}, Balanced Acc {four['balanced_accuracy']:.4f}."
        ),
        (
            "- Official tasks: "
            f"L1 AUROC {tasks['l1']['auroc']:.4f} / F1 {tasks['l1']['f1']:.4f} / TPR@5 {tasks['l1']['tpr_at_5pct_fpr']:.4f}; "
            f"L2 AUROC {tasks['l2']['auroc']:.4f} / F1 {tasks['l2']['f1']:.4f} / TPR@5 {tasks['l2']['tpr_at_5pct_fpr']:.4f}; "
            f"L3 AUROC {tasks['l3']['auroc']:.4f} / F1 {tasks['l3']['f1']:.4f} / TPR@5 {tasks['l3']['tpr_at_5pct_fpr']:.4f}."
        ),
    ]
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/hart_race")
    parser.add_argument("--model_name", default="gpt2")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--torch_dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    parser.add_argument("--cache_dir", default="outputs/analysis/specdetect_cache")
    parser.add_argument("--output_prefix", default=None)
    parser.add_argument("--log_path", default="docs/EXPERIMENT_LOG.md")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite_scores", action="store_true")
    parser.add_argument("--no_log", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    dev = load_split(data_dir / "dev.tsv", args.limit)
    test = load_split(data_dir / "test.tsv", args.limit)
    model_safe = sanitize_model_name(args.model_name)
    output_prefix = (
        Path(args.output_prefix)
        if args.output_prefix is not None
        else Path("outputs/analysis") / f"specdetect_hart_race_{model_safe}"
    )

    dev_scores = load_or_score_split("dev", dev, args, model_safe)
    test_scores = load_or_score_split("test", test, args, model_safe)

    official = binary_task_metrics(dev.labels, dev_scores, test.labels, test_scores)
    calibrator = fit_gaussian_1d(dev_scores, dev.labels)
    test_probs = gaussian_probs(test_scores, calibrator)
    four = four_way_metrics(test.labels, test_probs)

    results = {
        "method": "SpecDetect",
        "source": {
            "paper": "SpecDetect: Simple, Fast, and Training-Free Detection of LLM-Generated Text via Spectral Analysis",
            "official_repo": "redacted_for_anonymous_release",
        },
        "data_dir": str(data_dir),
        "model_name": args.model_name,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "device": args.device,
        "torch_dtype": args.torch_dtype,
        "score_direction": "higher SpecDetect score = more AI-like",
        "official_score": "-sum((abs(fft(centered token log-likelihood))/N)^2 over half spectrum)",
        "four_way_adaptation": four["calibration"],
        "dev_class_score_means": {
            label: float(calibrator["means"][idx]) for idx, label in enumerate(LABELS)
        },
        "dev_class_score_stds": {
            label: float(calibrator["stds"][idx]) for idx, label in enumerate(LABELS)
        },
        "official_tasks": official,
        "four_way": four,
    }

    json_path = output_prefix.with_suffix(".json")
    tasks_csv_path = Path(f"{output_prefix}_tasks.csv")
    predictions_path = Path(f"{output_prefix}_predictions.csv")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    write_tasks_csv(tasks_csv_path, official)
    write_predictions(predictions_path, test, test_scores, test_probs, official)
    if not args.no_log:
        append_experiment_log(Path(args.log_path), results, output_prefix)

    print("\nSpecDetect HART reproduction")
    print(f"Data: {data_dir}")
    print(f"Model: {args.model_name}")
    print("Official HART tasks")
    for task, metrics in official.items():
        print(
            f"  {task.upper()}: AUROC={metrics['auroc']:.4f}  "
            f"F1={metrics['f1']:.4f}  "
            f"TPR@5%FPR={metrics['tpr_at_5pct_fpr']:.4f}  "
            f"pos={metrics['positive_count']} neg={metrics['negative_count']}"
        )
    print("Four-way diagnostic")
    print(
        f"  Macro AUROC={four['macro_auroc_ovr']:.4f}  "
        f"Macro-F1={four['macro_f1']:.4f}  "
        f"Balanced Acc={four['balanced_accuracy']:.4f}  "
        f"Avg TPR@1%FPR={four['macro_tpr_at_1pct_fpr']:.4f}"
    )
    print(f"  TPR@1%FPR per class: {four['per_class_tpr_at_1pct_fpr']}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved tasks CSV: {tasks_csv_path}")
    print(f"Saved predictions CSV: {predictions_path}")


if __name__ == "__main__":
    main()
