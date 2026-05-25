"""Run local scalar detector baselines on the HART-RC split.

The script evaluates training-free scalar detectors under the same local
HART-RC label collapses used by the rest of this repository:

  L1: HA/AH/AA vs HH
  L2: AH/AA vs HH/HA
  L3: AA vs HH/HA/AH

It calibrates a max-F1 threshold on the dev split for each official task, then
reports AUROC, F1, and TPR@5%FPR on the test split. Per-sample scalar scores are
saved so downstream paper tables can be rebuilt without re-running LMs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score, roc_curve
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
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


@dataclass(frozen=True)
class DetectorSpec:
    detector: str
    model_label: str
    score_column: str
    score_direction: str
    true_local_rerun: bool
    limitation: str | None = None


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def load_split(path: Path, limit: int | None = None) -> SplitData:
    rows: list[dict[str, str]] = []
    labels: list[int] = []
    texts: list[str] = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"id", "text", "label"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise KeyError(f"{path} missing columns: {sorted(missing)}")
        for idx, row in enumerate(reader):
            if limit is not None and idx >= limit:
                break
            label = row["label"].strip().upper()
            if label not in LABEL_TO_ID:
                raise ValueError(f"Unexpected label {label!r} in {path}")
            rows.append(row)
            labels.append(LABEL_TO_ID[label])
            texts.append(row["text"])
    return SplitData(rows=rows, labels=np.asarray(labels, dtype=np.int64), texts=texts)


def labels_for_task(raw_labels: np.ndarray, task: str) -> np.ndarray:
    positives = set(TASK_DEFS[task]["positive_types"])
    return np.asarray([1 if int(label) in positives else 0 for label in raw_labels], dtype=np.int64)


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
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


def official_metrics(
    dev_labels: np.ndarray,
    dev_scores: np.ndarray,
    test_labels: np.ndarray,
    test_scores: np.ndarray,
) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    for task, info in TASK_DEFS.items():
        y_dev = labels_for_task(dev_labels, task)
        y_test = labels_for_task(test_labels, task)
        threshold, dev_f1 = best_f1_threshold(y_dev, dev_scores)
        pred = (test_scores >= threshold).astype(np.int64)
        metrics[task] = {
            "name": info["name"],
            "positive_types": [LABELS[i] for i in info["positive_types"]],
            "negative_types": [LABELS[i] for i in range(4) if i not in info["positive_types"]],
            "threshold_source": "dev max-F1 threshold",
            "threshold": threshold,
            "dev_f1_at_threshold": dev_f1,
            "auroc": float(roc_auc_score(y_test, test_scores)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "tpr_at_5pct_fpr": tpr_at_fpr(y_test, test_scores, 0.05),
            "positive_count": int(y_test.sum()),
            "negative_count": int(len(y_test) - int(y_test.sum())),
        }
    return metrics


def model_dtype(dtype_name: str) -> torch.dtype | str:
    mapping: dict[str, torch.dtype | str] = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return mapping[dtype_name]


def load_causal_lm(model_name: str, device: str, torch_dtype: str) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=model_dtype(torch_dtype))
    model.to(device)
    model.eval()
    return tokenizer, model


def specdetect_score_from_log_likelihood(seq: np.ndarray) -> float:
    if seq.size < 2:
        return 0.0
    centered = seq.astype(np.float64) - float(np.mean(seq))
    n_tokens = centered.shape[0]
    fft_values = np.fft.fft(centered)
    power_half = ((np.abs(fft_values) / n_tokens) ** 2)[: int(n_tokens / 2)]
    return -float(np.sum(power_half))


def score_specdetect(
    data: SplitData,
    split_name: str,
    model_name: str,
    args: argparse.Namespace,
) -> np.ndarray:
    model_safe = sanitize_name(model_name)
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
            raise ValueError(f"Cache count mismatch for {cache_path}: {len(scores)} vs {len(data.texts)}")
        print(f"Loaded cached SpecDetect {split_name}: {cache_path}")
        return np.asarray(scores, dtype=np.float64)

    tokenizer, model = load_causal_lm(model_name, args.device, args.torch_dtype)
    scores: list[float] = []
    iterator: Any = range(0, len(data.texts), args.batch_size)
    if tqdm is not None:
        iterator = tqdm(iterator, desc=f"SpecDetect {model_name} {split_name}")

    for start in iterator:
        batch_texts = data.texts[start : start + args.batch_size]
        encoded = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_token_type_ids=False,
        )
        encoded = {k: v.to(args.device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits[:, :-1, :]
            labels = encoded["input_ids"][:, 1:]
            mask = encoded["attention_mask"][:, 1:].bool()
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            token_ll = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        for row_idx in range(token_ll.shape[0]):
            valid = token_ll[row_idx][mask[row_idx]].detach().cpu().numpy()
            scores.append(specdetect_score_from_log_likelihood(valid))

    scores_arr = np.asarray(scores, dtype=np.float64)
    with open(cache_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row_idx", "id", "label", "specdetect_score"])
        writer.writeheader()
        for idx, (row, score) in enumerate(zip(data.rows, scores_arr)):
            writer.writerow({"row_idx": idx, "id": row["id"], "label": row["label"], "specdetect_score": f"{score:.12g}"})
    print(f"Saved SpecDetect {split_name}: {cache_path}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scores_arr


def fastdetectgpt_score(logits_ref: torch.Tensor, logits_score: torch.Tensor, labels: torch.Tensor) -> float:
    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]
        labels = torch.clamp(labels, max=vocab_size - 1)
    labels = labels.unsqueeze(-1) if labels.ndim == logits_score.ndim - 1 else labels
    lprobs_score = torch.log_softmax(logits_score.float(), dim=-1)
    probs_ref = torch.softmax(logits_ref.float(), dim=-1)
    log_likelihood = lprobs_score.gather(dim=-1, index=labels).squeeze(-1)
    mean_ref = (probs_ref * lprobs_score).sum(dim=-1)
    var_ref = (probs_ref * torch.square(lprobs_score)).sum(dim=-1) - torch.square(mean_ref)
    discrepancy = (log_likelihood.sum(dim=-1) - mean_ref.sum(dim=-1)) / torch.clamp(
        var_ref.sum(dim=-1).sqrt(),
        min=1e-12,
    )
    return float(discrepancy.mean().detach().cpu().item())


def score_fastdetectgpt(
    data: SplitData,
    split_name: str,
    model_name: str,
    args: argparse.Namespace,
) -> np.ndarray:
    model_safe = sanitize_name(model_name)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{split_name}_{model_safe}_max{args.max_length}"
    if args.limit is not None:
        suffix += f"_limit{args.limit}"
    cache_path = cache_dir / f"fastdetectgpt_scores_{suffix}.csv"
    if cache_path.exists() and not args.overwrite_scores:
        scores: list[float] = []
        with open(cache_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                scores.append(float(row["fastdetectgpt_score"]))
        if len(scores) != len(data.texts):
            raise ValueError(f"Cache count mismatch for {cache_path}: {len(scores)} vs {len(data.texts)}")
        print(f"Loaded cached Fast-DetectGPT {split_name}: {cache_path}")
        return np.asarray(scores, dtype=np.float64)

    tokenizer, model = load_causal_lm(model_name, args.device, args.torch_dtype)
    scores: list[float] = []
    iterator: Any = enumerate(data.texts)
    if tqdm is not None:
        iterator = tqdm(iterator, total=len(data.texts), desc=f"Fast-DetectGPT {model_name} {split_name}")

    for _, text in iterator:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_length,
            return_token_type_ids=False,
        )
        encoded = {k: v.to(args.device) for k, v in encoded.items()}
        if encoded["input_ids"].shape[1] < 2:
            scores.append(0.0)
            continue
        with torch.no_grad():
            logits = model(**encoded).logits[:, :-1, :]
            labels = encoded["input_ids"][:, 1:]
            scores.append(fastdetectgpt_score(logits, logits, labels))

    scores_arr = np.asarray(scores, dtype=np.float64)
    with open(cache_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row_idx", "id", "label", "fastdetectgpt_score"])
        writer.writeheader()
        for idx, (row, score) in enumerate(zip(data.rows, scores_arr)):
            writer.writerow({"row_idx": idx, "id": row["id"], "label": row["label"], "fastdetectgpt_score": f"{score:.12g}"})
    print(f"Saved Fast-DetectGPT {split_name}: {cache_path}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scores_arr


def binoculars_perplexity(encoding: dict[str, torch.Tensor], logits: torch.Tensor) -> torch.Tensor:
    shifted_logits = logits[..., :-1, :].contiguous()
    shifted_labels = encoding["input_ids"][..., 1:].contiguous()
    shifted_attention_mask = encoding["attention_mask"][..., 1:].contiguous()
    ce = F.cross_entropy(shifted_logits.transpose(1, 2).float(), shifted_labels, reduction="none")
    return (ce * shifted_attention_mask).sum(1) / torch.clamp(shifted_attention_mask.sum(1), min=1)


def binoculars_entropy(
    observer_logits: torch.Tensor,
    performer_logits: torch.Tensor,
    encoding: dict[str, torch.Tensor],
    pad_token_id: int,
) -> torch.Tensor:
    vocab_size = min(observer_logits.shape[-1], performer_logits.shape[-1])
    observer_logits = observer_logits[..., :vocab_size].float()
    performer_logits = performer_logits[..., :vocab_size].float()
    total_tokens = performer_logits.shape[-2]
    p_proba = F.softmax(observer_logits, dim=-1).view(-1, vocab_size)
    q_scores = performer_logits.view(-1, vocab_size)
    ce = F.cross_entropy(q_scores, p_proba, reduction="none").view(-1, total_tokens)
    padding_mask = (encoding["input_ids"] != pad_token_id).type_as(ce)
    return (ce * padding_mask).sum(1) / torch.clamp(padding_mask.sum(1), min=1)


def score_binoculars(
    data: SplitData,
    split_name: str,
    observer_model_name: str,
    performer_model_name: str,
    args: argparse.Namespace,
) -> np.ndarray:
    observer_safe = sanitize_name(observer_model_name)
    performer_safe = sanitize_name(performer_model_name)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{split_name}_{observer_safe}_observer_{performer_safe}_performer_max{args.max_length}"
    if args.limit is not None:
        suffix += f"_limit{args.limit}"
    cache_path = cache_dir / f"binoculars_scores_{suffix}.csv"
    if cache_path.exists() and not args.overwrite_scores:
        scores: list[float] = []
        with open(cache_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                scores.append(float(row["binoculars_ai_score"]))
        if len(scores) != len(data.texts):
            raise ValueError(f"Cache count mismatch for {cache_path}: {len(scores)} vs {len(data.texts)}")
        print(f"Loaded cached Binoculars {split_name}: {cache_path}")
        return np.asarray(scores, dtype=np.float64)

    observer_tokenizer, observer_model = load_causal_lm(observer_model_name, args.device, args.torch_dtype)
    performer_tokenizer, performer_model = load_causal_lm(performer_model_name, args.device, args.torch_dtype)
    if observer_tokenizer.get_vocab() != performer_tokenizer.get_vocab():
        raise ValueError(
            f"Binoculars requires identical tokenizers: {observer_model_name} vs {performer_model_name}"
        )

    scores: list[float] = []
    iterator: Any = enumerate(data.texts)
    if tqdm is not None:
        iterator = tqdm(iterator, total=len(data.texts), desc=f"Binoculars {split_name}")

    for _, text in iterator:
        encoded = observer_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_length,
            return_token_type_ids=False,
        )
        encoded = {k: v.to(args.device) for k, v in encoded.items()}
        if encoded["input_ids"].shape[1] < 2:
            scores.append(0.0)
            continue
        with torch.no_grad():
            observer_logits = observer_model(**encoded).logits
            performer_logits = performer_model(**encoded).logits
            ppl = binoculars_perplexity(encoded, performer_logits)
            cross_ppl = binoculars_entropy(observer_logits, performer_logits, encoded, observer_tokenizer.pad_token_id)
            raw_score = ppl / torch.clamp(cross_ppl, min=1e-12)
            # The official Binoculars implementation treats lower raw ratios as
            # more machine-like; use -ratio as the shared positive AI score.
            scores.append(float((-raw_score).detach().cpu().item()))

    scores_arr = np.asarray(scores, dtype=np.float64)
    with open(cache_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row_idx", "id", "label", "binoculars_ai_score"])
        writer.writeheader()
        for idx, (row, score) in enumerate(zip(data.rows, scores_arr)):
            writer.writerow({"row_idx": idx, "id": row["id"], "label": row["label"], "binoculars_ai_score": f"{score:.12g}"})
    print(f"Saved Binoculars {split_name}: {cache_path}")
    del observer_model
    del performer_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scores_arr


def save_per_sample(
    path: Path,
    data: SplitData,
    scores: np.ndarray,
    metrics: dict[str, dict[str, Any]],
    score_column: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "row_idx",
        "id",
        "domain",
        "source_split",
        "gold_4way",
        score_column,
        "gold_l1",
        "gold_l2",
        "gold_l3",
        "pred_l1",
        "pred_l2",
        "pred_l3",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        task_gold = {task: labels_for_task(data.labels, task) for task in TASK_DEFS}
        task_pred = {
            task: (scores >= float(metrics[task]["threshold"])).astype(np.int64)
            for task in TASK_DEFS
        }
        for idx, (row, score) in enumerate(zip(data.rows, scores)):
            writer.writerow(
                {
                    "row_idx": idx,
                    "id": row["id"],
                    "domain": row.get("domain", ""),
                    "source_split": row.get("source_split", ""),
                    "gold_4way": row["label"],
                    score_column: f"{float(score):.12g}",
                    "gold_l1": int(task_gold["l1"][idx]),
                    "gold_l2": int(task_gold["l2"][idx]),
                    "gold_l3": int(task_gold["l3"][idx]),
                    "pred_l1": int(task_pred["l1"][idx]),
                    "pred_l2": int(task_pred["l2"][idx]),
                    "pred_l3": int(task_pred["l3"][idx]),
                }
            )


def score_detector(
    detector_name: str,
    dev: SplitData,
    test: SplitData,
    args: argparse.Namespace,
) -> tuple[DetectorSpec, np.ndarray, np.ndarray]:
    detector = detector_name.lower()
    if detector.startswith("specdetect"):
        parts = detector_name.split(":", 1)
        model = parts[1] if len(parts) == 2 else args.specdetect_model
        dev_scores = score_specdetect(dev, "dev", model, args)
        test_scores = score_specdetect(test, "test", model, args)
        spec = DetectorSpec(
            detector=f"SpecDetect ({model})",
            model_label=model,
            score_column="ai_score",
            score_direction="SpecDetect -FFT energy; higher = more AI-like",
            true_local_rerun=True,
        )
        return spec, dev_scores, test_scores
    if detector.startswith("fastdetectgpt"):
        parts = detector_name.split(":", 1)
        model = parts[1] if len(parts) == 2 else args.fastdetect_model
        dev_scores = score_fastdetectgpt(dev, "dev", model, args)
        test_scores = score_fastdetectgpt(test, "test", model, args)
        spec = DetectorSpec(
            detector=f"Fast-DetectGPT analytic ({model})",
            model_label=f"scoring/reference={model}",
            score_column="ai_score",
            score_direction="sampling discrepancy analytic; higher = more AI-like",
            true_local_rerun=True,
            limitation="Uses the same local proxy LM as scoring and reference model.",
        )
        return spec, dev_scores, test_scores
    if detector.startswith("binoculars"):
        parts = detector_name.split(":", 1)
        if len(parts) == 2:
            model_parts = parts[1].split(",", 1)
            if len(model_parts) != 2:
                raise ValueError("Binoculars detector format must be binoculars:observer,performer")
            observer, performer = model_parts
        else:
            observer, performer = args.binoculars_observer, args.binoculars_performer
        dev_scores = score_binoculars(dev, "dev", observer, performer, args)
        test_scores = score_binoculars(test, "test", observer, performer, args)
        spec = DetectorSpec(
            detector=f"Binoculars proxy ({observer}/{performer})",
            model_label=f"observer={observer}; performer={performer}",
            score_column="ai_score",
            score_direction="-Binoculars ratio; higher = more AI-like",
            true_local_rerun=True,
            limitation=(
                "Proxy local rerun because the official Falcon-7B/Falcon-7B-Instruct "
                "pair was not used here."
            ),
        )
        return spec, dev_scores, test_scores
    raise ValueError(f"Unknown detector: {detector_name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/hart_race")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument(
        "--detectors",
        nargs="+",
        default=["specdetect:gpt2", "specdetect:gpt2-xl"],
        help=(
            "Detector specs. Examples: specdetect:gpt2-xl, "
            "fastdetectgpt:gpt2-xl, binoculars:gpt2-xl,gpt2"
        ),
    )
    parser.add_argument("--specdetect_model", type=str, default="gpt2-xl")
    parser.add_argument("--fastdetect_model", type=str, default="gpt2-xl")
    parser.add_argument("--binoculars_observer", type=str, default="gpt2-xl")
    parser.add_argument("--binoculars_performer", type=str, default="gpt2")
    parser.add_argument("--output_csv", type=str, default="outputs/analysis/hart_rc_official_external_baselines.csv")
    parser.add_argument("--output_json", type=str, default="outputs/analysis/hart_rc_official_external_baselines.json")
    parser.add_argument("--score_dir", type=str, default="outputs/baselines")
    parser.add_argument("--cache_dir", type=str, default="outputs/analysis/specdetect_cache")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch_dtype", type=str, default="float16")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite_scores", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    dev = load_split(data_dir / "dev.tsv", limit=args.limit)
    test = load_split(data_dir / f"{args.split}.tsv", limit=args.limit)
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    command_line = " ".join([sys.executable, *sys.argv])

    label_mapping = {
        "four_way": {"HH": 0, "HA": 1, "AH": 2, "AA": 3},
        "l1_positive": ["HA", "AH", "AA"],
        "l1_negative": ["HH"],
        "l2_positive": ["AH", "AA"],
        "l2_negative": ["HH", "HA"],
        "l3_positive": ["AA"],
        "l3_negative": ["HH", "HA", "AH"],
    }

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    csv_rows: list[dict[str, Any]] = []
    score_dir = Path(args.score_dir)

    for detector_name in args.detectors:
        try:
            spec, dev_scores, test_scores = score_detector(detector_name, dev, test, args)
            metrics = official_metrics(dev.labels, dev_scores, test.labels, test_scores)
            detector_safe = sanitize_name(spec.detector)
            per_sample_path = score_dir / f"hart_rc_{detector_safe}_{args.split}_scores.csv"
            save_per_sample(per_sample_path, test, test_scores, metrics, spec.score_column)

            item = {
                "detector": spec.detector,
                "proxy_lm_or_model": spec.model_label,
                "split": args.split,
                "data_dir": str(data_dir),
                "label_mapping": label_mapping,
                "score_direction": spec.score_direction,
                "metrics": metrics,
                "command_line": command_line,
                "date": date,
                "true_local_rerun": spec.true_local_rerun,
                "per_sample_scores": str(per_sample_path),
                "limitation": spec.limitation,
            }
            results.append(item)

            for task, values in metrics.items():
                csv_rows.append(
                    {
                        "detector": spec.detector,
                        "proxy_lm_or_model": spec.model_label,
                        "split": args.split,
                        "data_dir": str(data_dir),
                        "task": task,
                        "task_name": values["name"],
                        "positive": "+".join(values["positive_types"]),
                        "negative": "+".join(values["negative_types"]),
                        "label_mapping_json": json.dumps(label_mapping, ensure_ascii=False, sort_keys=True),
                        "auroc": values["auroc"],
                        "f1": values["f1"],
                        "tpr_at_5pct_fpr": values["tpr_at_5pct_fpr"],
                        "positive_count": values["positive_count"],
                        "negative_count": values["negative_count"],
                        "threshold": values["threshold"],
                        "threshold_source": values["threshold_source"],
                        "score_direction": spec.score_direction,
                        "true_local_rerun": spec.true_local_rerun,
                        "per_sample_scores": str(per_sample_path),
                        "command_line": command_line,
                        "date": date,
                        "limitation": spec.limitation or "",
                    }
                )
            print(f"\n{spec.detector}")
            for task, values in metrics.items():
                print(
                    f"  {task.upper()}: AUROC={values['auroc']:.4f} "
                    f"F1={values['f1']:.4f} TPR@5={values['tpr_at_5pct_fpr']:.4f}"
                )
        except Exception as exc:  # keep partial results
            print(f"FAILED {detector_name}: {exc}", file=sys.stderr)
            failures.append({"detector": detector_name, "reason": repr(exc)})

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    if csv_rows:
        with open(output_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "date": date,
                "data_dir": str(data_dir),
                "split": args.split,
                "label_mapping": label_mapping,
                "command_line": command_line,
                "results": results,
                "failures": failures,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nSaved CSV: {output_csv}")
    print(f"Saved JSON: {output_json}")
    if failures:
        print(f"Failures: {failures}")


if __name__ == "__main__":
    main()
