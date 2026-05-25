from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import infer_checkpoint_type
from src.model import TextOnlyClassifier, TwoDimensionalDisentangledFeatureClassifier


LABEL_NAMES = ["HH", "HA", "AH", "AA"]


def load_config(path: Path) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    base = path.parent / "base.yaml"
    if base.exists():
        cfg.update(yaml.safe_load(base.read_text(encoding="utf-8")))
    cfg.update(yaml.safe_load(path.read_text(encoding="utf-8")))
    return cfg


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) else 0.0


def safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    pred = (scores >= threshold).astype(np.int64)
    return {
        "n": int(len(y_true)),
        "positive_count": int(y_true.sum()),
        "negative_count": int(len(y_true) - y_true.sum()),
        "threshold": float(threshold),
        "auroc": safe_auroc(y_true, scores),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "tpr_at_1pct_fpr": tpr_at_fpr(y_true, scores, 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y_true, scores, 0.05),
    }


def multiclass_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_ids: list[int],
    pred_mode: str,
) -> dict[str, Any]:
    if pred_mode == "restricted":
        restricted = probs[:, class_ids]
        y_pred = np.asarray(class_ids, dtype=np.int64)[restricted.argmax(axis=1)]
    elif pred_mode == "open_4way":
        y_pred = probs.argmax(axis=1)
    else:
        raise ValueError(f"unknown pred_mode: {pred_mode}")

    per_class_tpr: dict[str, float | None] = {}
    per_class_auroc: dict[str, float | None] = {}
    for cid in class_ids:
        y_bin = (y_true == cid).astype(np.int64)
        per_class_tpr[LABEL_NAMES[cid]] = tpr_at_fpr(y_bin, probs[:, cid], 0.01)
        per_class_auroc[LABEL_NAMES[cid]] = safe_auroc(y_bin, probs[:, cid])
    tpr_values = [v for v in per_class_tpr.values() if v is not None]
    auroc_values = [v for v in per_class_auroc.values() if v is not None]
    return {
        "n": int(len(y_true)),
        "class_counts": {LABEL_NAMES[cid]: int((y_true == cid).sum()) for cid in class_ids},
        "pred_mode": pred_mode,
        "macro_auroc": float(np.mean(auroc_values)) if auroc_values else None,
        "macro_f1": float(f1_score(y_true, y_pred, labels=class_ids, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "avg_tpr_at_1pct_fpr": float(np.mean(tpr_values)) if tpr_values else None,
        "classwise_tpr_at_1pct_fpr": per_class_tpr,
        "classwise_auroc": per_class_auroc,
    }


@dataclass
class TextRow:
    id: str
    text: str
    source_label: str
    source_label_text: str
    mapped_label: str | None
    mapped_label_id: int | None
    domain: str
    source: str
    metadata: dict[str, Any]


class TextDataset(Dataset):
    def __init__(self, rows: list[TextRow], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        enc = self.tokenizer(
            row.text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "idx": idx,
        }


def read_pan_rows(path: Path, split: str, max_samples: int | None = None) -> list[TextRow]:
    mapping = {
        0: ("HH", 0),
        1: ("HA", 1),
        2: ("AH", 2),
        5: ("AH", 2),
    }
    rows: list[TextRow] = []
    with path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_samples is not None and len(rows) >= max_samples:
                break
            item = json.loads(line)
            text = (item.get("text") or "").strip()
            if not text:
                continue
            label = int(item["label"])
            mapped_label, mapped_id = mapping.get(label, (None, None))
            rows.append(
                TextRow(
                    id=f"pan-{split}-{idx}",
                    text=text,
                    source_label=str(label),
                    source_label_text=str(item.get("label_text", "")),
                    mapped_label=mapped_label,
                    mapped_label_id=mapped_id,
                    domain=str(item.get("source_dataset", "")),
                    source="PAN-CLEF-2025-Subtask2",
                    metadata={
                        "language": item.get("language"),
                        "model": item.get("model"),
                        "split": split,
                    },
                )
            )
    return rows


def read_apt_rows(root: Path, max_samples: int | None = None) -> list[TextRow]:
    rows: list[TextRow] = []
    original = root / "original.csv"
    polished = root / "merged_apt_eval_dataset.csv"
    with original.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if max_samples is not None and len(rows) >= max_samples:
                return rows
            text = (row.get("generation") or "").strip()
            if not text:
                continue
            rows.append(
                TextRow(
                    id=f"apt-original-{row.get('id')}",
                    text=text,
                    source_label="original",
                    source_label_text="original human text",
                    mapped_label="HH",
                    mapped_label_id=0,
                    domain=str(row.get("domain", "")),
                    source="APT-Eval",
                    metadata={k: row.get(k) for k in row if k != "generation"},
                )
            )
    with polished.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if max_samples is not None and len(rows) >= max_samples:
                return rows
            text = (row.get("generation") or "").strip()
            if not text:
                continue
            rows.append(
                TextRow(
                    id=f"apt-polished-{row.get('id')}",
                    text=text,
                    source_label="polished",
                    source_label_text="AI-polished human text",
                    mapped_label="HA",
                    mapped_label_id=1,
                    domain=str(row.get("domain", "")),
                    source="APT-Eval",
                    metadata={k: row.get(k) for k in row if k != "generation"},
                )
            )
    return rows


def read_llm_detectaive_sample_rows(path: Path, max_samples: int | None = None) -> list[TextRow]:
    raw_rows = json.load(open(path, encoding="utf-8"))
    mapping = {
        "human": ("HH", 0),
        "machine-polished": ("HA", 1),
        "machine-humanized": ("AH", 2),
        "llm": ("AA", 3),
    }
    rows: list[TextRow] = []
    for idx, item in enumerate(raw_rows):
        if max_samples is not None and len(rows) >= max_samples:
            break
        if not isinstance(item, list) or len(item) < 2:
            continue
        text = str(item[0]).strip()
        source_label = str(item[1]).strip()
        if not text or source_label not in mapping:
            continue
        mapped_label, mapped_id = mapping[source_label]
        rows.append(
            TextRow(
                id=f"llm-detectaive-sample-{idx}",
                text=text,
                source_label=source_label,
                source_label_text=source_label,
                mapped_label=mapped_label,
                mapped_label_id=mapped_id,
                domain="demo_samples",
                source="LLM-DetectAIve",
                metadata={"source_file": str(path)},
            )
        )
    return rows


def build_model(cfg: dict[str, Any], ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model_type, num_labels = infer_checkpoint_type(state)
    local_files_only = bool(cfg.get("local_files_only", True))
    if model_type in {"text_only_four_way", "single_head"} and num_labels == 4:
        model = TextOnlyClassifier(
            cfg["model_name"],
            num_labels=4,
            local_files_only=local_files_only,
        )
    elif model_type == "stage3_disentangled_feature_two_dimensional":
        model = TwoDimensionalDisentangledFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=0,
            expression_feature_dim=0,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            local_files_only=local_files_only,
        )
    else:
        raise ValueError(
            f"Unsupported zero-shot external model type {model_type}. "
            "Use a text-only or no-external-feature D2C checkpoint."
        )
    model.load_state_dict(state)
    model.to(device).eval()
    return model, model_type


def predict_one_model(
    rows: list[TextRow],
    config_path: Path,
    ckpt_path: Path,
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray | str]:
    cfg = load_config(config_path)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_name"],
        local_files_only=bool(cfg.get("local_files_only", True)),
    )
    dataset = TextDataset(rows, tokenizer, cfg.get("max_length", 512))
    loader = DataLoader(dataset, batch_size=batch_size or cfg.get("batch_size", 8), shuffle=False, num_workers=0)
    model, model_type = build_model(cfg, ckpt_path, device)

    four_way = np.zeros((len(rows), 4), dtype=np.float32)
    content = np.full((len(rows), 2), np.nan, dtype=np.float32)
    expression = np.full((len(rows), 2), np.nan, dtype=np.float32)
    gates = np.full((len(rows),), np.nan, dtype=np.float32)
    with torch.no_grad():
        for batch in tqdm(loader, desc=ckpt_path.parent.name, leave=False):
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            idx = batch["idx"].numpy()
            logits = out["four_way_logits"] if isinstance(out, dict) else out
            four_way[idx] = torch.softmax(logits, dim=-1).cpu().numpy()
            if isinstance(out, dict) and "content_logits" in out:
                content[idx] = torch.softmax(out["content_logits"], dim=-1).cpu().numpy()
            if isinstance(out, dict) and "expression_logits" in out:
                expression[idx] = torch.softmax(out["expression_logits"], dim=-1).cpu().numpy()
            if isinstance(out, dict) and "gate_values" in out:
                gates[idx] = out["gate_values"].mean(dim=-1).cpu().numpy()
    return {
        "model_type": model_type,
        "four_way": four_way,
        "content": content,
        "expression": expression,
        "gate": gates,
    }


def write_prediction_csv(path: Path, rows: list[TextRow], probs: np.ndarray, content: np.ndarray, expression: np.ndarray, gate: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "source",
        "domain",
        "source_label",
        "source_label_text",
        "mapped_label",
        "pred_label",
        "p_HH",
        "p_HA",
        "p_AH",
        "p_AA",
        "content_ai_prob",
        "expression_ai_prob",
        "gate_mean",
        "text",
        "metadata_json",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, prob, cprob, eprob, g in zip(rows, probs, content, expression, gate):
            writer.writerow(
                {
                    "id": row.id,
                    "source": row.source,
                    "domain": row.domain,
                    "source_label": row.source_label,
                    "source_label_text": row.source_label_text,
                    "mapped_label": row.mapped_label or "",
                    "pred_label": LABEL_NAMES[int(prob.argmax())],
                    "p_HH": float(prob[0]),
                    "p_HA": float(prob[1]),
                    "p_AH": float(prob[2]),
                    "p_AA": float(prob[3]),
                    "content_ai_prob": float(cprob[1]) if not math.isnan(float(cprob[1])) else "",
                    "expression_ai_prob": float(eprob[1]) if not math.isnan(float(eprob[1])) else "",
                    "gate_mean": float(g) if not math.isnan(float(g)) else "",
                    "text": row.text[:1000],
                    "metadata_json": json.dumps(row.metadata, ensure_ascii=False),
                }
            )


def summarize_pan(rows: list[TextRow], probs: np.ndarray) -> dict[str, Any]:
    source_counts = Counter(row.source_label for row in rows)
    mapped = [i for i, row in enumerate(rows) if row.mapped_label_id is not None and row.source_label in {"0", "1", "2"}]
    ah_like = [i for i, row in enumerate(rows) if row.mapped_label_id is not None]
    mixed = [i for i, row in enumerate(rows) if row.source_label in {"3", "4"}]
    non_mixed = [i for i, row in enumerate(rows) if row.source_label in {"0", "1", "2", "5"}]

    def eval_subset(indices: list[int], name: str) -> dict[str, Any]:
        y = np.asarray([rows[i].mapped_label_id for i in indices], dtype=np.int64)
        p = probs[indices]
        return {
            "name": name,
            "mapping": "0->HH, 1->HA, 2->AH" + ("; 5->AH-like included as AH" if name.endswith("ah_like") else ""),
            "excluded_source_labels": ["3", "4"] + ([] if name.endswith("ah_like") else ["5"]),
            "restricted_3way": multiclass_metrics(y, p, [0, 1, 2], "restricted"),
            "open_4way_outputs": multiclass_metrics(y, p, [0, 1, 2], "open_4way"),
        }

    mixed_summary: dict[str, Any] = {}
    if mixed and non_mixed:
        y_mix = np.asarray([1 if i in set(mixed) else 0 for i in mixed + non_mixed], dtype=np.int64)
        p_mix = probs[mixed + non_mixed]
        entropy = -(p_mix * np.log(np.clip(p_mix, 1e-12, 1.0))).sum(axis=1)
        uncertainty = 1.0 - p_mix.max(axis=1)
        ai_involvement = p_mix[:, 1:].sum(axis=1)
        mixed_summary = {
            "mixed_labels": {"3": "human-initiated then machine-continued", "4": "deeply mixed"},
            "positive_count": len(mixed),
            "negative_count": len(non_mixed),
            "entropy_score": binary_metrics(y_mix, entropy),
            "uncertainty_score": binary_metrics(y_mix, uncertainty),
            "ai_involvement_score": binary_metrics(y_mix, ai_involvement),
        }

    return {
        "dataset": "PAN-CLEF-2025-Subtask2",
        "source_label_counts": dict(source_counts),
        "label_mapping": {
            "0": "HH",
            "1": "HA",
            "2": "AH",
            "5": "AH-like, optionally merged into AH",
            "3": "mixed-other/excluded from main mapped evaluation",
            "4": "mixed-other/excluded from main mapped evaluation",
        },
        "strict_012": eval_subset(mapped, "pan_strict_012"),
        "ah_like_0125": eval_subset(ah_like, "pan_ah_like"),
        "mixed_other_sanity": mixed_summary,
    }


def summarize_apt(rows: list[TextRow], probs: np.ndarray, content: np.ndarray, expression: np.ndarray) -> dict[str, Any]:
    y = np.asarray([1 if row.mapped_label == "HA" else 0 for row in rows], dtype=np.int64)
    scores = {
        "expression_head_ai_prob": expression[:, 1],
        "ha_probability": probs[:, 1],
        "ai_involvement_probability": probs[:, 1:].sum(axis=1),
        "content_ai_probability": content[:, 1],
    }
    return {
        "dataset": "APT-Eval",
        "label_mapping": {"original.csv": "HH", "merged_apt_eval_dataset.csv": "HA"},
        "source_label_counts": dict(Counter(row.source_label for row in rows)),
        "scores": {name: binary_metrics(y, values) for name, values in scores.items() if not np.isnan(values).all()},
    }


def summarize_llm_detectaive(rows: list[TextRow], probs: np.ndarray) -> dict[str, Any]:
    y = np.asarray([row.mapped_label_id for row in rows], dtype=np.int64)
    return {
        "dataset": "LLM-DetectAIve-demo-samples",
        "label_mapping": {
            "human": "HH",
            "machine-polished": "HA",
            "machine-humanized": "AH",
            "llm": "AA",
        },
        "source_label_counts": dict(Counter(row.source_label for row in rows)),
        "four_way": multiclass_metrics(y, probs, [0, 1, 2, 3], "open_4way"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["pan", "apt", "llm_detectaive_samples"], required=True)
    parser.add_argument("--pan_jsonl", default="data/external/pan_clef_2025_task2/unpacked/dev.jsonl")
    parser.add_argument("--pan_split", default="dev")
    parser.add_argument("--apt_dir", default="data/external/apt_eval/smksaha_apt_eval")
    parser.add_argument("--llm_detectaive_samples", default="external/LLM-DetectAIve/script/samples.json")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--output_prefix", required=True)
    args = parser.parse_args()

    if len(args.configs) != len(args.ckpts):
        raise ValueError("--configs and --ckpts must have the same length")

    if args.dataset == "pan":
        rows = read_pan_rows(Path(args.pan_jsonl), args.pan_split, args.max_samples)
    elif args.dataset == "apt":
        rows = read_apt_rows(Path(args.apt_dir), args.max_samples)
    else:
        rows = read_llm_detectaive_sample_rows(Path(args.llm_detectaive_samples), args.max_samples)
    if not rows:
        raise ValueError("No rows loaded")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_probs = []
    all_content = []
    all_expression = []
    all_gates = []
    model_records = []
    for config, ckpt in zip(args.configs, args.ckpts):
        pred = predict_one_model(rows, Path(config), Path(ckpt), args.batch_size, device)
        all_probs.append(pred["four_way"])
        all_content.append(pred["content"])
        all_expression.append(pred["expression"])
        all_gates.append(pred["gate"])
        model_records.append({"config": config, "ckpt": ckpt, "model_type": pred["model_type"]})

    probs = np.mean(np.stack(all_probs, axis=0), axis=0)
    content = np.nanmean(np.stack(all_content, axis=0), axis=0)
    expression = np.nanmean(np.stack(all_expression, axis=0), axis=0)
    gates = np.nanmean(np.stack(all_gates, axis=0), axis=0)

    prefix = Path(args.output_prefix)
    summary_path = prefix.with_suffix(".json")
    pred_path = prefix.with_name(prefix.name + "_predictions.csv")
    write_prediction_csv(pred_path, rows, probs, content, expression, gates)

    if args.dataset == "pan":
        summary = summarize_pan(rows, probs)
    elif args.dataset == "apt":
        summary = summarize_apt(rows, probs, content, expression)
    else:
        summary = summarize_llm_detectaive(rows, probs)
    summary.update(
        {
            "protocol": "zero-shot transfer; no training or external-target dev tuning",
            "models": model_records,
            "ensemble": "equal-weight mean over listed checkpoints",
            "num_rows": len(rows),
            "per_sample_predictions": str(pred_path),
            "command_line": " ".join(sys.argv),
        }
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    flat_rows = []
    if args.dataset == "pan":
        for section in ["strict_012", "ah_like_0125"]:
            for mode in ["restricted_3way", "open_4way_outputs"]:
                m = summary[section][mode]
                flat_rows.append(
                    {
                        "dataset": "PAN-CLEF-2025-Subtask2",
                        "section": section,
                        "score": mode,
                        "n": m["n"],
                        "macro_auroc": m["macro_auroc"],
                        "macro_f1": m["macro_f1"],
                        "avg_tpr_at_1pct_fpr": m["avg_tpr_at_1pct_fpr"],
                        "HH_tpr_at_1pct_fpr": m["classwise_tpr_at_1pct_fpr"].get("HH"),
                        "HA_tpr_at_1pct_fpr": m["classwise_tpr_at_1pct_fpr"].get("HA"),
                        "AH_tpr_at_1pct_fpr": m["classwise_tpr_at_1pct_fpr"].get("AH"),
                        "AA_tpr_at_1pct_fpr": m["classwise_tpr_at_1pct_fpr"].get("AA"),
                    }
                )
        for score_name, m in summary.get("mixed_other_sanity", {}).items():
            if not score_name.endswith("_score"):
                continue
            flat_rows.append(
                {
                    "dataset": "PAN-CLEF-2025-Subtask2",
                    "section": "mixed_other_sanity",
                    "score": score_name,
                    "n": m["n"],
                    "macro_auroc": m["auroc"],
                    "macro_f1": m["f1"],
                    "avg_tpr_at_1pct_fpr": m["tpr_at_1pct_fpr"],
                    "HH_tpr_at_1pct_fpr": "",
                    "HA_tpr_at_1pct_fpr": "",
                    "AH_tpr_at_1pct_fpr": "",
                    "AA_tpr_at_1pct_fpr": "",
                }
            )
    elif args.dataset == "apt":
        for score_name, m in summary["scores"].items():
            flat_rows.append(
                {
                    "dataset": "APT-Eval",
                    "section": "HH_vs_HA",
                    "score": score_name,
                    "n": m["n"],
                    "auroc": m["auroc"],
                    "f1": m["f1"],
                    "tpr_at_1pct_fpr": m["tpr_at_1pct_fpr"],
                    "tpr_at_5pct_fpr": m["tpr_at_5pct_fpr"],
                }
            )
    else:
        m = summary["four_way"]
        flat_rows.append(
            {
                "dataset": "LLM-DetectAIve-demo-samples",
                "section": "four_way_demo_samples",
                "score": "open_4way_probs",
                "n": m["n"],
                "macro_auroc": m["macro_auroc"],
                "macro_f1": m["macro_f1"],
                "avg_tpr_at_1pct_fpr": m["avg_tpr_at_1pct_fpr"],
                "HH_tpr_at_1pct_fpr": m["classwise_tpr_at_1pct_fpr"].get("HH"),
                "HA_tpr_at_1pct_fpr": m["classwise_tpr_at_1pct_fpr"].get("HA"),
                "AH_tpr_at_1pct_fpr": m["classwise_tpr_at_1pct_fpr"].get("AH"),
                "AA_tpr_at_1pct_fpr": m["classwise_tpr_at_1pct_fpr"].get("AA"),
            }
        )
    csv_path = prefix.with_suffix(".csv")
    if flat_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
