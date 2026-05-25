from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import infer_checkpoint_type
from src.model import TextOnlyClassifier, TwoDimensionalDisentangledFeatureClassifier
from src.train_stage2 import feature_specs_for_split


def load_config(path: Path) -> dict[str, Any]:
    cfg = {}
    base = path.parent / "base.yaml"
    if base.exists():
        with open(base, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f))
    with open(path, encoding="utf-8") as f:
        cfg.update(yaml.safe_load(f))
    return cfg


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = np.where(fpr <= target_fpr)[0]
    return float(tpr[ok].max()) if len(ok) else 0.0


class JsonBinaryDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int, label_field: str, text_field: str):
        data = json.load(open(path, encoding="utf-8"))
        self.rows = []
        for item in data:
            text = (item.get(text_field) or item.get("generation") or "").strip()
            if not text or label_field not in item:
                continue
            self.rows.append({"text": text, "label": int(bool(item[label_field]))})
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        enc = self.tokenizer(
            row["text"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(row["label"], dtype=torch.long),
            "text": row["text"],
        }


class TsvFeatureBinaryDataset(Dataset):
    def __init__(
        self,
        path: Path,
        tokenizer,
        max_length: int,
        content_feature_specs: list[tuple[Path, str]] | None = None,
        expression_feature_specs: list[tuple[Path, str]] | None = None,
    ):
        self.rows = []
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                if "binary_label" in row and row["binary_label"] != "":
                    label = int(row["binary_label"])
                else:
                    label = 1 if row.get("label", "").strip().upper() in {"AH", "AA"} else 0
                self.rows.append({"text": text, "label": label})
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.content_features = self._load_feature_specs(content_feature_specs, "content")
        self.expression_features = self._load_feature_specs(expression_feature_specs, "expression")
        self._validate_rows(path, "content", self.content_features)
        self._validate_rows(path, "expression", self.expression_features)

    def _load_feature_specs(self, specs: list[tuple[Path, str]] | None, name: str):
        if not specs:
            return None
        arrays = []
        for feature_path, key in specs:
            data = np.load(feature_path, allow_pickle=False)
            if key not in data:
                raise KeyError(f"{name} feature file {feature_path} has no array {key!r}")
            values = data[key].astype(np.float32)
            if values.ndim != 2:
                raise ValueError(f"{name} features must be 2D, got {values.shape}")
            arrays.append(values)
        return arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=1)

    def _validate_rows(self, path: Path, name: str, features) -> None:
        if features is not None and len(features) != len(self.rows):
            raise ValueError(f"{name} feature row mismatch for {path}: {len(features)} vs {len(self.rows)}")

    @property
    def content_feature_dim(self) -> int:
        return 0 if self.content_features is None else int(self.content_features.shape[1])

    @property
    def expression_feature_dim(self) -> int:
        return 0 if self.expression_features is None else int(self.expression_features.shape[1])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        enc = self.tokenizer(
            row["text"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(row["label"], dtype=torch.long),
            "text": row["text"],
        }
        if self.content_features is not None:
            item["content_features"] = torch.tensor(self.content_features[idx], dtype=torch.float)
        if self.expression_features is not None:
            item["expression_features"] = torch.tensor(self.expression_features[idx], dtype=torch.float)
        return item


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--json_path", default=None)
    parser.add_argument("--tsv_path", default=None)
    parser.add_argument("--feature_split", default=None)
    parser.add_argument("--rst_feature_dir", default=None)
    parser.add_argument("--linguistic_feature_dir", default=None)
    parser.add_argument("--label_field", default="task_level2")
    parser.add_argument("--text_field", default="generation")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_csv", required=True)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    if args.rst_feature_dir:
        cfg["rst_feature_dir"] = args.rst_feature_dir
    if args.linguistic_feature_dir:
        cfg["linguistic_feature_dir"] = args.linguistic_feature_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], local_files_only=cfg.get("local_files_only", True))
    if args.tsv_path:
        split = args.feature_split or Path(args.tsv_path).stem
        content_specs, expression_specs = feature_specs_for_split(cfg, split)
        dataset = TsvFeatureBinaryDataset(
            Path(args.tsv_path),
            tokenizer,
            cfg.get("max_length", 512),
            content_feature_specs=content_specs,
            expression_feature_specs=expression_specs,
        )
    else:
        if not args.json_path:
            raise ValueError("--json_path is required unless --tsv_path is provided")
        dataset = JsonBinaryDataset(Path(args.json_path), tokenizer, cfg.get("max_length", 512), args.label_field, args.text_field)
    loader = DataLoader(dataset, batch_size=cfg.get("batch_size", 8), shuffle=False, num_workers=0)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model_type, num_labels = infer_checkpoint_type(state)
    if model_type in {"text_only_four_way", "single_head"} and num_labels == 4:
        model = TextOnlyClassifier(cfg["model_name"], num_labels=num_labels, local_files_only=cfg.get("local_files_only", True))
    elif model_type == "stage3_disentangled_feature_two_dimensional":
        model = TwoDimensionalDisentangledFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=getattr(dataset, "content_feature_dim", 0),
            expression_feature_dim=getattr(dataset, "expression_feature_dim", 0),
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            joint_hidden=cfg.get("joint_hidden", 256),
            local_files_only=cfg.get("local_files_only", True),
        )
    else:
        raise ValueError(f"Unsupported transfer model type without external features: {model_type}")
    model.load_state_dict(state)
    model.to(device).eval()

    labels = []
    scores = []
    rows = []
    with torch.no_grad():
        for batch in loader:
            content_features = batch.get("content_features")
            expression_features = batch.get("expression_features")
            out = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                content_features.to(device) if content_features is not None else None,
                expression_features.to(device) if expression_features is not None else None,
            )
            logits = out["four_way_logits"] if isinstance(out, dict) else out
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            l2_scores = probs[:, 2] + probs[:, 3]
            labels.extend(batch["label"].numpy().tolist())
            scores.extend(l2_scores.tolist())
            for y, score, text in zip(batch["label"].numpy().tolist(), l2_scores.tolist(), batch["text"]):
                rows.append({"label": y, "score": score, "pred": int(score >= 0.5), "text": text[:500]})
    y = np.asarray(labels)
    s = np.asarray(scores)
    pred = s >= 0.5
    result = {
        "dataset": str(args.tsv_path or args.json_path),
        "model_type": model_type,
        "num_samples": int(len(y)),
        "positive_count": int(y.sum()),
        "negative_count": int((1 - y).sum()),
        "auroc": float(roc_auc_score(y, s)),
        "f1": float(f1_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "tpr_at_1pct_fpr": tpr_at_fpr(y, s, 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y, s, 0.05),
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(args.output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
