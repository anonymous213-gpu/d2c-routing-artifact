"""
Remap precomputed feature NPZ files to a new TSV split by stable text hash.

This avoids rerunning expensive RST or linguistic parsers when a new split is
only a reordering/resampling of the same HART records.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np


LABEL_MAP = {"HH": 0, "HA": 1, "AH": 2, "AA": 3}


def stable_text_hash(text: str) -> str:
    normalized = " ".join(text.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def build_index(source_data_dir: Path, source_feature_dir: Path, feature_kind: str):
    index = defaultdict(deque)
    for split in ["train", "dev", "test"]:
        rows = read_tsv(source_data_dir / f"{split}.tsv")
        data = np.load(source_feature_dir / f"{split}.npz", allow_pickle=False)
        n = len(rows)
        if feature_kind == "rst":
            arrays = {"features": data["features"], "success": data.get("success"), "processed": data.get("processed")}
            feature_rows = arrays["features"].shape[0]
        else:
            arrays = {
                "content_features": data["content_features"],
                "expression_features": data["expression_features"],
                "success": data.get("success"),
            }
            feature_rows = arrays["content_features"].shape[0]
        if feature_rows != n:
            raise ValueError(f"{split} row mismatch: {feature_rows} features vs {n} rows")
        for i, row in enumerate(rows):
            item = {name: value[i] for name, value in arrays.items() if value is not None}
            index[stable_text_hash(row["text"])].append(item)
    return index


def first_available(index):
    for values in index.values():
        if values:
            return values[0]
    raise ValueError("No remaining source features are available for remapping")


def remap_split(
    target_rows: list[dict],
    index,
    feature_kind: str,
):
    labels = np.asarray([LABEL_MAP[row["label"].strip().upper()] for row in target_rows], dtype=np.int64)
    if feature_kind == "rst":
        first = first_available(index)
        dim = int(first["features"].shape[0])
        features = np.zeros((len(target_rows), dim), dtype=np.float32)
        success = np.zeros(len(target_rows), dtype=np.bool_)
        processed = np.zeros(len(target_rows), dtype=np.bool_)
        for i, row in enumerate(target_rows):
            key = stable_text_hash(row["text"])
            if not index[key]:
                raise KeyError(f"Missing RST feature for target row {i}: {row.get('id', '')}")
            item = index[key].popleft()
            features[i] = item["features"]
            success[i] = bool(item.get("success", True))
            processed[i] = bool(item.get("processed", success[i]))
        return {"features": features, "labels": labels, "success": success, "processed": processed}

    first = first_available(index)
    content_dim = int(first["content_features"].shape[0])
    expression_dim = int(first["expression_features"].shape[0])
    content = np.zeros((len(target_rows), content_dim), dtype=np.float32)
    expression = np.zeros((len(target_rows), expression_dim), dtype=np.float32)
    success = np.zeros(len(target_rows), dtype=np.bool_)
    for i, row in enumerate(target_rows):
        key = stable_text_hash(row["text"])
        if not index[key]:
            raise KeyError(f"Missing linguistic feature for target row {i}: {row.get('id', '')}")
        item = index[key].popleft()
        content[i] = item["content_features"]
        expression[i] = item["expression_features"]
        success[i] = bool(item.get("success", True))
    return {
        "content_features": content,
        "expression_features": expression,
        "labels": labels,
        "success": success,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_data_dir", default="data/hart")
    parser.add_argument("--source_feature_dir", required=True)
    parser.add_argument("--target_data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--feature_kind", choices=["rst", "linguistic"], required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = build_index(Path(args.source_data_dir), Path(args.source_feature_dir), args.feature_kind)
    metadata = {
        "feature_kind": args.feature_kind,
        "source_data_dir": args.source_data_dir,
        "source_feature_dir": args.source_feature_dir,
        "target_data_dir": args.target_data_dir,
    }
    for split in ["train", "dev", "test"]:
        out_path = out_dir / f"{split}.npz"
        if out_path.exists() and not args.overwrite:
            print(f"Skip {out_path}; use --overwrite to regenerate.")
            continue
        rows = read_tsv(Path(args.target_data_dir) / f"{split}.tsv")
        arrays = remap_split(rows, index, args.feature_kind)
        np.savez_compressed(out_path, **arrays, metadata=json.dumps(metadata, ensure_ascii=False))
        print(f"Wrote {out_path} rows={len(rows)}")


if __name__ == "__main__":
    main()
