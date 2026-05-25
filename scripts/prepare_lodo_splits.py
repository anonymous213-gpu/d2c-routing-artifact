from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DOMAINS = ["essay", "arxiv", "news", "writing"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_rows(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "domain", "source_split", "text", "label"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def filter_npz(source: Path, target: Path, indices: list[int]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    data = np.load(source, allow_pickle=False)
    out = {}
    n = None
    for key in data.files:
        value = data[key]
        if value.ndim > 0:
            if n is None and value.shape[0] >= max(indices, default=-1) + 1:
                n = value.shape[0]
            if value.shape[0] == n:
                out[key] = value[indices]
            else:
                out[key] = value
        else:
            out[key] = value
    np.savez_compressed(target, **out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", default="data/hart_race")
    parser.add_argument("--output_root", default="data/hart_race_lodo")
    parser.add_argument("--feature_dirs", nargs="*", default=["rst_features", "linguistic_features_no_syntax"])
    args = parser.parse_args()

    source = Path(args.source_dir)
    output_root = Path(args.output_root)
    summary = {}
    for holdout in DOMAINS:
        out_dir = output_root / holdout
        split_summary = {}
        for split in ["train", "dev", "test"]:
            rows = read_rows(source / f"{split}.tsv")
            if split == "test":
                keep = [i for i, row in enumerate(rows) if row["domain"] == holdout]
            else:
                keep = [i for i, row in enumerate(rows) if row["domain"] != holdout]
            kept_rows = [rows[i] for i in keep]
            write_rows(kept_rows, out_dir / f"{split}.tsv")
            split_summary[split] = {"n": len(kept_rows)}
            for feature_dir in args.feature_dirs:
                src_npz = source / feature_dir / f"{split}.npz"
                if src_npz.exists():
                    filter_npz(src_npz, out_dir / feature_dir / f"{split}.npz", keep)
        summary[holdout] = split_summary
    output_root.mkdir(parents=True, exist_ok=True)
    with open(output_root / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
