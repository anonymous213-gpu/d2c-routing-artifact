"""Create a stricter group-aware HART split from the existing RACE split.

The existing data/hart_race split is variant-level stratified. This script
keeps all variants derived from the same base text in the same partition, then
reorders already-extracted feature arrays by sample id so parser features do
not need to be recomputed.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


LABELS = ["HH", "HA", "AH", "AA"]
SPLITS = ["train", "dev", "test"]


def base_group_id(sample_id: str) -> str:
    for prefix in ("hum/gen/", "gen/", "rep/"):
        if sample_id.startswith(prefix):
            return sample_id[len(prefix) :]
    return sample_id


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "domain", "source_split", "text", "label"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def label_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    counts = Counter(row["label"] for row in rows)
    return {label: counts[label] for label in LABELS}


def split_groups(
    groups: list[list[dict[str, str]]],
    train_ratio: float,
    dev_ratio: float,
    rng: random.Random,
) -> dict[str, list[dict[str, str]]]:
    """Row-ratio split while keeping all variants of a base text together."""
    all_rows = [row for group in groups for row in group]
    train_target = len(all_rows) * train_ratio
    dev_target = len(all_rows) * dev_ratio
    assigned = {split: [] for split in SPLITS}
    shuffled = list(groups)
    rng.shuffle(shuffled)

    for group in shuffled:
        if len(assigned["train"]) < train_target:
            assigned["train"].extend(group)
        elif len(assigned["dev"]) < dev_target:
            assigned["dev"].extend(group)
        else:
            assigned["test"].extend(group)

    for split in SPLITS:
        rng.shuffle(assigned[split])
    return assigned


def load_indexed_rows(input_dir: Path) -> tuple[list[dict[str, str]], dict[str, tuple[str, int]]]:
    rows = []
    index = {}
    for split in SPLITS:
        split_rows = read_tsv(input_dir / f"{split}.tsv")
        for i, row in enumerate(split_rows):
            if row["id"] in index:
                raise ValueError(f"Duplicate id: {row['id']}")
            row = dict(row)
            row["_old_split"] = split
            row["_old_index"] = str(i)
            row["_group_id"] = base_group_id(row["id"])
            rows.append(row)
            index[row["id"]] = (split, i)
    return rows, index


def write_npz_reordered(
    input_dir: Path,
    output_dir: Path,
    new_rows_by_split: dict[str, list[dict[str, str]]],
    id_index: dict[str, tuple[str, int]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays_by_split = {split: np.load(input_dir / f"{split}.npz", allow_pickle=True) for split in SPLITS}
    for new_split, rows in new_rows_by_split.items():
        source_by_old_split: dict[str, list[int]] = defaultdict(list)
        position_by_old_split: dict[str, list[int]] = defaultdict(list)
        for new_pos, row in enumerate(rows):
            old_split, old_idx = id_index[row["id"]]
            source_by_old_split[old_split].append(old_idx)
            position_by_old_split[old_split].append(new_pos)

        first = arrays_by_split[SPLITS[0]]
        out_arrays = {}
        n = len(rows)
        for key in first.files:
            value = first[key]
            if value.shape == ():
                out_arrays[key] = value
                continue
            if value.shape[0] != len(read_tsv(input_dir.parent / f"{SPLITS[0]}.tsv")):
                out_arrays[key] = value
                continue
            target_shape = (n, *value.shape[1:])
            target = np.empty(target_shape, dtype=value.dtype)
            for old_split, old_indices in source_by_old_split.items():
                positions = position_by_old_split[old_split]
                target[positions] = arrays_by_split[old_split][key][old_indices]
            out_arrays[key] = target
        np.savez_compressed(output_dir / f"{new_split}.npz", **out_arrays)


def write_entity_text_reordered(
    input_dir: Path,
    output_dir: Path,
    new_rows_by_split: dict[str, list[dict[str, str]]],
    id_index: dict[str, tuple[str, int]],
) -> None:
    if not input_dir.exists():
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_split = {}
    for split in SPLITS:
        path = input_dir / f"{split}.tsv"
        if not path.exists():
            return
        with path.open(encoding="utf-8", newline="") as f:
            rows_by_split[split] = list(csv.DictReader(f, delimiter="\t"))
    for split, rows in new_rows_by_split.items():
        with (output_dir / f"{split}.tsv").open("w", encoding="utf-8", newline="") as f:
            fieldnames = list(rows_by_split[SPLITS[0]][0].keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in rows:
                old_split, old_idx = id_index[row["id"]]
                writer.writerow(rows_by_split[old_split][old_idx])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="data/hart_race")
    parser.add_argument("--output_dir", default="data/hart_race_group")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--dev_ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    rng = random.Random(args.seed)
    rows, id_index = load_indexed_rows(input_dir)

    by_domain_group: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_domain_group[(row["domain"], row["_group_id"])].append(row)
    groups_by_domain: dict[str, list[list[dict[str, str]]]] = defaultdict(list)
    for (domain, _group_id), group_rows in by_domain_group.items():
        groups_by_domain[domain].append(group_rows)

    new_rows = {split: [] for split in SPLITS}
    domain_stats = {}
    for domain, groups in sorted(groups_by_domain.items()):
        assigned = split_groups(groups, args.train_ratio, args.dev_ratio, rng)
        domain_stats[domain] = {
            split: {"n": len(split_rows), "labels": label_counts(split_rows)}
            for split, split_rows in assigned.items()
        }
        for split in SPLITS:
            new_rows[split].extend(assigned[split])

    for split in SPLITS:
        rng.shuffle(new_rows[split])
        clean_rows = [
            {k: row[k] for k in ["id", "domain", "source_split", "text", "label"]}
            for row in new_rows[split]
        ]
        new_rows[split] = clean_rows
        write_tsv(clean_rows, output_dir / f"{split}.tsv")

    metadata = {
        "source": str(input_dir),
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "dev_ratio": args.dev_ratio,
        "test_ratio": 1.0 - args.train_ratio - args.dev_ratio,
        "num_groups": len(by_domain_group),
        "splits": {
            split: {"n": len(split_rows), "labels": label_counts(split_rows)}
            for split, split_rows in new_rows.items()
        },
        "domain_stats": domain_stats,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    write_npz_reordered(input_dir / "rst_features", output_dir / "rst_features", new_rows, id_index)
    write_npz_reordered(
        input_dir / "linguistic_features_no_syntax",
        output_dir / "linguistic_features_no_syntax",
        new_rows,
        id_index,
    )
    write_entity_text_reordered(
        input_dir / "entity_text_inputs",
        output_dir / "entity_text_inputs",
        new_rows,
        id_index,
    )

    print(json.dumps(metadata["splits"], indent=2))
    print(f"Saved group-aware data to {output_dir}")


if __name__ == "__main__":
    main()
