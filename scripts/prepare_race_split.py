"""
Prepare a RACE-style HART split.

RACE merges the released HART dev/test JSON files and performs stratified
sampling across domain and fine-grained class. The paper text says 70:20:10,
but its dataset-statistics table uses Train/Val/Test = 70:10:20. This script
keeps the ratios configurable and defaults to the table-compatible setting.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


DOMAINS = ["essay", "arxiv", "news", "writing"]
HART_DIR = Path("data/truth-mirror-main/benchmark/hart")
LABELS = ["HH", "HA", "AH", "AA"]


def is_machine(source: str) -> bool:
    return source.split(":")[0] in ("machine", "rephrase")


def is_human(source: str) -> bool:
    return source.split(":")[0] in ("human", "humanize")


def hart_label(item: dict) -> str | None:
    content_source = item.get("content_source", "")
    language_source = item.get("language_source", "")
    content_human = is_human(content_source)
    language_human = is_human(language_source)
    content_machine = is_machine(content_source)
    language_machine = is_machine(language_source)
    if content_human and language_human:
        return "HH"
    if content_human and language_machine:
        return "HA"
    if content_machine and language_human:
        return "AH"
    if content_machine and language_machine:
        return "AA"
    return None


def race_label(item: dict) -> str | None:
    """Map records following RACE's Appendix A.1 description."""
    item_id = item.get("id", "")
    language_source = item.get("language_source", "")
    if item_id.startswith("rep/"):
        return "HA"  # LLM-polished human text
    if item_id.startswith("hum/gen/"):
        if language_source in {"humanize:human", "humanize:tool"}:
            return "AH"  # humanized LLM text
        return "AA"  # LLM-to-LLM revision chain
    if item_id.startswith("gen/"):
        return "AA"  # LLM-generated text
    return "HH"  # original human-written text


def load_rows(label_scheme: str) -> list[dict]:
    get_label = race_label if label_scheme == "race" else hart_label
    rows = []
    for domain in DOMAINS:
        for source_split in ["dev", "test"]:
            path = HART_DIR / f"{domain}.{source_split}.json"
            with open(path, encoding="utf-8") as f:
                items = json.load(f)
            for item in items:
                label = get_label(item)
                text = item.get("generation", "").strip()
                if label is None or not text:
                    continue
                rows.append(
                    {
                        "id": item.get("id", ""),
                        "domain": domain,
                        "source_split": source_split,
                        "text": text,
                        "label": label,
                    }
                )
    return rows


def split_group(rows: list[dict], train_ratio: float, dev_ratio: float, rng: random.Random):
    shuffled = list(rows)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_dev = int(round(n * dev_ratio))
    if n_train + n_dev > n:
        n_dev = max(0, n - n_train)
    train_rows = shuffled[:n_train]
    dev_rows = shuffled[n_train : n_train + n_dev]
    test_rows = shuffled[n_train + n_dev :]
    return train_rows, dev_rows, test_rows


def write_tsv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "domain", "source_split", "text", "label"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def label_dist(rows: list[dict]) -> dict[str, int]:
    counts = Counter(row["label"] for row in rows)
    return {label: counts[label] for label in LABELS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/hart_race")
    parser.add_argument("--label_scheme", choices=["race", "hart"], default="race")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--dev_ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.dev_ratio < 0 or args.train_ratio + args.dev_ratio >= 1:
        raise ValueError("Require 0 < train_ratio, 0 <= dev_ratio, and train_ratio + dev_ratio < 1")

    rows = load_rows(args.label_scheme)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["domain"], row["label"])].append(row)

    rng = random.Random(args.seed)
    train_rows: list[dict] = []
    dev_rows: list[dict] = []
    test_rows: list[dict] = []
    group_stats = {}
    for key in sorted(groups):
        group_train, group_dev, group_test = split_group(
            groups[key],
            args.train_ratio,
            args.dev_ratio,
            rng,
        )
        train_rows.extend(group_train)
        dev_rows.extend(group_dev)
        test_rows.extend(group_test)
        group_stats[f"{key[0]}:{key[1]}"] = {
            "train": len(group_train),
            "dev": len(group_dev),
            "test": len(group_test),
            "total": len(groups[key]),
        }

    for split_rows in [train_rows, dev_rows, test_rows]:
        rng.shuffle(split_rows)

    out_dir = Path(args.output_dir)
    write_tsv(train_rows, out_dir / "train.tsv")
    write_tsv(dev_rows, out_dir / "dev.tsv")
    write_tsv(test_rows, out_dir / "test.tsv")

    metadata = {
        "label_scheme": args.label_scheme,
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "dev_ratio": args.dev_ratio,
        "test_ratio": 1.0 - args.train_ratio - args.dev_ratio,
        "splits": {
            "train": {"n": len(train_rows), "labels": label_dist(train_rows)},
            "dev": {"n": len(dev_rows), "labels": label_dist(dev_rows)},
            "test": {"n": len(test_rows), "labels": label_dist(test_rows)},
        },
        "groups": group_stats,
    }
    with open(out_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(json.dumps(metadata["splits"], indent=2))
    print(f"Saved split metadata: {out_dir / 'split_metadata.json'}")


if __name__ == "__main__":
    main()
