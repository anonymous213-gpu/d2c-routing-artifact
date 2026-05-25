"""
Create linguistic feature routing variants from an existing HART feature dir.

Base layout from scripts/extract_linguistic_features.py:
    content_features = syntax + entity
    expression_features = style

Variants:
    no_syntax:
        content = entity
        expression = style

    syntax_to_expression:
        content = entity
        expression = style + all syntax

    split_syntax:
        content = entity + deep syntax
        expression = style + surface syntax

Deep syntax:
    tree depth, dependency distance, dependency relation ratios.

Surface syntax:
    document/sentence length counts and UPOS ratios.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.extract_linguistic_features import (
    CONTENT_FEATURE_NAMES,
    ENTITY_FEATURE_NAMES,
    EXPRESSION_FEATURE_NAMES,
    SYNTAX_FEATURE_NAMES,
)


DEEP_SYNTAX_PREFIXES = (
    "tree_depth_",
    "dep_distance_",
    "deprel_ratio_",
)


def deep_syntax_indices() -> list[int]:
    return [
        idx
        for idx, name in enumerate(SYNTAX_FEATURE_NAMES)
        if name.startswith(DEEP_SYNTAX_PREFIXES)
    ]


def surface_syntax_indices() -> list[int]:
    deep = set(deep_syntax_indices())
    return [idx for idx in range(len(SYNTAX_FEATURE_NAMES)) if idx not in deep]


def select_columns(values: np.ndarray, indices: list[int]) -> np.ndarray:
    if not indices:
        return np.zeros((values.shape[0], 0), dtype=np.float32)
    return values[:, indices].astype(np.float32, copy=False)


def make_variant(split_data, variant: str) -> dict:
    content = split_data["content_features"].astype(np.float32, copy=False)
    expression = split_data["expression_features"].astype(np.float32, copy=False)
    labels = split_data["labels"]
    success = split_data["success"] if "success" in split_data.files else np.ones(len(labels), dtype=np.bool_)

    syntax_dim = len(SYNTAX_FEATURE_NAMES)
    entity_dim = len(ENTITY_FEATURE_NAMES)
    if content.shape[1] != syntax_dim + entity_dim:
        raise ValueError(
            f"Expected content dim {syntax_dim + entity_dim}, got {content.shape[1]}"
        )

    syntax = content[:, :syntax_dim]
    entity = content[:, syntax_dim:]
    if variant == "no_syntax":
        new_content = entity
        new_expression = expression
        content_names = ENTITY_FEATURE_NAMES
        expression_names = EXPRESSION_FEATURE_NAMES
    elif variant == "syntax_to_expression":
        new_content = entity
        new_expression = np.concatenate([expression, syntax], axis=1)
        content_names = ENTITY_FEATURE_NAMES
        expression_names = EXPRESSION_FEATURE_NAMES + SYNTAX_FEATURE_NAMES
    elif variant == "split_syntax":
        deep_idx = deep_syntax_indices()
        surface_idx = surface_syntax_indices()
        deep_syntax = select_columns(syntax, deep_idx)
        surface_syntax = select_columns(syntax, surface_idx)
        new_content = np.concatenate([entity, deep_syntax], axis=1)
        new_expression = np.concatenate([expression, surface_syntax], axis=1)
        content_names = ENTITY_FEATURE_NAMES + [SYNTAX_FEATURE_NAMES[i] for i in deep_idx]
        expression_names = EXPRESSION_FEATURE_NAMES + [SYNTAX_FEATURE_NAMES[i] for i in surface_idx]
    else:
        raise ValueError(f"Unknown variant: {variant}")

    metadata = {
        "variant": variant,
        "base_content_layout": "syntax + entity",
        "base_expression_layout": "style",
        "content_feature_dim": int(new_content.shape[1]),
        "expression_feature_dim": int(new_expression.shape[1]),
        "content_feature_names": content_names,
        "expression_feature_names": expression_names,
    }
    return {
        "content_features": new_content.astype(np.float32, copy=False),
        "expression_features": new_expression.astype(np.float32, copy=False),
        "labels": labels,
        "success": success,
        "content_feature_names": np.asarray(content_names),
        "expression_feature_names": np.asarray(expression_names),
        "metadata": json.dumps(metadata, ensure_ascii=False),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--variant",
        required=True,
        choices=["no_syntax", "syntax_to_expression", "split_syntax"],
    )
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        in_path = input_dir / f"{split}.npz"
        out_path = output_dir / f"{split}.npz"
        if out_path.exists() and not args.overwrite:
            print(f"Skip {out_path}; use --overwrite to regenerate.")
            continue
        data = np.load(in_path, allow_pickle=False)
        arrays = make_variant(data, args.variant)
        np.savez_compressed(out_path, **arrays)
        print(
            f"Wrote {out_path}  "
            f"content={arrays['content_features'].shape} "
            f"expression={arrays['expression_features'].shape}"
        )


if __name__ == "__main__":
    main()
