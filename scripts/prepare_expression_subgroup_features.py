from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


GROUPS = {
    "lexical_discourse": [
        "unique_word_count",
        "type_token_ratio",
        "hapax_ratio",
        "avg_word_len",
        "word_len_std",
        "stopword_ratio",
        "discourse_marker_ratio",
        "lexical_entropy",
    ],
    "rhythm_pos": [
        "char_count",
        "word_count",
        "sent_len_mean",
        "sent_len_std",
        "sent_len_cv",
        "sent_len_min",
        "sent_len_max",
        "burstiness",
        "style_upos_ratio_adj",
        "style_upos_ratio_adp",
        "style_upos_ratio_adv",
        "style_upos_ratio_aux",
        "style_upos_ratio_cconj",
        "style_upos_ratio_det",
        "style_upos_ratio_noun",
        "style_upos_ratio_num",
        "style_upos_ratio_part",
        "style_upos_ratio_pron",
        "style_upos_ratio_propn",
        "style_upos_ratio_sconj",
        "style_upos_ratio_verb",
    ],
    "surface_regularity": [
        "punct_per_word",
        "comma_per_word",
        "semicolon_colon_per_word",
        "quote_paren_per_word",
        "question_exclaim_per_word",
        "digit_token_ratio",
        "uppercase_token_ratio",
        "repeated_unigram_ratio",
        "repeated_bigram_ratio",
        "repeated_trigram_ratio",
        "max_word_freq_ratio",
    ],
}


def write_variant(source_dir: Path, output_dir: Path, variant: str, names: list[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "dev", "test"]:
        data = np.load(source_dir / f"{split}.npz", allow_pickle=False)
        expression_names = data["expression_feature_names"].astype(str).tolist()
        selected = [idx for idx, name in enumerate(expression_names) if name in names]
        if not selected:
            raise ValueError(f"No expression columns selected for {variant}")
        np.savez_compressed(
            output_dir / f"{split}.npz",
            content_features=data["content_features"],
            expression_features=data["expression_features"][:, selected],
            labels=data["labels"],
            success=data["success"],
            content_feature_names=data["content_feature_names"],
            expression_feature_names=np.array([expression_names[idx] for idx in selected]),
            metadata=data["metadata"] if "metadata" in data.files else np.array({}),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", default="data/hart_race/linguistic_features_no_syntax")
    parser.add_argument("--output_root", default="data/hart_race/expression_subgroups")
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    output_root = Path(args.output_root)
    all_names = np.load(source_dir / "train.npz", allow_pickle=False)["expression_feature_names"].astype(str).tolist()
    variants = {}
    for group, names in GROUPS.items():
        variants[f"only_{group}"] = names
        variants[f"remove_{group}"] = [name for name in all_names if name not in set(names)]
    for variant, names in variants.items():
        write_variant(source_dir, output_root / variant, variant, names)
    with open(output_root / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"groups": GROUPS, "variants": variants}, f, indent=2)
    print(f"Wrote expression subgroup features to {output_root}")


if __name__ == "__main__":
    main()
