"""Probe expression-side feature subgroups.

This script is intentionally lightweight: it uses already extracted expression
features and simple logistic probes to show which expression evidence families
carry source-origin signal.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LABELS = ["HH", "HA", "AH", "AA"]
GROUPS = {
    "length_scale": ["char_count", "word_count", "unique_word_count"],
    "lexical_richness": [
        "type_token_ratio",
        "hapax_ratio",
        "avg_word_len",
        "word_len_std",
        "lexical_entropy",
    ],
    "function_discourse": ["stopword_ratio", "discourse_marker_ratio"],
    "punctuation_symbol": [
        "punct_per_word",
        "comma_per_word",
        "semicolon_colon_per_word",
        "quote_paren_per_word",
        "question_exclaim_per_word",
        "digit_token_ratio",
        "uppercase_token_ratio",
    ],
    "repetition": [
        "repeated_unigram_ratio",
        "repeated_bigram_ratio",
        "repeated_trigram_ratio",
        "max_word_freq_ratio",
    ],
    "sentence_burstiness": [
        "sent_len_mean",
        "sent_len_std",
        "sent_len_cv",
        "sent_len_min",
        "sent_len_max",
        "burstiness",
    ],
    "pos_distribution": [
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
}


def load_split(split: str):
    data = np.load(f"data/hart_race/linguistic_features_no_syntax/{split}.npz", allow_pickle=True)
    x = data["expression_features"].astype(np.float32)
    y = data["labels"].astype(np.int64)
    names = [str(v) for v in data["expression_feature_names"]]
    return x, y, names


def labels_for(y: np.ndarray, target: str) -> np.ndarray:
    if target == "content_origin":
        return np.isin(y, [2, 3]).astype(np.int64)
    if target == "expression_origin":
        return np.isin(y, [1, 3]).astype(np.int64)
    raise ValueError(target)


def probe_binary(x_train, y_train, x_test, y_test):
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        ),
    )
    clf.fit(x_train, y_train)
    prob = clf.predict_proba(x_test)[:, 1]
    pred = (prob >= 0.5).astype(np.int64)
    return {
        "auroc": float(roc_auc_score(y_test, prob)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
    }


def probe_fourway(x_train, y_train, x_test, y_test):
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="lbfgs",
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        ),
    )
    clf.fit(x_train, y_train)
    prob = clf.predict_proba(x_test)
    pred = prob.argmax(axis=1)
    return {
        "macro_auroc": float(roc_auc_score(np.eye(4)[y_test], prob, average="macro", multi_class="ovr")),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
    }


def write_csv(path: Path, rows: list[dict]):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    x_train, y_train, names = load_split("train")
    x_test, y_test, names_test = load_split("test")
    if names != names_test:
        raise ValueError("Feature names differ between train and test")
    index = {name: i for i, name in enumerate(names)}
    all_indices = list(range(len(names)))

    rows = []
    for group, feature_names in GROUPS.items():
        indices = [index[name] for name in feature_names]
        loo_indices = [i for i in all_indices if i not in indices]
        for mode, use_indices in [("only", indices), ("leave_one_group_out", loo_indices)]:
            xt = x_train[:, use_indices]
            xv = x_test[:, use_indices]
            for target in ["content_origin", "expression_origin"]:
                m = probe_binary(xt, labels_for(y_train, target), xv, labels_for(y_test, target))
                rows.append(
                    {
                        "group": group,
                        "mode": mode,
                        "target": target,
                        "n_features": len(use_indices),
                        **m,
                    }
                )
            m4 = probe_fourway(xt, y_train, xv, y_test)
            rows.append(
                {
                    "group": group,
                    "mode": mode,
                    "target": "four_way",
                    "n_features": len(use_indices),
                    **m4,
                }
            )

    # All expression features baseline.
    for target in ["content_origin", "expression_origin"]:
        m = probe_binary(x_train, labels_for(y_train, target), x_test, labels_for(y_test, target))
        rows.append(
            {
                "group": "all_expression",
                "mode": "all",
                "target": target,
                "n_features": x_train.shape[1],
                **m,
            }
        )
    m4 = probe_fourway(x_train, y_train, x_test, y_test)
    rows.append(
        {
            "group": "all_expression",
            "mode": "all",
            "target": "four_way",
            "n_features": x_train.shape[1],
            **m4,
        }
    )

    out = Path("outputs/analysis/expression_feature_group_probes.csv")
    write_csv(out, rows)

    summary = {
        "output": str(out),
        "groups": GROUPS,
        "all_expression": [row for row in rows if row["group"] == "all_expression"],
        "best_only_expression_origin": sorted(
            [row for row in rows if row["mode"] == "only" and row["target"] == "expression_origin"],
            key=lambda r: r["auroc"],
            reverse=True,
        )[:5],
        "largest_leave_out_drops_expression_origin": [],
    }
    all_expr = next(row for row in rows if row["group"] == "all_expression" and row["target"] == "expression_origin")
    for row in rows:
        if row["mode"] == "leave_one_group_out" and row["target"] == "expression_origin":
            item = dict(row)
            item["auroc_drop_from_all"] = all_expr["auroc"] - row["auroc"]
            item["f1_drop_from_all"] = all_expr["f1"] - row["f1"]
            summary["largest_leave_out_drops_expression_origin"].append(item)
    summary["largest_leave_out_drops_expression_origin"].sort(
        key=lambda r: r["auroc_drop_from_all"],
        reverse=True,
    )
    Path("outputs/analysis/expression_feature_group_probes_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(out)
    print("\nAll expression:")
    for row in summary["all_expression"]:
        print(row)
    print("\nBest only groups for expression-origin:")
    for row in summary["best_only_expression_origin"]:
        print(row)
    print("\nLeave-one-group-out drops for expression-origin:")
    for row in summary["largest_leave_out_drops_expression_origin"]:
        print(row["group"], "auc_drop", round(row["auroc_drop_from_all"], 4), "f1_drop", round(row["f1_drop_from_all"], 4))


if __name__ == "__main__":
    main()
