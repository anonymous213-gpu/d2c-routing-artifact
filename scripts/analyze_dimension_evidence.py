"""Analyze whether linguistic evidence aligns with content/expression origins.

This is a lightweight diagnostic for paper writing. It does not train the main
neural detector. It probes already extracted RST/entity/style features with
simple logistic models and univariate statistics.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LABEL_NAMES = ["HH", "HA", "AH", "AA"]


def load_npz_dir(path: Path, keys: list[str]) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for split in ["train", "dev", "test"]:
        data = np.load(path / f"{split}.npz", allow_pickle=True)
        out[split] = {key: data[key] for key in keys if key in data.files}
    return out


def binary_labels(labels: np.ndarray, kind: str) -> np.ndarray:
    if kind == "content":
        return np.isin(labels, [2, 3]).astype(np.int64)
    if kind == "expression":
        return np.isin(labels, [1, 3]).astype(np.int64)
    raise ValueError(kind)


def safe_auc(y: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, score))


def cohen_d(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) < 2 or len(neg) < 2:
        return 0.0
    pooled = np.sqrt(((len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1)) / (len(pos) + len(neg) - 2))
    if pooled == 0:
        return 0.0
    return float((pos.mean() - neg.mean()) / pooled)


def feature_rows(
    features: np.ndarray,
    names: list[str],
    labels: np.ndarray,
    group: str,
) -> list[dict[str, object]]:
    rows = []
    y_content = binary_labels(labels, "content")
    y_expr = binary_labels(labels, "expression")
    for i, name in enumerate(names):
        x = features[:, i]
        if np.nanstd(x) == 0:
            content_auc = 0.5
            expr_auc = 0.5
        else:
            content_auc = safe_auc(y_content, x)
            expr_auc = safe_auc(y_expr, x)
        c_pos = x[y_content == 1]
        c_neg = x[y_content == 0]
        e_pos = x[y_expr == 1]
        e_neg = x[y_expr == 0]
        class_means = {
            LABEL_NAMES[class_id]: float(np.nanmean(x[labels == class_id]))
            for class_id in range(4)
        }
        rows.append(
            {
                "group": group,
                "feature": name,
                "content_auc": content_auc,
                "content_auc_abs": max(content_auc, 1.0 - content_auc) if content_auc is not None else None,
                "expression_auc": expr_auc,
                "expression_auc_abs": max(expr_auc, 1.0 - expr_auc) if expr_auc is not None else None,
                "content_cohen_d": cohen_d(c_pos, c_neg),
                "expression_cohen_d": cohen_d(e_pos, e_neg),
                "content_ttest_p": float(stats.ttest_ind(c_pos, c_neg, equal_var=False, nan_policy="omit").pvalue),
                "expression_ttest_p": float(stats.ttest_ind(e_pos, e_neg, equal_var=False, nan_policy="omit").pvalue),
                **{f"mean_{label}": class_means[label] for label in LABEL_NAMES},
            }
        )
    return rows


def probe_binary(x_train, y_train, x_test, y_test) -> dict[str, float]:
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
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


def probe_fourway(x_train, y_train, x_test, y_test) -> dict[str, float]:
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        ),
    )
    clf.fit(x_train, y_train)
    prob = clf.predict_proba(x_test)
    pred = prob.argmax(axis=1)
    return {
        "macro_auroc_ovr": float(
            roc_auc_score(np.eye(4)[y_test], prob, average="macro", multi_class="ovr")
        ),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_probe_svg(path: Path, rows: list[dict[str, object]]) -> None:
    """Tiny dependency-free grouped bar chart for paper-planning inspection."""
    groups = [row["feature_group"] for row in rows if row["target"] == "content_origin"]
    content = [next(r for r in rows if r["feature_group"] == g and r["target"] == "content_origin")["auroc"] for g in groups]
    expr = [next(r for r in rows if r["feature_group"] == g and r["target"] == "expression_origin")["auroc"] for g in groups]
    width = 760
    height = 340
    margin_l = 90
    margin_b = 70
    plot_w = width - margin_l - 30
    plot_h = height - 40 - margin_b
    bar_w = 26
    y_min, y_max = 0.5, 1.0

    def y(v):
        return 40 + (y_max - v) / (y_max - y_min) * plot_h

    x_step = plot_w / len(groups)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;font-size:12px}.title{font-size:16px;font-weight:bold}.axis{stroke:#333;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}</style>',
        '<text class="title" x="90" y="24">Feature-group probes: AUROC for source dimensions</text>',
    ]
    for tick in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        yy = y(tick)
        parts.append(f'<line class="grid" x1="{margin_l}" y1="{yy:.1f}" x2="{width-30}" y2="{yy:.1f}"/>')
        parts.append(f'<text x="48" y="{yy+4:.1f}">{tick:.1f}</text>')
    parts.append(f'<line class="axis" x1="{margin_l}" y1="40" x2="{margin_l}" y2="{height-margin_b}"/>')
    parts.append(f'<line class="axis" x1="{margin_l}" y1="{height-margin_b}" x2="{width-30}" y2="{height-margin_b}"/>')
    for i, g in enumerate(groups):
        cx = margin_l + i * x_step + x_step / 2
        for j, (val, color) in enumerate([(content[i], "#4477AA"), (expr[i], "#CC6677")]):
            x0 = cx + (j - 1) * (bar_w + 3)
            yy = y(val)
            parts.append(f'<rect x="{x0:.1f}" y="{yy:.1f}" width="{bar_w}" height="{height-margin_b-yy:.1f}" fill="{color}"/>')
            parts.append(f'<text x="{x0-2:.1f}" y="{yy-4:.1f}">{val:.2f}</text>')
        parts.append(f'<text x="{cx-34:.1f}" y="{height-margin_b+22}" transform="rotate(20 {cx-34:.1f},{height-margin_b+22})">{g}</text>')
    parts.append('<rect x="565" y="42" width="14" height="14" fill="#4477AA"/><text x="584" y="54">content origin</text>')
    parts.append('<rect x="565" y="64" width="14" height="14" fill="#CC6677"/><text x="584" y="76">expression origin</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    data_dir = Path("data/hart_race")
    linguistic = load_npz_dir(
        data_dir / "linguistic_features_no_syntax",
        ["content_features", "expression_features", "labels", "content_feature_names", "expression_feature_names"],
    )
    rst = load_npz_dir(data_dir / "rst_features", ["features", "labels"])

    labels_train = linguistic["train"]["labels"].astype(int)
    labels_test = linguistic["test"]["labels"].astype(int)
    content_names = [str(x) for x in linguistic["train"]["content_feature_names"]]
    expression_names = [str(x) for x in linguistic["train"]["expression_feature_names"]]

    feature_stats = []
    feature_stats.extend(
        feature_rows(
            linguistic["test"]["content_features"],
            content_names,
            labels_test,
            "entity_coherence_content",
        )
    )
    feature_stats.extend(
        feature_rows(
            linguistic["test"]["expression_features"],
            expression_names,
            labels_test,
            "style_expression",
        )
    )

    out_dir = Path("outputs/analysis")
    write_csv(out_dir / "dimension_evidence_feature_stats.csv", feature_stats)

    x_groups = {
        "entity/coherence": (
            linguistic["train"]["content_features"],
            linguistic["test"]["content_features"],
        ),
        "expression/style": (
            linguistic["train"]["expression_features"],
            linguistic["test"]["expression_features"],
        ),
        "RST discourse": (
            rst["train"]["features"],
            rst["test"]["features"],
        ),
        "entity+RST": (
            np.concatenate([linguistic["train"]["content_features"], rst["train"]["features"]], axis=1),
            np.concatenate([linguistic["test"]["content_features"], rst["test"]["features"]], axis=1),
        ),
        "all evidence": (
            np.concatenate(
                [
                    linguistic["train"]["content_features"],
                    rst["train"]["features"],
                    linguistic["train"]["expression_features"],
                ],
                axis=1,
            ),
            np.concatenate(
                [
                    linguistic["test"]["content_features"],
                    rst["test"]["features"],
                    linguistic["test"]["expression_features"],
                ],
                axis=1,
            ),
        ),
    }

    probe_rows = []
    for group, (x_train, x_test) in x_groups.items():
        for target, y_train, y_test in [
            ("content_origin", binary_labels(labels_train, "content"), binary_labels(labels_test, "content")),
            ("expression_origin", binary_labels(labels_train, "expression"), binary_labels(labels_test, "expression")),
        ]:
            m = probe_binary(x_train, y_train, x_test, y_test)
            probe_rows.append({"feature_group": group, "target": target, **m})
        m4 = probe_fourway(x_train, labels_train, x_test, labels_test)
        probe_rows.append({"feature_group": group, "target": "four_way", **m4})

    write_csv(out_dir / "dimension_evidence_group_probes.csv", probe_rows)
    write_probe_svg(out_dir / "dimension_evidence_group_probes.svg", probe_rows)

    top_content = sorted(
        feature_stats,
        key=lambda r: (r["content_auc_abs"] or 0.0),
        reverse=True,
    )[:12]
    top_expression = sorted(
        feature_stats,
        key=lambda r: (r["expression_auc_abs"] or 0.0),
        reverse=True,
    )[:12]
    summary = {
        "files": {
            "feature_stats": str(out_dir / "dimension_evidence_feature_stats.csv"),
            "group_probes": str(out_dir / "dimension_evidence_group_probes.csv"),
            "probe_svg": str(out_dir / "dimension_evidence_group_probes.svg"),
        },
        "top_content_origin_features": top_content,
        "top_expression_origin_features": top_expression,
    }
    (out_dir / "dimension_evidence_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary["files"], indent=2))
    print("\nTop content-origin features:")
    for row in top_content[:8]:
        print(row["group"], row["feature"], "auc_abs=", round(row["content_auc_abs"], 4), "d=", round(row["content_cohen_d"], 3))
    print("\nTop expression-origin features:")
    for row in top_expression[:8]:
        print(row["group"], row["feature"], "auc_abs=", round(row["expression_auc_abs"], 4), "d=", round(row["expression_cohen_d"], 3))


if __name__ == "__main__":
    main()
