from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


LABELS = ["HH", "HA", "AH", "AA"]
PROB_COLUMNS = ["prob_HH", "prob_HA", "prob_AH", "prob_AA"]


@dataclass
class SystemProbs:
    name: str
    weights: dict[str, float]
    dev: np.ndarray
    test: np.ndarray


def load_prediction_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = []
    probs = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            raw.append(LABELS.index(row["gold_4way"]))
            probs.append([float(row[col]) for col in PROB_COLUMNS])
    arr = np.asarray(probs, dtype=np.float64)
    arr = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1e-12)
    return np.asarray(raw, dtype=np.int64), arr


def load_run(run: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dev_raw, dev = load_prediction_csv(Path("outputs") / run / "eval" / "eval_dev_predictions.csv")
    test_raw, test = load_prediction_csv(Path("outputs") / run / "eval" / "eval_test_predictions.csv")
    return dev_raw, dev, test_raw, test


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row}) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as f:
        if not keys:
            return
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def tpr_at_fpr(y_true: np.ndarray, score: np.ndarray, max_fpr: float = 0.01) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, score)
    ok = np.where(fpr <= max_fpr)[0]
    return float(tpr[ok].max()) if len(ok) else 0.0


def evaluate(raw: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    onehot = np.eye(4)[raw]
    class_tpr = {
        label.lower(): tpr_at_fpr((raw == idx).astype(np.int64), probs[:, idx])
        for idx, label in enumerate(LABELS)
    }
    return {
        "macro_auroc": float(roc_auc_score(onehot, probs, average="macro", multi_class="ovr")),
        "macro_f1": float(f1_score(raw, pred, average="macro", zero_division=0)),
        "avg_tpr_at_1pct_fpr": float(np.mean(list(class_tpr.values()))),
        **{f"{key}_tpr_at_1pct_fpr": value for key, value in class_tpr.items()},
    }


def normalize(probs: np.ndarray) -> np.ndarray:
    return probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)


def blend(weighted: list[tuple[str, float, np.ndarray]]) -> np.ndarray:
    arr = sum(weight * probs for _, weight, probs in weighted)
    return normalize(arr)


def load_systems(runs: list[str], named_fusions: dict[str, dict[str, float]]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    dev_raw_ref = None
    test_raw_ref = None
    dev_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}
    for run in runs:
        if not (Path("outputs") / run / "eval" / "eval_dev_predictions.csv").exists():
            continue
        dev_raw, dev, test_raw, test = load_run(run)
        dev_raw_ref = dev_raw if dev_raw_ref is None else dev_raw_ref
        test_raw_ref = test_raw if test_raw_ref is None else test_raw_ref
        if not np.array_equal(dev_raw_ref, dev_raw):
            raise ValueError(f"Dev order mismatch: {run}")
        if not np.array_equal(test_raw_ref, test_raw):
            raise ValueError(f"Test order mismatch: {run}")
        dev_probs[run] = dev
        test_probs[run] = test
    for name, weights in named_fusions.items():
        if not all(run in dev_probs for run in weights):
            continue
        dev_probs[name] = blend([(run, weight, dev_probs[run]) for run, weight in weights.items()])
        test_probs[name] = blend([(run, weight, test_probs[run]) for run, weight in weights.items()])
    assert dev_raw_ref is not None and test_raw_ref is not None
    return dev_raw_ref, test_raw_ref, dev_probs, test_probs


def generate_fusions(
    dev_probs: dict[str, np.ndarray],
    test_probs: dict[str, np.ndarray],
    priority_runs: list[str],
    *,
    step: float = 0.05,
) -> list[SystemProbs]:
    systems: list[SystemProbs] = []
    for run in priority_runs:
        if run in dev_probs:
            systems.append(SystemProbs(run, {run: 1.0}, dev_probs[run], test_probs[run]))
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    for i, left in enumerate(priority_runs):
        for right in priority_runs[i + 1 :]:
            if left not in dev_probs or right not in dev_probs:
                continue
            for w in grid:
                weights = {left: float(w), right: float(1.0 - w)}
                name = f"pair::{left}::{right}::{w:.2f}"
                systems.append(
                    SystemProbs(
                        name,
                        {k: v for k, v in weights.items() if v > 0},
                        blend([(left, w, dev_probs[left]), (right, 1.0 - w, dev_probs[right])]),
                        blend([(left, w, test_probs[left]), (right, 1.0 - w, test_probs[right])]),
                    )
                )
    # Targeted triple for the known group/default fusion families.
    if len(priority_runs) >= 3:
        for a, b, c in [priority_runs[:3]]:
            if all(run in dev_probs for run in [a, b, c]):
                for wa in grid:
                    for wb in grid:
                        wc = 1.0 - wa - wb
                        if wc < -1e-9:
                            continue
                        weights = {a: float(wa), b: float(wb), c: float(wc)}
                        name = f"triple::{a}::{b}::{c}::{wa:.2f}::{wb:.2f}"
                        systems.append(
                            SystemProbs(
                                name,
                                {k: v for k, v in weights.items() if v > 0},
                                blend([(a, wa, dev_probs[a]), (b, wb, dev_probs[b]), (c, wc, dev_probs[c])]),
                                blend([(a, wa, test_probs[a]), (b, wb, test_probs[b]), (c, wc, test_probs[c])]),
                            )
                        )
    return systems


def calibrate(probs: np.ndarray, mode: str, ah_bias: float, aa_bias: float, delta: float, temp: float) -> np.ndarray:
    out = probs.copy()
    if mode == "none":
        return out
    if mode == "log_bias":
        logits = np.log(np.maximum(out, 1e-12))
        logits[:, 2] += ah_bias
        logits[:, 3] += aa_bias
        logits -= logits.max(axis=1, keepdims=True)
        return normalize(np.exp(logits))
    if mode == "ah_aa_boundary":
        pair_total = out[:, 2] + out[:, 3]
        logit = np.log(np.maximum(out[:, 2], 1e-12)) - np.log(np.maximum(out[:, 3], 1e-12))
        q_ah = 1.0 / (1.0 + np.exp(-((logit + delta) / temp)))
        out[:, 2] = pair_total * q_ah
        out[:, 3] = pair_total * (1.0 - q_ah)
        return normalize(out)
    raise ValueError(mode)


def candidate_calibrations() -> list[dict[str, float | str]]:
    cals: list[dict[str, float | str]] = [{"mode": "none", "ah_bias": 0.0, "aa_bias": 0.0, "delta": 0.0, "temp": 1.0}]
    for ah_bias in np.arange(-0.3, 0.31, 0.1):
        for aa_bias in np.arange(-0.3, 0.31, 0.1):
            cals.append({"mode": "log_bias", "ah_bias": float(ah_bias), "aa_bias": float(aa_bias), "delta": 0.0, "temp": 1.0})
    for delta in np.arange(-0.6, 0.61, 0.05):
        for temp in [0.8, 1.0, 1.2, 1.5]:
            cals.append({"mode": "ah_aa_boundary", "ah_bias": 0.0, "aa_bias": 0.0, "delta": float(delta), "temp": float(temp)})
    return cals


def objective(metrics: dict[str, float], floors: dict[str, float], mode: str) -> tuple[bool, float]:
    ok = all(metrics[key] >= value for key, value in floors.items())
    if mode == "hard_avg":
        score = metrics["avg_tpr_at_1pct_fpr"] + 0.05 * metrics["macro_f1"]
    elif mode == "hard_f1":
        score = metrics["macro_f1"] + 0.05 * metrics["avg_tpr_at_1pct_fpr"]
    else:
        score = (
            0.35 * metrics["avg_tpr_at_1pct_fpr"]
            + 0.25 * metrics["ah_tpr_at_1pct_fpr"]
            + 0.25 * metrics["aa_tpr_at_1pct_fpr"]
            + 0.15 * metrics["macro_f1"]
        )
    if not ok:
        shortfall = sum(max(0.0, value - metrics[key]) for key, value in floors.items())
        score -= 10.0 * shortfall
    return ok, float(score)


def select_system(
    name: str,
    protocol: str,
    raw_dev: np.ndarray,
    raw_test: np.ndarray,
    systems: list[SystemProbs],
    floors: dict[str, float],
    out_dir: Path,
) -> list[dict[str, Any]]:
    rows = []
    cals = candidate_calibrations()
    for mode in ["hard_avg", "hard_f1", "weighted"]:
        best = None
        screened = sorted(
            ((system, evaluate(raw_dev, system.dev)) for system in systems),
            key=lambda item: objective(item[1], floors, mode)[1],
            reverse=True,
        )[:40]
        for system, _ in screened:
            for cal in cals:
                dev_cal = calibrate(system.dev, **cal)
                dev_metrics = evaluate(raw_dev, dev_cal)
                ok, score = objective(dev_metrics, floors, mode)
                if best is None or score > best["score"]:
                    best = {
                        "system": system,
                        "calibration": cal,
                        "dev_metrics": dev_metrics,
                        "dev_constraints_met": ok,
                        "score": score,
                    }
        assert best is not None
        test_probs = calibrate(best["system"].test, **best["calibration"])
        test_metrics = evaluate(raw_test, test_probs)
        test_constraints_met = all(test_metrics[key] >= value for key, value in floors.items())
        row = {
            "experiment": name,
            "protocol": protocol,
            "selection_mode": mode,
            "selected_system": best["system"].name,
            "weights": json.dumps(best["system"].weights, sort_keys=True),
            "calibration": json.dumps(best["calibration"], sort_keys=True),
            "dev_selection_score": best["score"],
            "dev_constraints_met": best["dev_constraints_met"],
            "test_constraints_met": test_constraints_met,
            "sacrifices_aa": test_metrics["aa_tpr_at_1pct_fpr"] < floors["aa_tpr_at_1pct_fpr"],
            **{f"dev_{k}": v for k, v in best["dev_metrics"].items()},
            **test_metrics,
        }
        rows.append(row)
        pred_rows = []
        pred = test_probs.argmax(axis=1)
        for idx, (gold, probs) in enumerate(zip(raw_test, test_probs)):
            pred_rows.append(
                {
                    "index": idx,
                    "gold_4way": LABELS[int(gold)],
                    "pred_4way": LABELS[int(pred[idx])],
                    **{f"prob_{label}": float(probs[label_idx]) for label_idx, label in enumerate(LABELS)},
                }
            )
        pred_path = out_dir / f"{name}_{mode}_predictions.csv"
        write_csv(pred_path, pred_rows)
        row["predictions_csv"] = str(pred_path)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="outputs/analysis")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    command_line = " ".join(sys.argv)

    group_runs = [
        "race_group_dualencoder_roberta_base_no_syntax_aa_rank_seed42",
        "race_group_dualencoder_roberta_base_no_syntax_aa_rank_seed43",
        "race_group_dualencoder_roberta_base_no_syntax_aa_rank_seed44",
        "race_group_entitytext_roberta_base_no_syntax_aa_rank_seed43",
        "race_group_entitytext_roberta_base_no_syntax_aa_rank_seed44",
        "race_group_gated_roberta_base_no_syntax_aa_rank_seed42",
        "race_group_gated_roberta_base_no_syntax_aa_rank_seed43",
        "race_group_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed42",
    ]
    group_named = {
        "group_prev_safe_macro_f1": {
            "race_group_dualencoder_roberta_base_no_syntax_aa_rank_seed42": 0.25,
            "race_group_dualencoder_roberta_base_no_syntax_aa_rank_seed43": 0.25,
            "race_group_entitytext_roberta_base_no_syntax_aa_rank_seed44": 0.50,
        },
        "group_prev_ah_weighted": {
            "race_group_dualencoder_roberta_base_no_syntax_aa_rank_seed43": 0.07626641322562332,
            "race_group_dualencoder_roberta_base_no_syntax_aa_rank_seed44": 0.6554779712788538,
            "race_group_entitytext_roberta_base_no_syntax_aa_rank_seed44": 0.2682556154955229,
        },
    }
    group_dev_raw, group_test_raw, group_dev_probs, group_test_probs = load_systems(group_runs, group_named)
    group_priority = [
        "group_prev_safe_macro_f1",
        "group_prev_ah_weighted",
        "race_group_dualencoder_roberta_base_no_syntax_aa_rank_seed44",
        "race_group_dualencoder_roberta_base_no_syntax_aa_rank_seed43",
        "race_group_entitytext_roberta_base_no_syntax_aa_rank_seed44",
        "race_group_entitytext_roberta_base_no_syntax_aa_rank_seed43",
        "race_group_gated_roberta_base_no_syntax_aa_rank_seed43",
        "race_group_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed42",
    ]
    group_systems = generate_fusions(group_dev_probs, group_test_probs, group_priority)
    p0_rows = select_system(
        "p0_group_ah_aa_targeted",
        "group-aware",
        group_dev_raw,
        group_test_raw,
        group_systems,
        {
            "ah_tpr_at_1pct_fpr": 0.75,
            "aa_tpr_at_1pct_fpr": 0.74,
            "avg_tpr_at_1pct_fpr": 0.85,
        },
        out_dir,
    )

    default_runs = [
        "race_dualencoder_roberta_base_no_syntax_aa_rank_seed42",
        "race_dualencoder_roberta_base_no_syntax_aa_rank_seed43",
        "race_dualencoder_roberta_base_no_syntax_aa_rank_seed44",
        "race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed42",
        "race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed44",
        "race_dualencoder_roberta_base_no_syntax_aa_rank_expr_w15_seed42",
        "race_entitytext_roberta_base_no_syntax_aa_rank_seed42",
        "race_entitytext_roberta_base_no_syntax_aa_rank_seed43",
        "race_entitytext_roberta_base_no_syntax_aa_rank_seed44",
    ]
    default_named = {
        "default_prev_final": {
            "race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed44": 0.373344989389633,
            "race_dualencoder_roberta_base_no_syntax_aa_rank_expr_w15_seed42": 0.43913040261546477,
            "race_entitytext_roberta_base_no_syntax_aa_rank_seed42": 0.18752460799490228,
        }
    }
    default_dev_raw, default_test_raw, default_dev_probs, default_test_probs = load_systems(default_runs, default_named)
    default_priority = [
        "default_prev_final",
        "race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed44",
        "race_dualencoder_roberta_base_no_syntax_aa_rank_expr_w15_seed42",
        "race_entitytext_roberta_base_no_syntax_aa_rank_seed42",
        "race_entitytext_roberta_base_no_syntax_aa_rank_seed43",
        "race_dualencoder_roberta_base_no_syntax_aa_rank_seed42",
    ]
    default_systems = generate_fusions(default_dev_probs, default_test_probs, default_priority)
    p1_rows = select_system(
        "p1_default_ah_aa_targeted",
        "HART-RC exact",
        default_dev_raw,
        default_test_raw,
        default_systems,
        {
            "ah_tpr_at_1pct_fpr": 0.80,
            "aa_tpr_at_1pct_fpr": 0.77,
            "avg_tpr_at_1pct_fpr": 0.86,
        },
        out_dir,
    )

    all_rows = p0_rows + p1_rows
    for row in all_rows:
        row["command_line"] = command_line
    write_csv(out_dir / "targeted_ah_aa_calibration_summary.csv", all_rows)
    write_json(out_dir / "targeted_ah_aa_calibration_summary.json", all_rows)
    negative = [
        {
            "experiment": "P0 group-aware AH/AA balanced calibration",
            "result": "success" if any(row["experiment"].startswith("p0") and row["test_constraints_met"] for row in all_rows) else "failed_target",
            "note": "Target requires AH>=0.75, AA>=0.74, Avg>=0.85 on test after dev-only selection.",
        },
        {
            "experiment": "P1 default HART-RC final fusion",
            "result": "success" if any(row["experiment"].startswith("p1") and row["test_constraints_met"] for row in all_rows) else "failed_target",
            "note": "Target requires AH>=0.80, AA>=0.77, Avg>=0.86 on test after dev-only selection.",
        },
    ]
    write_json(out_dir / "targeted_ah_aa_negative_results.json", negative)


if __name__ == "__main__":
    main()
