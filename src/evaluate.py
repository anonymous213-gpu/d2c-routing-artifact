"""
Unified HART evaluation entry point.

Usage:
    python -m src.evaluate --config configs/hart_race_gated_roberta_base_no_syntax_aa_rank_seed42.yaml --ckpt outputs/race_gated_roberta_base_no_syntax_aa_rank_seed42/best.pt

For a 4-logit checkpoint, one forward pass produces:
    - Level-1 / Level-2 / Level-3 official binary metrics
    - HH / HA / AH / AA four-way diagnostic metrics

For a legacy 2-logit checkpoint, the command remains compatible and evaluates the
binary task named by the config. Four-way diagnostics are skipped because a
2-logit model cannot distinguish HA/AH/AA.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.dataset_hart import HARTDataset
from src.model import (
    FlatFeatureClassifier,
    TextOnlyClassifier,
    TwoDimensionalAdapterFeatureClassifier,
    TwoDimensionalBucketFeatureClassifier,
    TwoDimensionalCalibratedFactorizedFeatureClassifier,
    TwoDimensionalConcatCompositionFeatureClassifier,
    TwoDimensionalDisentangledFeatureClassifier,
    TwoDimensionalDualEncoderFeatureClassifier,
    TwoDimensionalDualEncoderEntityTextFeatureClassifier,
    TwoDimensionalEntityBucketFeatureClassifier,
    TwoDimensionalEntityTokenFusionFeatureClassifier,
    TwoDimensionalEntityTextFeatureClassifier,
    TwoDimensionalFactorizedFeatureClassifier,
    TwoDimensionalFeatureClassifier,
    TwoDimensionalFixedAverageFeatureClassifier,
    TwoDimensionalClassifier,
    TwoDimensionalRstClassifier,
    TwoDimensionalRstContentOnlyClassifier,
)


LABEL_NAMES = ["HH", "HA", "AH", "AA"]
TASK_DEFS = {
    "l1": {
        "name": "Level-1",
        "positive_types": [1, 2, 3],
        "description": "Any AI involvement",
    },
    "l2": {
        "name": "Level-2",
        "positive_types": [2, 3],
        "description": "AI-generated content",
    },
    "l3": {
        "name": "Level-3",
        "positive_types": [3],
        "description": "Fully AI-generated",
    },
}


def load_config(path: str) -> dict:
    base_path = Path(path).parent / "base.yaml"
    cfg = {}
    if base_path.exists():
        with open(base_path, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f))
    with open(path, encoding="utf-8") as f:
        cfg.update(yaml.safe_load(f))
    return cfg


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def infer_checkpoint_type(state_dict: dict) -> tuple[str, int]:
    if "flat_feature_marker" in state_dict:
        return "stage3_flat_feature_four_way", 4
    if "fixed_average_marker" in state_dict:
        return "stage3_fixed_average_feature_two_dimensional", 4
    if "concat_composition_marker" in state_dict:
        return "stage3_concat_composition_feature_two_dimensional", 4
    if "bucket_feature_marker" in state_dict:
        return "stage3_bucket_feature_two_dimensional", 4
    if "entity_bucket_feature_marker" in state_dict:
        return "stage3_entity_bucket_feature_two_dimensional", 4
    if "entity_token_fusion_marker" in state_dict:
        return "stage3_entity_token_fusion_two_dimensional", 4
    if "entity_text_feature_marker" in state_dict:
        return "stage3_entity_text_feature_two_dimensional", 4
    if "adapter_feature_marker" in state_dict:
        return "stage3_adapter_feature_two_dimensional", 4
    if "dual_encoder_feature_marker" in state_dict:
        return "stage3_dual_encoder_feature_two_dimensional", 4
    if "dual_entity_text_feature_marker" in state_dict:
        return "stage3_dual_encoder_entity_text_feature_two_dimensional", 4
    if "disentangled_marker" in state_dict:
        return "stage3_disentangled_feature_two_dimensional", 4
    if "factorized_residual_classifier.weight" in state_dict:
        return "stage3_calibrated_factorized_feature_two_dimensional", 4
    if "factorized_marker" in state_dict:
        return "stage3_factorized_feature_two_dimensional", 4
    if (
        "content_feature_projector.1.weight" in state_dict
        or "expression_feature_projector.1.weight" in state_dict
    ):
        return "stage3_routed_feature_two_dimensional", 4
    if "rst_projector.1.weight" in state_dict:
        expression_width = int(state_dict["expression_head.weight"].shape[1])
        content_width = int(state_dict["content_head.weight"].shape[1])
        if content_width > expression_width:
            return "stage3_rst_content_only_two_dimensional", 4
        return "stage3_rst_two_dimensional", 4
    if "joint_classifier.weight" in state_dict:
        return "stage2_two_dimensional", 4
    classifier_weight = state_dict.get("classifier.weight")
    if classifier_weight is None:
        raise KeyError(
            "Checkpoint does not contain classifier.weight or joint_classifier.weight; "
            "cannot infer model type."
        )
    return "single_head", int(classifier_weight.shape[0])


def labels_for_task(raw_labels: np.ndarray, task: str) -> np.ndarray:
    positives = set(TASK_DEFS[task]["positive_types"])
    return np.array([1 if int(label) in positives else 0 for label in raw_labels], dtype=np.int64)


def score_for_task_from_4way(probs_4way: np.ndarray, task: str) -> np.ndarray:
    positive_types = TASK_DEFS[task]["positive_types"]
    return probs_4way[:, positive_types].sum(axis=1)


def feature_specs_for_split(cfg: dict, split: str) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    content_specs = []
    expression_specs = []
    if cfg.get("use_rst_features", False):
        content_specs.append((Path(cfg["rst_feature_dir"]) / f"{split}.npz", "features"))
    if cfg.get("use_linguistic_content_features", False):
        content_specs.append((Path(cfg["linguistic_feature_dir"]) / f"{split}.npz", "content_features"))
    if cfg.get("use_linguistic_expression_features", False):
        expression_specs.append((Path(cfg["linguistic_feature_dir"]) / f"{split}.npz", "expression_features"))
    return content_specs, expression_specs


def bucket_specs_for_split(cfg: dict, split: str) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    bucket_dir = cfg.get("bucket_feature_dir")
    if not bucket_dir:
        return [], []
    bucket_path = Path(bucket_dir) / f"{split}.npz"
    content_specs = [(bucket_path, "content_bucket_ids")] if cfg.get("use_content_bucket_features", True) else []
    expression_specs = (
        [(bucket_path, "expression_bucket_ids")]
        if cfg.get("use_expression_bucket_features", True)
        else []
    )
    return content_specs, expression_specs


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.05) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = tpr[fpr <= max_fpr]
    if len(valid) == 0:
        return 0.0
    return float(valid.max())


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    y_pred = (y_score >= 0.5).astype(np.int64)
    positives = int(y_true.sum())
    negatives = int(len(y_true) - positives)
    metrics = {
        "positive_count": positives,
        "negative_count": negatives,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tpr_at_5pct_fpr": tpr_at_fpr(y_true, y_score, max_fpr=0.05),
    }
    metrics["auroc"] = (
        float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else None
    )
    return metrics


def four_way_ranking_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_onehot = np.eye(len(LABEL_NAMES), dtype=np.int64)[y_true]
    per_class_tpr = {}
    for class_id, label_name in enumerate(LABEL_NAMES):
        per_class_tpr[label_name] = tpr_at_fpr(y_onehot[:, class_id], probs[:, class_id], max_fpr=0.01)
    values = [value for value in per_class_tpr.values() if value is not None]
    macro_tpr = float(np.mean(values)) if values else None
    aa_tpr = per_class_tpr.get("AA")
    ai_values = [
        per_class_tpr[label_name]
        for label_name in ("HA", "AH", "AA")
        if per_class_tpr.get(label_name) is not None
    ]
    ai_macro_tpr = float(np.mean(ai_values)) if ai_values else macro_tpr
    ha_tpr = per_class_tpr.get("HA")
    ah_tpr = per_class_tpr.get("AH")
    ha_ah_aa_weighted = (
        float(0.25 * ha_tpr + 0.25 * ah_tpr + 0.5 * aa_tpr)
        if ha_tpr is not None and ah_tpr is not None and aa_tpr is not None
        else ai_macro_tpr
    )
    hh_tpr = per_class_tpr.get("HH")
    ah_weighted_macro = (
        float(0.5 * macro_tpr + 0.5 * ah_tpr)
        if macro_tpr is not None and ah_tpr is not None
        else macro_tpr
    )
    ah_mixed_weighted = (
        float(0.10 * hh_tpr + 0.25 * ha_tpr + 0.35 * ah_tpr + 0.30 * aa_tpr)
        if all(value is not None for value in [hh_tpr, ha_tpr, ah_tpr, aa_tpr])
        else macro_tpr
    )
    return {
        "macro_auroc_ovr": float(
            roc_auc_score(y_onehot, probs, average="macro", multi_class="ovr")
        ),
        "macro_tpr_at_1pct_fpr": macro_tpr,
        "ai_macro_tpr_at_1pct_fpr": ai_macro_tpr,
        "ha_ah_aa_weighted_tpr_at_1pct_fpr": ha_ah_aa_weighted,
        "ah_weighted_macro_tpr_at_1pct_fpr": ah_weighted_macro,
        "ah_mixed_weighted_tpr_at_1pct_fpr": ah_mixed_weighted,
        "min_tpr_at_1pct_fpr": float(min(values)) if values else None,
        "aa_weighted_macro_tpr_at_1pct_fpr": (
            float(0.5 * macro_tpr + 0.5 * aa_tpr)
            if macro_tpr is not None and aa_tpr is not None
            else macro_tpr
        ),
        "per_class_tpr_at_1pct_fpr": per_class_tpr,
    }


def four_way_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None = None) -> dict:
    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist(),
        "per_class": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2, 3],
            target_names=LABEL_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }
    if probs is not None and len(np.unique(y_true)) == len(LABEL_NAMES):
        metrics.update(four_way_ranking_metrics(y_true, probs))
    return metrics


def collect_predictions(cfg: dict, ckpt_path: str, split: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(ckpt_path, map_location=device)
    model_type, num_labels = infer_checkpoint_type(state_dict)

    local_files_only = cfg.get("local_files_only", True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], local_files_only=local_files_only)
    data_dir = Path(cfg["data_dir"])
    split_file = cfg[f"{split}_file"]
    rst_feature_dir = cfg.get("rst_feature_dir")
    use_rst = model_type.startswith("stage3_rst") or bool(cfg.get("use_rst_features", False))
    use_bucket_feature_model = model_type == "stage3_bucket_feature_two_dimensional"
    use_entity_bucket_feature_model = model_type == "stage3_entity_bucket_feature_two_dimensional"
    use_entity_token_fusion_model = model_type == "stage3_entity_token_fusion_two_dimensional"
    use_entity_text_model = model_type == "stage3_entity_text_feature_two_dimensional"
    use_flat_feature_model = model_type == "stage3_flat_feature_four_way"
    use_adapter_feature_model = model_type == "stage3_adapter_feature_two_dimensional"
    use_dual_encoder_feature_model = model_type == "stage3_dual_encoder_feature_two_dimensional"
    use_fixed_average_composition_model = model_type == "stage3_fixed_average_feature_two_dimensional"
    use_concat_composition_model = model_type == "stage3_concat_composition_feature_two_dimensional"
    use_dual_encoder_entity_text_model = (
        model_type == "stage3_dual_encoder_entity_text_feature_two_dimensional"
    )
    use_feature_model = model_type in {
        "stage3_disentangled_feature_two_dimensional",
        "stage3_routed_feature_two_dimensional",
        "stage3_factorized_feature_two_dimensional",
        "stage3_calibrated_factorized_feature_two_dimensional",
    }
    uses_continuous_features = (
        use_feature_model
        or use_flat_feature_model
        or use_entity_bucket_feature_model
        or use_entity_token_fusion_model
        or use_entity_text_model
        or use_adapter_feature_model
        or use_dual_encoder_feature_model
        or use_dual_encoder_entity_text_model
        or use_fixed_average_composition_model
        or use_concat_composition_model
    )
    uses_content_text = use_entity_text_model or use_dual_encoder_entity_text_model
    content_feature_specs, expression_feature_specs = (
        feature_specs_for_split(cfg, split) if uses_continuous_features else (None, None)
    )
    content_bucket_specs, expression_bucket_specs = (
        bucket_specs_for_split(cfg, split)
        if (use_bucket_feature_model or use_entity_bucket_feature_model or use_entity_token_fusion_model)
        else (None, None)
    )
    dataset = HARTDataset(
        data_dir / split_file,
        tokenizer,
        cfg["task"],
        cfg["max_length"],
        return_text=True,
        rst_features_path=Path(rst_feature_dir) / f"{split}.npz" if use_rst and not uses_continuous_features else None,
        content_feature_specs=content_feature_specs,
        expression_feature_specs=expression_feature_specs,
        content_bucket_specs=content_bucket_specs,
        expression_bucket_specs=expression_bucket_specs,
        content_text_path=(
            Path(cfg["content_text_dir"]) / f"{split}.tsv" if uses_content_text else None
        ),
        content_text_max_length=cfg.get("content_text_max_length", 128),
    )
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    if model_type == "stage3_flat_feature_four_way":
        content_feature_dim = int(dataset.content_feature_dim)
        expression_feature_dim = int(dataset.expression_feature_dim)
        feature_hidden = cfg.get("flat_feature_hidden", 256)
        if "feature_projector.1.weight" in state_dict:
            feature_weight = state_dict["feature_projector.1.weight"]
            feature_hidden = int(feature_weight.shape[0])
            total_feature_dim = int(feature_weight.shape[1])
            if content_feature_dim + expression_feature_dim != total_feature_dim:
                expression_feature_dim = total_feature_dim - content_feature_dim
        model = FlatFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=content_feature_dim,
            expression_feature_dim=expression_feature_dim,
            feature_hidden=feature_hidden,
            local_files_only=local_files_only,
        )
    elif model_type == "stage3_bucket_feature_two_dimensional":
        content_bucket_count = 0
        expression_bucket_count = 0
        bucket_embed_dim = cfg.get("bucket_embed_dim", 32)
        content_feature_hidden = cfg.get("content_feature_hidden", 128)
        expression_feature_hidden = cfg.get("expression_feature_hidden", 64)
        if "content_bucket_encoder.feature_embedding.weight" in state_dict:
            weight = state_dict["content_bucket_encoder.feature_embedding.weight"]
            content_bucket_count = int(weight.shape[0])
            bucket_embed_dim = int(weight.shape[1])
        if "content_bucket_encoder.bucket_embedding.weight" in state_dict:
            num_feature_buckets = int(state_dict["content_bucket_encoder.bucket_embedding.weight"].shape[0])
        else:
            num_feature_buckets = cfg.get("num_feature_buckets", 8)
        if "content_bucket_encoder.output.0.weight" in state_dict:
            content_feature_hidden = int(state_dict["content_bucket_encoder.output.0.weight"].shape[0])
        if "expression_bucket_encoder.feature_embedding.weight" in state_dict:
            weight = state_dict["expression_bucket_encoder.feature_embedding.weight"]
            expression_bucket_count = int(weight.shape[0])
            bucket_embed_dim = int(weight.shape[1])
        if "expression_bucket_encoder.output.0.weight" in state_dict:
            expression_feature_hidden = int(state_dict["expression_bucket_encoder.output.0.weight"].shape[0])
        joint_hidden = cfg.get("joint_hidden", 256)
        joint_weight = state_dict.get("content_joint_projector.1.weight")
        if joint_weight is not None:
            joint_hidden = int(joint_weight.shape[0])
        model = TwoDimensionalBucketFeatureClassifier(
            cfg["model_name"],
            content_bucket_feature_count=content_bucket_count,
            expression_bucket_feature_count=expression_bucket_count,
            num_feature_buckets=num_feature_buckets,
            bucket_embed_dim=bucket_embed_dim,
            content_feature_hidden=content_feature_hidden,
            expression_feature_hidden=expression_feature_hidden,
            joint_hidden=joint_hidden,
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            local_files_only=local_files_only,
        )
    elif model_type == "stage3_entity_bucket_feature_two_dimensional":
        content_feature_dim = 0
        content_feature_hidden = cfg.get("content_feature_hidden", 128)
        expression_feature_dim = 0
        expression_feature_hidden = cfg.get("expression_feature_hidden", 64)
        entity_bucket_count = 0
        entity_bucket_hidden = cfg.get("entity_bucket_hidden", 128)
        bucket_embed_dim = cfg.get("bucket_embed_dim", 32)
        bucket_tokens_per_feature = cfg.get("bucket_tokens_per_feature", 4)
        if "content_feature_projector.1.weight" in state_dict:
            weight = state_dict["content_feature_projector.1.weight"]
            content_feature_hidden = int(weight.shape[0])
            content_feature_dim = int(weight.shape[1])
        if "expression_feature_projector.1.weight" in state_dict:
            weight = state_dict["expression_feature_projector.1.weight"]
            expression_feature_hidden = int(weight.shape[0])
            expression_feature_dim = int(weight.shape[1])
        if "entity_bucket_encoder.bucket_tokens" in state_dict:
            bucket_weight = state_dict["entity_bucket_encoder.bucket_tokens"]
            entity_bucket_count = int(bucket_weight.shape[0])
            num_feature_buckets = int(bucket_weight.shape[1])
            bucket_tokens_per_feature = int(bucket_weight.shape[2])
            bucket_embed_dim = int(bucket_weight.shape[3])
        else:
            num_feature_buckets = cfg.get("num_feature_buckets", 8)
        if "entity_bucket_encoder.output.0.weight" in state_dict:
            entity_bucket_hidden = int(state_dict["entity_bucket_encoder.output.0.weight"].shape[0])
        joint_hidden = cfg.get("joint_hidden", 256)
        joint_weight = state_dict.get("content_joint_projector.1.weight")
        if joint_weight is not None:
            joint_hidden = int(joint_weight.shape[0])
        model = TwoDimensionalEntityBucketFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=content_feature_dim,
            expression_feature_dim=expression_feature_dim,
            entity_bucket_feature_count=entity_bucket_count,
            num_feature_buckets=num_feature_buckets,
            bucket_tokens_per_feature=bucket_tokens_per_feature,
            bucket_embed_dim=bucket_embed_dim,
            content_feature_hidden=content_feature_hidden,
            expression_feature_hidden=expression_feature_hidden,
            entity_bucket_hidden=entity_bucket_hidden,
            joint_hidden=joint_hidden,
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            local_files_only=local_files_only,
        )
    elif model_type == "stage3_entity_token_fusion_two_dimensional":
        content_feature_dim = 0
        content_feature_hidden = cfg.get("content_feature_hidden", 128)
        expression_feature_dim = 0
        expression_feature_hidden = cfg.get("expression_feature_hidden", 64)
        entity_bucket_count = 0
        bucket_tokens_per_feature = cfg.get("bucket_tokens_per_feature", 1)
        if "content_feature_projector.1.weight" in state_dict:
            weight = state_dict["content_feature_projector.1.weight"]
            content_feature_hidden = int(weight.shape[0])
            content_feature_dim = int(weight.shape[1])
        if "expression_feature_projector.1.weight" in state_dict:
            weight = state_dict["expression_feature_projector.1.weight"]
            expression_feature_hidden = int(weight.shape[0])
            expression_feature_dim = int(weight.shape[1])
        if "entity_token_encoder.bucket_tokens" in state_dict:
            bucket_weight = state_dict["entity_token_encoder.bucket_tokens"]
            entity_bucket_count = int(bucket_weight.shape[0])
            num_feature_buckets = int(bucket_weight.shape[1])
            bucket_tokens_per_feature = int(bucket_weight.shape[2])
        else:
            num_feature_buckets = cfg.get("num_feature_buckets", 8)
        joint_hidden = cfg.get("joint_hidden", 256)
        joint_weight = state_dict.get("content_joint_projector.1.weight")
        if joint_weight is not None:
            joint_hidden = int(joint_weight.shape[0])
        model = TwoDimensionalEntityTokenFusionFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=content_feature_dim,
            expression_feature_dim=expression_feature_dim,
            entity_bucket_feature_count=entity_bucket_count,
            num_feature_buckets=num_feature_buckets,
            bucket_tokens_per_feature=bucket_tokens_per_feature,
            content_feature_hidden=content_feature_hidden,
            expression_feature_hidden=expression_feature_hidden,
            joint_hidden=joint_hidden,
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            local_files_only=local_files_only,
        )
    elif model_type == "stage3_entity_text_feature_two_dimensional":
        content_feature_dim = 0
        content_feature_hidden = cfg.get("content_feature_hidden", 128)
        expression_feature_dim = 0
        expression_feature_hidden = cfg.get("expression_feature_hidden", 64)
        entity_text_hidden = cfg.get("entity_text_hidden", 128)
        if "content_feature_projector.1.weight" in state_dict:
            weight = state_dict["content_feature_projector.1.weight"]
            content_feature_hidden = int(weight.shape[0])
            content_feature_dim = int(weight.shape[1])
        if "expression_feature_projector.1.weight" in state_dict:
            weight = state_dict["expression_feature_projector.1.weight"]
            expression_feature_hidden = int(weight.shape[0])
            expression_feature_dim = int(weight.shape[1])
        if "entity_text_projector.1.weight" in state_dict:
            entity_text_hidden = int(state_dict["entity_text_projector.1.weight"].shape[0])
        joint_hidden = cfg.get("joint_hidden", 256)
        joint_weight = state_dict.get("content_joint_projector.1.weight")
        if joint_weight is not None:
            joint_hidden = int(joint_weight.shape[0])
        model = TwoDimensionalEntityTextFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=content_feature_dim,
            expression_feature_dim=expression_feature_dim,
            content_feature_hidden=content_feature_hidden,
            expression_feature_hidden=expression_feature_hidden,
            entity_text_hidden=entity_text_hidden,
            joint_hidden=joint_hidden,
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            entity_text_encoder_mode=cfg.get("entity_text_encoder_mode", "shared"),
            freeze_entity_text_encoder=cfg.get("freeze_entity_text_encoder", False),
            local_files_only=local_files_only,
        )
    elif model_type in {
        "stage3_disentangled_feature_two_dimensional",
        "stage3_routed_feature_two_dimensional",
        "stage3_factorized_feature_two_dimensional",
        "stage3_calibrated_factorized_feature_two_dimensional",
        "stage3_adapter_feature_two_dimensional",
        "stage3_dual_encoder_feature_two_dimensional",
        "stage3_dual_encoder_entity_text_feature_two_dimensional",
        "stage3_fixed_average_feature_two_dimensional",
        "stage3_concat_composition_feature_two_dimensional",
    }:
        content_feature_dim = 0
        content_feature_hidden = cfg.get("content_feature_hidden", 128)
        expression_feature_dim = 0
        expression_feature_hidden = cfg.get("expression_feature_hidden", 64)
        if "content_feature_projector.1.weight" in state_dict:
            weight = state_dict["content_feature_projector.1.weight"]
            content_feature_hidden = int(weight.shape[0])
            content_feature_dim = int(weight.shape[1])
        if "expression_feature_projector.1.weight" in state_dict:
            weight = state_dict["expression_feature_projector.1.weight"]
            expression_feature_hidden = int(weight.shape[0])
            expression_feature_dim = int(weight.shape[1])
        if model_type == "stage3_disentangled_feature_two_dimensional":
            model_cls = TwoDimensionalDisentangledFeatureClassifier
        elif model_type == "stage3_adapter_feature_two_dimensional":
            model_cls = TwoDimensionalAdapterFeatureClassifier
        elif model_type == "stage3_dual_encoder_feature_two_dimensional":
            model_cls = TwoDimensionalDualEncoderFeatureClassifier
        elif model_type == "stage3_dual_encoder_entity_text_feature_two_dimensional":
            model_cls = TwoDimensionalDualEncoderEntityTextFeatureClassifier
        elif model_type == "stage3_fixed_average_feature_two_dimensional":
            model_cls = TwoDimensionalFixedAverageFeatureClassifier
        elif model_type == "stage3_concat_composition_feature_two_dimensional":
            model_cls = TwoDimensionalConcatCompositionFeatureClassifier
        elif model_type == "stage3_calibrated_factorized_feature_two_dimensional":
            model_cls = TwoDimensionalCalibratedFactorizedFeatureClassifier
        elif model_type == "stage3_factorized_feature_two_dimensional":
            model_cls = TwoDimensionalFactorizedFeatureClassifier
        else:
            model_cls = TwoDimensionalFeatureClassifier
        model_kwargs = {
            "content_feature_dim": content_feature_dim,
            "expression_feature_dim": expression_feature_dim,
            "content_feature_hidden": content_feature_hidden,
            "expression_feature_hidden": expression_feature_hidden,
            "local_files_only": local_files_only,
        }
        if model_type in {
            "stage3_disentangled_feature_two_dimensional",
            "stage3_adapter_feature_two_dimensional",
            "stage3_dual_encoder_feature_two_dimensional",
            "stage3_dual_encoder_entity_text_feature_two_dimensional",
            "stage3_fixed_average_feature_two_dimensional",
            "stage3_concat_composition_feature_two_dimensional",
        }:
            joint_weight = state_dict.get("content_joint_projector.1.weight")
            if joint_weight is not None:
                model_kwargs["joint_hidden"] = int(joint_weight.shape[0])
            model_kwargs["adversarial_lambda"] = cfg.get("adversarial_lambda", 1.0)
        if model_type == "stage3_adapter_feature_two_dimensional":
            adapter_weight = state_dict.get("content_adapter.layers.1.weight")
            if adapter_weight is not None:
                model_kwargs["adapter_hidden"] = int(adapter_weight.shape[0])
        if model_type == "stage3_dual_encoder_entity_text_feature_two_dimensional":
            entity_weight = state_dict.get("entity_text_projector.1.weight")
            if entity_weight is not None:
                model_kwargs["entity_text_hidden"] = int(entity_weight.shape[0])
        if model_type == "stage3_calibrated_factorized_feature_two_dimensional":
            model_kwargs["residual_scale"] = cfg.get("factorized_residual_scale", 0.5)
        model = model_cls(cfg["model_name"], **model_kwargs)
    elif model_type == "stage3_rst_content_only_two_dimensional":
        rst_weight = state_dict["rst_projector.1.weight"]
        model = TwoDimensionalRstContentOnlyClassifier(
            cfg["model_name"],
            rst_dim=int(rst_weight.shape[1]),
            rst_hidden=int(rst_weight.shape[0]),
            local_files_only=local_files_only,
        )
    elif model_type == "stage3_rst_two_dimensional":
        rst_weight = state_dict["rst_projector.1.weight"]
        model = TwoDimensionalRstClassifier(
            cfg["model_name"],
            rst_dim=int(rst_weight.shape[1]),
            rst_hidden=int(rst_weight.shape[0]),
            local_files_only=local_files_only,
        )
    elif model_type == "stage2_two_dimensional":
        model = TwoDimensionalClassifier(
            cfg["model_name"],
            local_files_only=local_files_only,
        )
    else:
        model = TextOnlyClassifier(
            cfg["model_name"],
            num_labels=num_labels,
            local_files_only=local_files_only,
        )
    model.load_state_dict(state_dict)
    model.to(device).eval()

    use_amp = cfg.get("fp16", False) and device.type == "cuda"
    logits_batches = []
    raw_label_batches = []
    texts = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            rst_features = batch.get("rst_features")
            if rst_features is not None:
                rst_features = rst_features.to(device)
            content_features = batch.get("content_features")
            if content_features is not None:
                content_features = content_features.to(device)
            expression_features = batch.get("expression_features")
            if expression_features is not None:
                expression_features = expression_features.to(device)
            content_bucket_ids = batch.get("content_bucket_ids")
            if content_bucket_ids is not None:
                content_bucket_ids = content_bucket_ids.to(device)
            expression_bucket_ids = batch.get("expression_bucket_ids")
            if expression_bucket_ids is not None:
                expression_bucket_ids = expression_bucket_ids.to(device)
            content_input_ids = batch.get("content_input_ids")
            content_attention_mask = batch.get("content_attention_mask")
            if content_input_ids is not None:
                content_input_ids = content_input_ids.to(device)
                content_attention_mask = content_attention_mask.to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if use_flat_feature_model:
                    outputs = model(input_ids, attention_mask, content_features, expression_features)
                elif use_bucket_feature_model:
                    outputs = model(
                        input_ids,
                        attention_mask,
                        content_features,
                        expression_features,
                        content_bucket_ids,
                        expression_bucket_ids,
                    )
                elif use_entity_bucket_feature_model:
                    outputs = model(
                        input_ids,
                        attention_mask,
                        content_features,
                        expression_features,
                        content_bucket_ids,
                    )
                elif use_entity_token_fusion_model:
                    outputs = model(
                        input_ids,
                        attention_mask,
                        content_features,
                        expression_features,
                        content_bucket_ids,
                    )
                elif use_entity_text_model:
                    outputs = model(
                        input_ids,
                        attention_mask,
                        content_features,
                        expression_features,
                        content_input_ids,
                        content_attention_mask,
                    )
                elif use_dual_encoder_entity_text_model:
                    outputs = model(
                        input_ids,
                        attention_mask,
                        content_features,
                        expression_features,
                        content_input_ids,
                        content_attention_mask,
                    )
                elif (
                    use_feature_model
                    or use_adapter_feature_model
                    or use_dual_encoder_feature_model
                    or use_fixed_average_composition_model
                    or use_concat_composition_model
                ):
                    outputs = model(input_ids, attention_mask, content_features, expression_features)
                elif use_rst:
                    outputs = model(input_ids, attention_mask, rst_features)
                else:
                    outputs = model(input_ids, attention_mask)
                logits = outputs["four_way_logits"] if isinstance(outputs, dict) else outputs
            logits_batches.append(logits.detach().cpu())
            raw_label_batches.append(batch["raw_label"].cpu())
            texts.extend(batch["text"])

    return {
        "num_labels": num_labels,
        "model_type": model_type,
        "logits": torch.cat(logits_batches).numpy(),
        "raw_labels": torch.cat(raw_label_batches).numpy(),
        "texts": texts,
        "device": str(device),
    }


def evaluate_predictions(raw_labels: np.ndarray, logits: np.ndarray, cfg: dict) -> tuple[dict, list[dict]]:
    num_labels = logits.shape[1]
    results = {
        "num_samples": int(len(raw_labels)),
        "model_num_labels": int(num_labels),
        "official_tasks": {},
        "four_way": {},
    }
    rows = []

    if num_labels == 4:
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        pred_4way = probs.argmax(axis=1)
        results["score_mode"] = "4way_probabilities"

        for task in TASK_DEFS:
            y_true = labels_for_task(raw_labels, task)
            y_score = score_for_task_from_4way(probs, task)
            y_pred = (y_score >= 0.5).astype(np.int64)
            results["official_tasks"][task] = {
                **TASK_DEFS[task],
                **binary_metrics(y_true, y_score),
            }
            for i in range(len(raw_labels)):
                rows.append(
                    {
                        "index": i,
                        "gold_4way": LABEL_NAMES[int(raw_labels[i])],
                        "pred_4way": LABEL_NAMES[int(pred_4way[i])],
                        "task": task,
                        "gold_binary": int(y_true[i]),
                        "pred_binary": int(y_pred[i]),
                        "score": float(y_score[i]),
                    }
                )

        results["four_way"] = {
            "status": "computed",
            **four_way_metrics(raw_labels, pred_4way, probs),
        }

        # One compact per-sample row with full probabilities for CSV/JSON prediction export.
        prediction_rows = []
        for i in range(len(raw_labels)):
            row = {
                "index": i,
                "gold_4way": LABEL_NAMES[int(raw_labels[i])],
                "pred_4way": LABEL_NAMES[int(pred_4way[i])],
            }
            for label_id, label_name in enumerate(LABEL_NAMES):
                row[f"prob_{label_name}"] = float(probs[i, label_id])
            for task in TASK_DEFS:
                score = score_for_task_from_4way(probs[i : i + 1], task)[0]
                row[f"{task}_gold"] = int(labels_for_task(raw_labels[i : i + 1], task)[0])
                row[f"{task}_score"] = float(score)
                row[f"{task}_pred"] = int(score >= 0.5)
            prediction_rows.append(row)
        return results, prediction_rows

    if num_labels == 2:
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        score = probs[:, 1]
        task = cfg["task"]
        results["score_mode"] = f"binary_{task}_probability"
        results["compatibility_warning"] = (
            "This checkpoint has 2 logits. It can only be validly evaluated for the binary "
            "task named by the config; four-way diagnostics require a 4-logit checkpoint."
        )

        for task_name in TASK_DEFS:
            if task_name == task:
                y_true = labels_for_task(raw_labels, task_name)
                results["official_tasks"][task_name] = {
                    **TASK_DEFS[task_name],
                    **binary_metrics(y_true, score),
                }
            else:
                results["official_tasks"][task_name] = {
                    **TASK_DEFS[task_name],
                    "status": "skipped",
                    "reason": f"2-logit checkpoint is configured for {task}, not {task_name}.",
                    "positive_count": int(labels_for_task(raw_labels, task_name).sum()),
                    "negative_count": int(len(raw_labels) - labels_for_task(raw_labels, task_name).sum()),
                }

        results["four_way"] = {
            "status": "skipped",
            "reason": "A 2-logit binary checkpoint cannot distinguish HH/HA/AH/AA.",
        }

        y_true = labels_for_task(raw_labels, task)
        y_pred = (score >= 0.5).astype(np.int64)
        prediction_rows = []
        for i in range(len(raw_labels)):
            prediction_rows.append(
                {
                    "index": i,
                    "gold_4way": LABEL_NAMES[int(raw_labels[i])],
                    "task": task,
                    "gold_binary": int(y_true[i]),
                    "pred_binary": int(y_pred[i]),
                    "score": float(score[i]),
                    "logit_0": float(logits[i, 0]),
                    "logit_1": float(logits[i, 1]),
                }
            )
        return results, prediction_rows

    raise ValueError(f"Unsupported classifier output size: {num_labels}. Expected 2 or 4.")


def save_outputs(results: dict, prediction_rows: list[dict], output_dir: Path, split: str) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"eval_{split}_results.json"
    tasks_csv_path = output_dir / f"eval_{split}_tasks.csv"
    predictions_csv_path = output_dir / f"eval_{split}_predictions.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(results), f, indent=2, ensure_ascii=False)

    task_rows = []
    for task, metrics in results["official_tasks"].items():
        task_rows.append(
            {
                "task": task,
                "name": metrics.get("name"),
                "auroc": metrics.get("auroc"),
                "f1": metrics.get("f1"),
                "tpr_at_5pct_fpr": metrics.get("tpr_at_5pct_fpr"),
                "positive_count": metrics.get("positive_count"),
                "negative_count": metrics.get("negative_count"),
                "status": metrics.get("status", "computed"),
            }
        )
    with open(tasks_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(task_rows[0].keys()))
        writer.writeheader()
        writer.writerows(task_rows)

    if prediction_rows:
        fieldnames = sorted({key for row in prediction_rows for key in row.keys()})
        with open(predictions_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(prediction_rows)

    return {
        "json": str(json_path),
        "tasks_csv": str(tasks_csv_path),
        "predictions_csv": str(predictions_csv_path),
    }


def print_results(results: dict, paths: dict):
    print(f"\nSamples: {results['num_samples']}  |  model logits: {results['model_num_labels']}")
    if "compatibility_warning" in results:
        print(f"WARNING: {results['compatibility_warning']}")

    print("\nOfficial HART binary tasks")
    for task, metrics in results["official_tasks"].items():
        status = metrics.get("status", "computed")
        if status != "computed":
            print(
                f"  {task.upper()} {metrics['name']}: skipped "
                f"(pos={metrics['positive_count']}, neg={metrics['negative_count']})"
            )
            continue
        print(
            f"  {task.upper()} {metrics['name']}: "
            f"AUROC={metrics['auroc']:.4f}  "
            f"F1={metrics['f1']:.4f}  "
            f"TPR@5%FPR={metrics['tpr_at_5pct_fpr']:.4f}  "
            f"pos={metrics['positive_count']}  neg={metrics['negative_count']}"
        )

    print("\nFour-way diagnostic")
    four_way = results["four_way"]
    if four_way.get("status") == "computed":
        print(
            f"  Macro-F1={four_way['macro_f1']:.4f}  "
            f"Balanced Acc={four_way['balanced_accuracy']:.4f}"
        )
        if four_way.get("macro_auroc_ovr") is not None:
            print(
                f"  Macro AUROC={four_way['macro_auroc_ovr']:.4f}  "
                f"Macro TPR@1%FPR={four_way['macro_tpr_at_1pct_fpr']:.4f}"
            )
            print(f"  TPR@1%FPR per class: {four_way['per_class_tpr_at_1pct_fpr']}")
        print("  Confusion matrix rows=gold, cols=pred [HH, HA, AH, AA]:")
        for row in four_way["confusion_matrix"]:
            print(f"    {row}")
    else:
        print(f"  skipped: {four_way.get('reason')}")

    print("\nSaved outputs")
    print(f"  JSON: {paths['json']}")
    print(f"  task CSV: {paths['tasks_csv']}")
    print(f"  predictions CSV: {paths['predictions_csv']}")


def evaluate(cfg: dict, ckpt_path: str, split: str, output_dir: str | None = None):
    collected = collect_predictions(cfg, ckpt_path, split)
    results, prediction_rows = evaluate_predictions(
        collected["raw_labels"],
        collected["logits"],
        cfg,
    )
    results.update(
        {
            "checkpoint": str(ckpt_path),
            "split": split,
            "device": collected["device"],
            "model_type": collected["model_type"],
            "label_names": LABEL_NAMES,
        }
    )

    default_output_dir = Path(ckpt_path).parent / "eval"
    paths = save_outputs(results, prediction_rows, Path(output_dir) if output_dir else default_output_dir, split)
    print_results(results, paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--output_dir", default=None, help="Directory for JSON/CSV evaluation outputs")
    parser.add_argument("--rst_feature_dir", default=None, help="Override rst_feature_dir in config")
    parser.add_argument("--linguistic_feature_dir", default=None, help="Override linguistic_feature_dir in config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.rst_feature_dir is not None:
        cfg["rst_feature_dir"] = args.rst_feature_dir
    if args.linguistic_feature_dir is not None:
        cfg["linguistic_feature_dir"] = args.linguistic_feature_dir
    assert cfg.get("task"), "Config must specify a task (l1 / l2 / l3)"
    evaluate(cfg, args.ckpt, args.split, args.output_dir)


if __name__ == "__main__":
    main()
