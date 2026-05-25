"""
Stage 2 training entry point.

Usage:
    python -m src.train_stage2 --config configs/hart_race_gated_roberta_base_no_syntax_aa_rank_seed42.yaml

This trains one model with:
    - content head: human vs AI content
    - expression head: human vs AI expression
    - joint classifier: HH / HA / AH / AA
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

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
    TwoDimensionalFixedAverageFeatureClassifier,
    TwoDimensionalFeatureClassifier,
    TwoDimensionalClassifier,
    TwoDimensionalRstClassifier,
    TwoDimensionalRstContentOnlyClassifier,
)


def load_config(path: str) -> dict:
    base_path = Path(path).parent / "base.yaml"
    cfg = {}
    if base_path.exists():
        with open(base_path, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f))
    with open(path, encoding="utf-8") as f:
        cfg.update(yaml.safe_load(f))
    return cfg


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def apply_encoder_freezing(model: torch.nn.Module, last_n_layers: int | None = None) -> None:
    """Freeze encoder stacks except their last N transformer layers."""
    if last_n_layers is None:
        return
    last_n_layers = int(last_n_layers)
    if last_n_layers < 0:
        raise ValueError("freeze_encoder_except_last_n_layers must be >= 0")
    encoders = []
    for name in ("encoder", "content_encoder", "expression_encoder", "content_text_encoder"):
        encoder = getattr(model, name, None)
        if encoder is not None:
            encoders.append(encoder)
    for encoder in encoders:
        for param in encoder.parameters():
            param.requires_grad = False
        layers = getattr(getattr(encoder, "encoder", None), "layer", None)
        if layers is not None and last_n_layers > 0:
            for layer in layers[-last_n_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
        pooler = getattr(encoder, "pooler", None)
        if pooler is not None:
            for param in pooler.parameters():
                param.requires_grad = True


def count_trainable_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def content_labels(raw_labels: torch.Tensor) -> torch.Tensor:
    """HH/HA=human content, AH/AA=AI content."""
    return (raw_labels >= 2).long()


def expression_labels(raw_labels: torch.Tensor) -> torch.Tensor:
    """HH/AH=human expression, HA/AA=AI expression."""
    return ((raw_labels == 1) | (raw_labels == 3)).long()


def task_labels(raw_labels: torch.Tensor, task: str) -> torch.Tensor:
    if task == "l1":
        return (raw_labels >= 1).long()
    if task == "l2":
        return (raw_labels >= 2).long()
    if task == "l3":
        return (raw_labels == 3).long()
    raise ValueError(f"Unknown task: {task}")


def task_scores_from_probs(probs: torch.Tensor, task: str) -> torch.Tensor:
    if task == "l1":
        return probs[:, 1:].sum(dim=-1)
    if task == "l2":
        return probs[:, 2:].sum(dim=-1)
    if task == "l3":
        return probs[:, 3]
    raise ValueError(f"Unknown task: {task}")


def aa_ah_margin_loss(four_way_logits: torch.Tensor, raw_labels: torch.Tensor, margin: float) -> torch.Tensor:
    """Directly separate the AH and AA logits for the common hard confusion pair."""
    ah_gold = raw_labels == 2
    aa_gold = raw_labels == 3
    losses = []
    if ah_gold.any():
        losses.append(F.relu(margin - (four_way_logits[ah_gold, 2] - four_way_logits[ah_gold, 3])).mean())
    if aa_gold.any():
        losses.append(F.relu(margin - (four_way_logits[aa_gold, 3] - four_way_logits[aa_gold, 2])).mean())
    if not losses:
        return four_way_logits.new_zeros(())
    return torch.stack(losses).mean()


def ah_over_aa_margin_loss(four_way_logits: torch.Tensor, raw_labels: torch.Tensor, margin: float) -> torch.Tensor:
    """For AH examples only, require the AH logit to exceed the AA logit."""
    ah_gold = raw_labels == 2
    if not ah_gold.any():
        return four_way_logits.new_zeros(())
    return F.relu(margin - (four_way_logits[ah_gold, 2] - four_way_logits[ah_gold, 3])).mean()


def one_vs_rest_pairwise_margin_loss(
    four_way_logits: torch.Tensor,
    raw_labels: torch.Tensor,
    positive_class: int,
    margin: float,
    hard_negative_fraction: float = 1.0,
) -> torch.Tensor:
    """Rank one class above every other class, optionally using only hard negatives."""
    pos_scores = four_way_logits[raw_labels == positive_class, positive_class]
    neg_scores = four_way_logits[raw_labels != positive_class, positive_class]
    if pos_scores.numel() == 0 or neg_scores.numel() == 0:
        return four_way_logits.new_zeros(())

    hard_negative_fraction = float(hard_negative_fraction)
    if hard_negative_fraction <= 0:
        raise ValueError("hard_negative_fraction must be positive")
    if hard_negative_fraction < 1.0 and neg_scores.numel() > 1:
        k = max(1, int(np.ceil(neg_scores.numel() * hard_negative_fraction)))
        neg_scores = torch.topk(neg_scores, k=k, largest=True).values

    return F.relu(margin - (pos_scores[:, None] - neg_scores[None, :])).mean()


def classwise_one_vs_rest_pairwise_margin_loss(
    four_way_logits: torch.Tensor,
    raw_labels: torch.Tensor,
    positive_classes: list[int],
    margin: float,
    hard_negative_fraction: float = 1.0,
) -> torch.Tensor:
    losses = [
        one_vs_rest_pairwise_margin_loss(
            four_way_logits,
            raw_labels,
            positive_class=class_id,
            margin=margin,
            hard_negative_fraction=hard_negative_fraction,
        )
        for class_id in positive_classes
    ]
    nonzero_losses = [loss for loss in losses if loss.requires_grad or float(loss.detach().cpu()) != 0.0]
    if not nonzero_losses:
        return four_way_logits.new_zeros(())
    return torch.stack(nonzero_losses).mean()


def np_tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) else 0.0


def four_way_ranking_metrics(raw_labels: np.ndarray, probs: np.ndarray) -> dict:
    if len(np.unique(raw_labels)) < 2:
        return {
            "four_way_auroc_ovr_macro": None,
            "macro_tpr_at_1pct_fpr": None,
        }
    y_onehot = np.eye(4, dtype=np.int64)[raw_labels]
    per_class_tpr = [
        np_tpr_at_fpr(y_onehot[:, class_id], probs[:, class_id], 0.01)
        for class_id in range(4)
    ]
    valid_tprs = [value for value in per_class_tpr if value is not None]
    macro_tpr = float(np.mean(valid_tprs))
    ai_tprs = [value for value in per_class_tpr[1:4] if value is not None]
    ai_macro_tpr = float(np.mean(ai_tprs)) if ai_tprs else macro_tpr
    ha_tpr, ah_tpr, aa_tpr = per_class_tpr[1], per_class_tpr[2], per_class_tpr[3]
    ha_ah_aa_weighted = (
        float(0.25 * ha_tpr + 0.25 * ah_tpr + 0.5 * aa_tpr)
        if ha_tpr is not None and ah_tpr is not None and aa_tpr is not None
        else ai_macro_tpr
    )
    ah_weighted_macro = (
        float(0.5 * macro_tpr + 0.5 * ah_tpr)
        if macro_tpr is not None and ah_tpr is not None
        else macro_tpr
    )
    ah_mixed_weighted = (
        float(0.10 * per_class_tpr[0] + 0.25 * ha_tpr + 0.35 * ah_tpr + 0.30 * aa_tpr)
        if all(value is not None for value in [per_class_tpr[0], ha_tpr, ah_tpr, aa_tpr])
        else macro_tpr
    )
    return {
        "four_way_auroc_ovr_macro": float(
            roc_auc_score(y_onehot, probs, average="macro", multi_class="ovr")
        ),
        "macro_tpr_at_1pct_fpr": macro_tpr,
        "ai_macro_tpr_at_1pct_fpr": ai_macro_tpr,
        "ha_ah_aa_weighted_tpr_at_1pct_fpr": ha_ah_aa_weighted,
        "ah_weighted_macro_tpr_at_1pct_fpr": ah_weighted_macro,
        "ah_mixed_weighted_tpr_at_1pct_fpr": ah_mixed_weighted,
        "min_tpr_at_1pct_fpr": float(min(valid_tprs)),
        "aa_weighted_macro_tpr_at_1pct_fpr": (
            float(0.5 * macro_tpr + 0.5 * aa_tpr) if aa_tpr is not None else macro_tpr
        ),
        "tpr_at_1pct_fpr_HH": per_class_tpr[0],
        "tpr_at_1pct_fpr_HA": per_class_tpr[1],
        "tpr_at_1pct_fpr_AH": per_class_tpr[2],
        "tpr_at_1pct_fpr_AA": per_class_tpr[3],
    }


def feature_specs_for_split(cfg: dict, split: str) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    content_specs = []
    expression_specs = []
    if cfg.get("use_rst_features", False):
        rst_feature_dir = cfg.get("rst_feature_dir")
        content_specs.append((Path(rst_feature_dir) / f"{split}.npz", "features"))
    if cfg.get("use_linguistic_content_features", False):
        linguistic_dir = cfg.get("linguistic_feature_dir")
        content_specs.append((Path(linguistic_dir) / f"{split}.npz", "content_features"))
    if cfg.get("use_linguistic_expression_features", False):
        linguistic_dir = cfg.get("linguistic_feature_dir")
        expression_specs.append((Path(linguistic_dir) / f"{split}.npz", "expression_features"))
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


def train(cfg: dict):
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_files_only = cfg.get("local_files_only", True)

    output_name = cfg.get("run_name", "stage2")
    output_dir = Path(cfg["output_dir"]) / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_name"],
        local_files_only=local_files_only,
    )

    data_dir = Path(cfg["data_dir"])
    rst_feature_dir = cfg.get("rst_feature_dir")
    use_rst = bool(cfg.get("use_rst_features", False))
    rst_mode = cfg.get("rst_mode", "all")
    use_text_only_four_way = bool(cfg.get("use_text_only_four_way_model", False))
    use_flat_feature_model = bool(cfg.get("use_flat_feature_model", False))
    use_bucket_feature_model = bool(cfg.get("use_bucket_feature_model", False))
    use_entity_bucket_feature_model = bool(cfg.get("use_entity_bucket_feature_model", False))
    use_entity_token_fusion_model = bool(cfg.get("use_entity_token_fusion_model", False))
    use_entity_text_model = bool(cfg.get("use_entity_text_model", False))
    use_adapter_feature_model = bool(cfg.get("use_adapter_feature_model", False))
    use_dual_encoder_feature_model = bool(cfg.get("use_dual_encoder_feature_model", False))
    use_dual_encoder_entity_text_model = bool(cfg.get("use_dual_encoder_entity_text_model", False))
    use_fixed_average_composition_model = bool(cfg.get("use_fixed_average_composition_model", False))
    use_concat_composition_model = bool(cfg.get("use_concat_composition_model", False))
    use_feature_model = bool(
        cfg.get("use_feature_model", False)
        or cfg.get("use_disentangled_model", False)
        or cfg.get("use_factorized_model", False)
        or cfg.get("use_calibrated_factorized_model", False)
        or cfg.get("use_linguistic_content_features", False)
        or cfg.get("use_linguistic_expression_features", False)
        or cfg.get("feature_mode", "") == "routed"
    ) and not any(
        [
            use_text_only_four_way,
            use_flat_feature_model,
            use_bucket_feature_model,
            use_entity_bucket_feature_model,
            use_entity_token_fusion_model,
            use_entity_text_model,
            use_adapter_feature_model,
            use_dual_encoder_feature_model,
            use_dual_encoder_entity_text_model,
            use_fixed_average_composition_model,
            use_concat_composition_model,
        ]
    )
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
    dataset_task = cfg.get("task", "l1")
    train_content_specs, train_expression_specs = (
        feature_specs_for_split(cfg, "train") if uses_continuous_features else (None, None)
    )
    dev_content_specs, dev_expression_specs = (
        feature_specs_for_split(cfg, "dev") if uses_continuous_features else (None, None)
    )
    train_content_bucket_specs, train_expression_bucket_specs = (
        bucket_specs_for_split(cfg, "train")
        if (use_bucket_feature_model or use_entity_bucket_feature_model or use_entity_token_fusion_model)
        else (None, None)
    )
    dev_content_bucket_specs, dev_expression_bucket_specs = (
        bucket_specs_for_split(cfg, "dev")
        if (use_bucket_feature_model or use_entity_bucket_feature_model or use_entity_token_fusion_model)
        else (None, None)
    )
    train_ds = HARTDataset(
        data_dir / cfg["train_file"],
        tokenizer,
        dataset_task,
        cfg["max_length"],
        rst_features_path=Path(rst_feature_dir) / "train.npz" if use_rst and not uses_continuous_features else None,
        content_feature_specs=train_content_specs,
        expression_feature_specs=train_expression_specs,
        content_bucket_specs=train_content_bucket_specs,
        expression_bucket_specs=train_expression_bucket_specs,
        content_text_path=(
            Path(cfg["content_text_dir"]) / "train.tsv" if uses_content_text else None
        ),
        content_text_max_length=cfg.get("content_text_max_length", 128),
    )
    dev_ds = HARTDataset(
        data_dir / cfg["dev_file"],
        tokenizer,
        dataset_task,
        cfg["max_length"],
        rst_features_path=Path(rst_feature_dir) / "dev.npz" if use_rst and not uses_continuous_features else None,
        content_feature_specs=dev_content_specs,
        expression_feature_specs=dev_expression_specs,
        content_bucket_specs=dev_content_bucket_specs,
        expression_bucket_specs=dev_expression_bucket_specs,
        content_text_path=(
            Path(cfg["content_text_dir"]) / "dev.tsv" if uses_content_text else None
        ),
        content_text_max_length=cfg.get("content_text_max_length", 128),
    )

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    dev_loader = DataLoader(dev_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    if use_text_only_four_way:
        model = TextOnlyClassifier(
            cfg["model_name"],
            num_labels=4,
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_flat_feature_model:
        model = FlatFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            feature_hidden=cfg.get("flat_feature_hidden", 256),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_bucket_feature_model:
        model = TwoDimensionalBucketFeatureClassifier(
            cfg["model_name"],
            content_bucket_feature_count=train_ds.content_bucket_feature_dim,
            expression_bucket_feature_count=train_ds.expression_bucket_feature_dim,
            num_feature_buckets=cfg.get("num_feature_buckets", 8),
            bucket_embed_dim=cfg.get("bucket_embed_dim", 32),
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_entity_text_model:
        model = TwoDimensionalEntityTextFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            entity_text_hidden=cfg.get("entity_text_hidden", 128),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            entity_text_encoder_mode=cfg.get("entity_text_encoder_mode", "shared"),
            freeze_entity_text_encoder=cfg.get("freeze_entity_text_encoder", False),
            local_files_only=local_files_only,
        ).to(device)
    elif use_entity_bucket_feature_model:
        model = TwoDimensionalEntityBucketFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            entity_bucket_feature_count=train_ds.content_bucket_feature_dim,
            num_feature_buckets=cfg.get("num_feature_buckets", 8),
            bucket_tokens_per_feature=cfg.get("bucket_tokens_per_feature", 4),
            bucket_embed_dim=cfg.get("bucket_embed_dim", 32),
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            entity_bucket_hidden=cfg.get("entity_bucket_hidden", 128),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_entity_token_fusion_model:
        model = TwoDimensionalEntityTokenFusionFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            entity_bucket_feature_count=train_ds.content_bucket_feature_dim,
            num_feature_buckets=cfg.get("num_feature_buckets", 8),
            bucket_tokens_per_feature=cfg.get("bucket_tokens_per_feature", 1),
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_adapter_feature_model:
        model = TwoDimensionalAdapterFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            adapter_hidden=cfg.get("adapter_hidden", 128),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_dual_encoder_feature_model:
        model = TwoDimensionalDualEncoderFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_dual_encoder_entity_text_model:
        model = TwoDimensionalDualEncoderEntityTextFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            entity_text_hidden=cfg.get("entity_text_hidden", 128),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_fixed_average_composition_model:
        model = TwoDimensionalFixedAverageFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_concat_composition_model:
        model = TwoDimensionalConcatCompositionFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif cfg.get("use_disentangled_model", False):
        model = TwoDimensionalDisentangledFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            joint_hidden=cfg.get("joint_hidden", 256),
            adversarial_lambda=cfg.get("adversarial_lambda", 1.0),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif cfg.get("use_calibrated_factorized_model", False):
        model = TwoDimensionalCalibratedFactorizedFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            residual_scale=cfg.get("factorized_residual_scale", 0.5),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif cfg.get("use_factorized_model", False):
        model = TwoDimensionalFactorizedFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_feature_model:
        model = TwoDimensionalFeatureClassifier(
            cfg["model_name"],
            content_feature_dim=train_ds.content_feature_dim,
            expression_feature_dim=train_ds.expression_feature_dim,
            content_feature_hidden=cfg.get("content_feature_hidden", 128),
            expression_feature_hidden=cfg.get("expression_feature_hidden", 64),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_rst and rst_mode == "content_only":
        model = TwoDimensionalRstContentOnlyClassifier(
            cfg["model_name"],
            rst_dim=cfg.get("rst_dim", 414),
            rst_hidden=cfg.get("rst_hidden", 128),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    elif use_rst:
        model = TwoDimensionalRstClassifier(
            cfg["model_name"],
            rst_dim=cfg.get("rst_dim", 414),
            rst_hidden=cfg.get("rst_hidden", 128),
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    else:
        model = TwoDimensionalClassifier(
            cfg["model_name"],
            dropout=cfg.get("dropout", 0.1),
            local_files_only=local_files_only,
        ).to(device)
    model.disable_tqdm = cfg.get("disable_tqdm", False)
    apply_encoder_freezing(model, cfg.get("freeze_encoder_except_last_n_layers"))
    trainable_params, total_params = count_trainable_parameters(model)
    print(
        "Model parameters: "
        f"trainable={trainable_params:,} / total={total_params:,} "
        f"({trainable_params / max(1, total_params):.2%})"
    )

    loss_fn = torch.nn.CrossEntropyLoss()
    class_weights = cfg.get("four_way_class_weights")
    if class_weights:
        if len(class_weights) != 4:
            raise ValueError("four_way_class_weights must contain 4 values ordered as HH,HA,AH,AA")
        joint_loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float, device=device)
        )
    else:
        joint_loss_fn = loss_fn
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    update_steps_per_epoch = max(1, len(train_loader) // cfg["grad_accum"])
    if cfg.get("max_steps"):
        total_steps = int(cfg["max_steps"])
    else:
        total_steps = update_steps_per_epoch * cfg["num_epochs"]
    warmup_steps = int(total_steps * cfg["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    use_amp = cfg.get("fp16", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    content_weight = cfg.get("content_loss_weight", 1.0)
    expression_weight = cfg.get("expression_loss_weight", 1.0)
    joint_weight = cfg.get("joint_loss_weight", 1.0)
    adversarial_weight = cfg.get("adversarial_loss_weight", 0.0)
    aa_ah_margin_weight = cfg.get("aa_ah_margin_loss_weight", 0.0)
    aa_ah_margin = cfg.get("aa_ah_margin", 1.0)
    ah_over_aa_margin_weight = cfg.get("ah_over_aa_margin_loss_weight", 0.0)
    ah_over_aa_margin = cfg.get("ah_over_aa_margin", aa_ah_margin)
    aa_ovr_ranking_weight = cfg.get("aa_ovr_ranking_loss_weight", 0.0)
    aa_ovr_ranking_margin = cfg.get("aa_ovr_ranking_margin", 0.5)
    aa_ovr_hard_negative_fraction = cfg.get("aa_ovr_hard_negative_fraction", 1.0)
    classwise_ovr_ranking_weight = cfg.get("classwise_ovr_ranking_loss_weight", 0.0)
    classwise_ovr_ranking_margin = cfg.get("classwise_ovr_ranking_margin", aa_ovr_ranking_margin)
    classwise_ovr_hard_negative_fraction = cfg.get(
        "classwise_ovr_hard_negative_fraction",
        aa_ovr_hard_negative_fraction,
    )
    classwise_ovr_classes = [int(x) for x in cfg.get("classwise_ovr_ranking_classes", [0, 1, 2, 3])]

    best_metric = -1.0
    global_updates = 0
    stop_training = False

    for epoch in range(1, cfg["num_epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{cfg['num_epochs']}",
            leave=False,
            dynamic_ncols=True,
            disable=cfg.get("disable_tqdm", False),
        )
        for step, batch in enumerate(pbar, 1):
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
            raw = batch["raw_label"].to(device)
            content = content_labels(raw)
            expression = expression_labels(raw)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if use_text_only_four_way:
                    outputs = {"four_way_logits": model(input_ids, attention_mask)}
                elif use_flat_feature_model:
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
                loss_content = outputs["four_way_logits"].new_zeros(())
                loss_expression = outputs["four_way_logits"].new_zeros(())
                if not use_text_only_four_way and not use_flat_feature_model:
                    loss_content = loss_fn(outputs["content_logits"], content)
                    loss_expression = loss_fn(outputs["expression_logits"], expression)
                loss_joint = joint_loss_fn(outputs["four_way_logits"], raw)
                loss_adversarial = 0.0
                if adversarial_weight and "adv_expression_from_content_logits" in outputs:
                    loss_adversarial = (
                        loss_fn(outputs["adv_expression_from_content_logits"], expression)
                        + loss_fn(outputs["adv_content_from_expression_logits"], content)
                    )
                loss_aa_ah_margin = 0.0
                if aa_ah_margin_weight:
                    loss_aa_ah_margin = aa_ah_margin_loss(
                        outputs["four_way_logits"],
                        raw,
                        aa_ah_margin,
                    )
                loss_ah_over_aa_margin = 0.0
                if ah_over_aa_margin_weight:
                    loss_ah_over_aa_margin = ah_over_aa_margin_loss(
                        outputs["four_way_logits"],
                        raw,
                        ah_over_aa_margin,
                    )
                loss_aa_ovr_ranking = 0.0
                if aa_ovr_ranking_weight:
                    loss_aa_ovr_ranking = one_vs_rest_pairwise_margin_loss(
                        outputs["four_way_logits"],
                        raw,
                        positive_class=3,
                        margin=aa_ovr_ranking_margin,
                        hard_negative_fraction=aa_ovr_hard_negative_fraction,
                    )
                loss_classwise_ovr_ranking = 0.0
                if classwise_ovr_ranking_weight:
                    loss_classwise_ovr_ranking = classwise_one_vs_rest_pairwise_margin_loss(
                        outputs["four_way_logits"],
                        raw,
                        positive_classes=classwise_ovr_classes,
                        margin=classwise_ovr_ranking_margin,
                        hard_negative_fraction=classwise_ovr_hard_negative_fraction,
                    )
                loss = (
                    content_weight * loss_content
                    + expression_weight * loss_expression
                    + joint_weight * loss_joint
                    + adversarial_weight * loss_adversarial
                    + aa_ah_margin_weight * loss_aa_ah_margin
                    + ah_over_aa_margin_weight * loss_ah_over_aa_margin
                    + aa_ovr_ranking_weight * loss_aa_ovr_ranking
                    + classwise_ovr_ranking_weight * loss_classwise_ovr_ranking
                ) / cfg["grad_accum"]

            scaler.scale(loss).backward()
            running_loss += loss.item() * cfg["grad_accum"]

            if step % cfg["grad_accum"] == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("max_grad_norm", 1.0))
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_updates += 1
                lr_now = scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{loss.item() * cfg['grad_accum']:.4f}", lr=f"{lr_now:.2e}")

                if cfg.get("max_steps") and global_updates >= int(cfg["max_steps"]):
                    stop_training = True
                    break

        avg_loss = running_loss / max(1, step)
        metrics = evaluate_dev(
            model,
            dev_loader,
            device,
            use_amp,
            use_rst,
            use_feature_model,
            use_text_only_four_way,
            use_flat_feature_model,
            use_bucket_feature_model,
            use_entity_bucket_feature_model,
            use_entity_token_fusion_model,
            use_entity_text_model,
            use_adapter_feature_model,
            use_dual_encoder_feature_model,
            use_dual_encoder_entity_text_model,
            use_fixed_average_composition_model,
            use_concat_composition_model,
        )
        print(
            f"Epoch {epoch}/{cfg['num_epochs']}  "
            f"loss={avg_loss:.4f}  "
            f"dev_4way_acc={metrics['four_way_acc']:.4f}  "
            f"dev_mean_task_acc={metrics['mean_task_acc']:.4f}  "
            f"content_acc={metrics['content_acc']:.4f}  "
            f"expression_acc={metrics['expression_acc']:.4f}  "
            f"dev_4way_auroc={metrics.get('four_way_auroc_ovr_macro') or 0.0:.4f}  "
            f"dev_tpr1={metrics.get('macro_tpr_at_1pct_fpr') or 0.0:.4f}  "
            f"dev_aa_tpr1={metrics.get('tpr_at_1pct_fpr_AA') or 0.0:.4f}"
        )

        metric = metrics.get(cfg.get("selection_metric", "mean_task_acc"), metrics["mean_task_acc"])
        if metric > best_metric:
            best_metric = metric
            torch.save(model.state_dict(), output_dir / "best.pt")
            print(f"  -> saved best checkpoint ({cfg.get('selection_metric', 'mean_task_acc')}={best_metric:.4f})")

        if stop_training:
            break

    print(f"\nStage 2 training complete. Best metric: {best_metric:.4f}")
    print(f"Checkpoint: {output_dir / 'best.pt'}")


def evaluate_dev(
    model,
    loader,
    device,
    use_amp,
    use_rst: bool = False,
    use_feature_model: bool = False,
    use_text_only_four_way: bool = False,
    use_flat_feature_model: bool = False,
    use_bucket_feature_model: bool = False,
    use_entity_bucket_feature_model: bool = False,
    use_entity_token_fusion_model: bool = False,
    use_entity_text_model: bool = False,
    use_adapter_feature_model: bool = False,
    use_dual_encoder_feature_model: bool = False,
    use_dual_encoder_entity_text_model: bool = False,
    use_fixed_average_composition_model: bool = False,
    use_concat_composition_model: bool = False,
) -> dict:
    model.eval()
    totals = {
        "n": 0,
        "four_way": 0,
        "content": 0,
        "expression": 0,
        "l1": 0,
        "l2": 0,
        "l3": 0,
    }
    raw_batches = []
    prob_batches = []

    with torch.no_grad():
        for batch in tqdm(
            loader,
            desc="  val",
            leave=False,
            dynamic_ncols=True,
            disable=getattr(model, "disable_tqdm", False),
        ):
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
            raw = batch["raw_label"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if use_text_only_four_way:
                    outputs = {"four_way_logits": model(input_ids, attention_mask)}
                elif use_flat_feature_model:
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

            probs = torch.softmax(outputs["four_way_logits"], dim=-1)
            pred_4way = probs.argmax(dim=-1)
            raw_batches.append(raw.detach().cpu())
            prob_batches.append(probs.detach().float().cpu())
            totals["n"] += raw.numel()
            totals["four_way"] += (pred_4way == raw).sum().item()
            if use_text_only_four_way or use_flat_feature_model:
                pred_content = (pred_4way >= 2).long()
                pred_expression = ((pred_4way == 1) | (pred_4way == 3)).long()
            else:
                pred_content = outputs["content_logits"].argmax(dim=-1)
                pred_expression = outputs["expression_logits"].argmax(dim=-1)
            totals["content"] += (pred_content == content_labels(raw)).sum().item()
            totals["expression"] += (pred_expression == expression_labels(raw)).sum().item()

            for task in ["l1", "l2", "l3"]:
                pred_task = (task_scores_from_probs(probs, task) >= 0.5).long()
                totals[task] += (pred_task == task_labels(raw, task)).sum().item()

    model.train()
    n = max(1, totals["n"])
    l1_acc = totals["l1"] / n
    l2_acc = totals["l2"] / n
    l3_acc = totals["l3"] / n
    result = {
        "four_way_acc": totals["four_way"] / n,
        "content_acc": totals["content"] / n,
        "expression_acc": totals["expression"] / n,
        "l1_acc": l1_acc,
        "l2_acc": l2_acc,
        "l3_acc": l3_acc,
        "mean_task_acc": (l1_acc + l2_acc + l3_acc) / 3,
    }
    if raw_batches and prob_batches:
        raw_np = torch.cat(raw_batches).numpy()
        probs_np = torch.cat(prob_batches).numpy()
        denom = probs_np.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        result.update(four_way_ranking_metrics(raw_np, probs_np / denom))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", default=None, help="Override output_dir in config")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional smoke-test training limit")
    parser.add_argument("--rst_feature_dir", default=None, help="Override rst_feature_dir in config")
    parser.add_argument("--linguistic_feature_dir", default=None, help="Override linguistic_feature_dir in config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.rst_feature_dir is not None:
        cfg["rst_feature_dir"] = args.rst_feature_dir
    if args.linguistic_feature_dir is not None:
        cfg["linguistic_feature_dir"] = args.linguistic_feature_dir
    cfg.setdefault("task", "l1")
    train(cfg)


if __name__ == "__main__":
    main()
