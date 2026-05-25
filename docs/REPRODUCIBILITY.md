# Reproducibility Notes

This document records the expected reproduction workflow for the anonymous code
release.

## 1. Prepare Data

The code uses HART-style TSV files with at least two columns:

```text
text<TAB>label
```

where `label` is one of `HH`, `HA`, `AH`, or `AA`.

To prepare MixD2C, the RACE-compatible HART reconstruction from released HART
JSON files:

```bash
python scripts/prepare_race_split.py \
  --input_dir data/raw_hart \
  --output_dir data/hart_race \
  --label_scheme race \
  --train_ratio 0.70 \
  --dev_ratio 0.10 \
  --seed 42
```

## 2. Extract Features

Parser-independent linguistic features:

```bash
python scripts/extract_linguistic_features.py \
  --data_dir data/hart_race \
  --output_dir data/hart_race/linguistic_features_no_syntax \
  --no_syntax
```

RST features require a separately installed RST parser:

```bash
python scripts/extract_rst_features.py \
  --data_dir data/hart_race \
  --output_dir data/hart_race/rst_features
```

If an RST parser is unavailable, use no-RST or no-external-feature configs.

## 3. Train Models

Main D2C-Routing single-model row:

```bash
python -m src.train_stage2 \
  --config configs/hart_race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed42.yaml
```

Shared-encoder D2C-Routing control:

```bash
python -m src.train_stage2 \
  --config configs/hart_race_gated_roberta_base_no_syntax_aa_rank_seed42.yaml
```

No-external-feature D2C control:

```bash
python -m src.train_stage2 \
  --config configs/hart_race_ablate_no_external_features_roberta_base_no_syntax_aa_rank_seed42.yaml
```

Repeat with seed-specific configs for multi-seed results.

The disclosed D2C-base Fusion detector system uses development-selected
probability interpolation over three nonzero member models:

```text
configs/hart_race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed44.yaml
configs/hart_race_dualencoder_roberta_base_no_syntax_aa_rank_expr_w15_seed42.yaml
configs/hart_race_entitytext_roberta_base_no_syntax_aa_rank_seed42.yaml
```

Fusion weights are selected on the development split and evaluated once on the
test split. Test-set tuning must not be used.

## 4. Evaluate HART Tasks

```bash
python -m src.evaluate \
  --config configs/hart_race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed42.yaml \
  --ckpt outputs/race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed42/best.pt \
  --split test
```

The evaluator reports:

- official HART Level-1/2/3 AUROC, F1, TPR@5%FPR;
- four-way HH/HA/AH/AA Macro AUROC, Macro-F1, Balanced Accuracy,
  class-wise TPR@1%FPR, and confusion matrix;
- per-sample probabilities when enabled by the evaluation script.

## 5. External Zero-Shot Transfer

External transfer should use checkpoints trained only on HART-RC. Do not tune
thresholds, checkpoints, or fusion weights on external test labels.

APT-Eval HH-vs-HA transfer:

```bash
python scripts/evaluate_external_collab_transfer.py \
  --dataset apt \
  --apt_dir data/external/apt_eval \
  --configs configs/hart_race_ablate_no_external_features_roberta_base_no_syntax_aa_rank_seed42.yaml \
  --ckpts outputs/race_ablate_no_external_features_roberta_base_no_syntax_aa_rank_seed42/best.pt \
  --output_prefix outputs/analysis/apt_eval_zero_shot
```

The submission uses this as a targeted expression-origin transfer check, not as
a broad out-of-domain four-way benchmark.
