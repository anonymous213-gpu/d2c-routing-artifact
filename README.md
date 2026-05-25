# Dimension-to-Composition Routing for Mixed-Origin Text Detection

This anonymous repository contains the code needed to reproduce the ARR
submission experiments for mixed-origin AI text detection under the HART
taxonomy.

The method models text authenticity as two coupled source dimensions:

- **content origin**: whether the information and organization come from a
  human or an AI system;
- **expression origin**: whether the surface realization and style come from a
  human or an AI system.

The detector uses supervised content and expression heads, routes linguistic
evidence to the appropriate dimension, and composes the two dimensions into a
joint HH/HA/AH/AA decision. Official HART Level-1/2/3 task collapses are
reported alongside the four-way diagnostic output.

## Repository Layout

```text
src/
  dataset_hart.py      HART-style TSV loader and official label collapses
  model.py             text-only, dimension-routed, dual-encoder, and fusion models
  train_stage2.py      main four-way/dimension-supervised training entry point
  evaluate.py          unified evaluator for L1/L2/L3 and HH/HA/AH/AA
scripts/
  prepare_race_split.py                 MixD2C split construction
  prepare_group_aware_race_split.py     grouped robustness split
  prepare_lodo_splits.py                leave-one-domain-out splits
  extract_linguistic_features.py        entity/coherence and expression features
  extract_rst_features.py               RST/discourse features
  make_entity_text_inputs.py            entity-as-text inputs for fusion members
  evaluate_external_collab_transfer.py  zero-shot transfer evaluation
  evaluate_specdetect_hart.py           scalar detector diagnostic
configs/
  curated YAML configurations for main rows and appendix controls
docs/
  reproducibility notes and anonymized result summaries
data/
  placeholder only; datasets are not redistributed here
outputs/
  placeholder only; large checkpoints and generated predictions are not included
```

## Environment

Create a Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

This code expects local copies of the pretrained encoder models or network
access to download them through the Hugging Face ecosystem. Large datasets,
pretrained encoders, extracted features, checkpoints, and logs are intentionally
not included in this anonymous repository.

## Data Preparation

Place the released HART JSON files under a local input directory and prepare
MixD2C, the RACE-compatible HART reconstruction used by the submission:

```bash
python scripts/prepare_race_split.py \
  --input_dir data/raw_hart \
  --output_dir data/hart_race \
  --label_scheme race \
  --train_ratio 0.70 \
  --dev_ratio 0.10 \
  --seed 42
```

The official four-way labels are mapped as:

| Label | Content origin | Expression origin |
|-------|----------------|-------------------|
| HH | human | human |
| HA | human | AI |
| AH | AI | human |
| AA | AI | AI |

The official binary task collapses are:

| Task | Positive class | Negative class |
|------|----------------|----------------|
| Level-1 | HA + AH + AA | HH |
| Level-2 | AH + AA | HH + HA |
| Level-3 | AA | HH + HA + AH |

## Feature Extraction

Parser-independent linguistic features can be extracted with:

```bash
python scripts/extract_linguistic_features.py \
  --data_dir data/hart_race \
  --output_dir data/hart_race/linguistic_features_no_syntax \
  --no_syntax
```

RST/discourse features require an installed RST parser. If unavailable, use a
no-RST or no-external-feature configuration.

Entity-as-text inputs for the disclosed detector-system fusion can be generated
after the linguistic feature files are available:

```bash
python scripts/make_entity_text_inputs.py \
  --data_dir data/hart_race \
  --feature_dir data/hart_race/linguistic_features_no_syntax \
  --output_dir data/hart_race/entity_text_inputs
```

## Training

Train the main single-model D2C-Routing row:

```bash
python -m src.train_stage2 \
  --config configs/hart_race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed42.yaml
```

Train the shared-encoder architectural control:

```bash
python -m src.train_stage2 \
  --config configs/hart_race_gated_roberta_base_no_syntax_aa_rank_seed42.yaml
```

Train the no-external-feature D2C control used for external zero-shot transfer:

```bash
python -m src.train_stage2 \
  --config configs/hart_race_ablate_no_external_features_roberta_base_no_syntax_aa_rank_seed42.yaml
```

## Evaluation

Evaluate a checkpoint on the HART-RC test split:

```bash
python -m src.evaluate \
  --config configs/hart_race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed42.yaml \
  --ckpt outputs/race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed42/best.pt \
  --split test
```

Run external zero-shot collaborative transfer:

```bash
python scripts/evaluate_external_collab_transfer.py \
  --dataset apt \
  --configs configs/hart_race_ablate_no_external_features_roberta_base_no_syntax_aa_rank_seed42.yaml \
  --ckpts outputs/race_ablate_no_external_features_roberta_base_no_syntax_aa_rank_seed42/best.pt \
  --output_prefix outputs/analysis/apt_eval_zero_shot
```

## Configuration Groups

The release keeps only ARR-facing configurations:

- main D2C-Routing single-model runs;
- D2C-base Fusion member models;
- text-only and flat-concat fairness controls;
- feature-removal, expression-subgroup, composition, and ranking ablations;
- group-aware, leave-one-domain-out, and selected backbone controls.

Early exploratory Stage-1/Stage-3 configs, broad parameter sweeps, unused
feature prototypes, large logs, checkpoints, and generated predictions are not
included.

## Anonymized Result Summary

The main paper reports HART-RC in-domain experiments, same-split public-code
comparisons, group-aware robustness checks, and zero-shot external transfer
diagnostics. The most relevant external transfer finding is dimension-specific:
expression-origin scoring transfers to an external AI-polishing dataset, while
full four-way out-of-domain transfer remains challenging.

See `docs/CONFIGS.md` for the curated experiment index,
`docs/REPRODUCIBILITY.md` for command templates, and `docs/RESULTS.md` for
compact anonymized result tables.

## Double-Blind Anonymity Notes

This release intentionally omits:

- author names, affiliations, emails, and user names;
- Git history from the working repository;
- private paths, local machine paths, and local environment names;
- large raw data, checkpoints, generated logs, and private external downloads.
