# Anonymized Result Summary

This file gives compact result tables for reproduction checks. Values are
reported as development-controlled or zero-shot results according to the
experiment protocol.

## MixD2C Four-Way Detection

| Model | Protocol | Macro AUROC | Macro-F1 | Avg TPR@1%FPR |
|-------|----------|-------------|----------|---------------|
| Public-code graph baseline rerun | MixD2C exact split | 0.9849 | 0.9030 | 0.7950 |
| D2C-Routing shared encoder | MixD2C exact split, 3-seed mean | 0.9846 | 0.8995 | 0.8110 |
| D2C-Routing dual with AH-over-AA margin | MixD2C exact split, 3-seed mean | 0.9858 | 0.9054 | 0.8440 |
| D2C-base Fusion | MixD2C exact split, dev-selected system | 0.9889 | 0.9195 | 0.8603 |

The fusion row is a detector-system result selected on the development split,
not a single-model result.

## Official HART Level Collapses

| Model | L1 AUROC / TPR@5 | L2 AUROC / TPR@5 | L3 AUROC / TPR@5 |
|-------|------------------|------------------|------------------|
| D2C-base Fusion | 0.9988 / 0.9962 | 0.9957 / 0.9850 | 0.9899 / 0.9685 |

## Group-Aware Robustness

| Model | Protocol | Macro AUROC | Macro-F1 | Avg TPR@1%FPR | AH TPR@1 | AA TPR@1 |
|-------|----------|-------------|----------|---------------|----------|----------|
| D2C group-aware calibrated system | group-aware split | 0.9877 | 0.9100 | 0.8507 | 0.7552 | 0.7464 |

This is a development-selected calibrated detector-system robustness result.

## External Zero-Shot Transfer

| Dataset / task | Score | Metric | Value |
|----------------|-------|--------|-------|
| APT-Eval original vs AI-polished | expression-head AI-expression probability | AUROC | 0.8993 |
| APT-Eval paired original vs AI-polished | expression-head AI-expression probability | polished-higher rate | 0.9767 |
External transfer supports a narrow claim: expression-origin / polishing signals
transfer to an external AI-polishing dataset. It does not establish broad
four-way out-of-domain generalization.
