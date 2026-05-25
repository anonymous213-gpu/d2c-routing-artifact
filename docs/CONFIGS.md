# Curated Configuration Index

This anonymous release keeps the configurations needed for the ARR submission
and the main appendix controls. Earlier exploratory sweeps are intentionally
omitted.

## Main Models

- `hart_race_gated_roberta_base_no_syntax_aa_rank_seed*.yaml`:
  shared-encoder D2C-Routing control.
- `hart_race_dualencoder_roberta_base_no_syntax_aa_rank_ah_over_aa_margin_seed*.yaml`:
  main single-model D2C-Routing row.
- `hart_race_entitytext_roberta_base_no_syntax_aa_rank_seed42.yaml` and
  `hart_race_dualencoder_roberta_base_no_syntax_aa_rank_expr_w15_seed42.yaml`:
  disclosed D2C-base Fusion member configurations.

## Fairness Controls

- `hart_race_textonly_roberta_base_same_objective_seed*.yaml`
- `hart_race_flat_allfeatures_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_gated_roberta_base_no_syntax_aa_rank_frozen_last1_seed42.yaml`

## Feature And Mechanism Ablations

- `hart_race_ablate_flat4_roberta_base_no_syntax_aa_rank_seed42.yaml`
- `hart_race_ablate_nongated_roberta_base_no_syntax_aa_rank_seed42.yaml`
- `hart_race_ablate_no_rst_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_ablate_no_entity_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_ablate_no_expression_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_ablate_no_external_features_roberta_base_no_syntax_aa_rank_seed*.yaml`

## Expression Subgroup Ablations

- `hart_race_expr_remove_lexical_discourse_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_expr_remove_rhythm_pos_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_expr_remove_surface_regularity_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_expr_only_lexical_discourse_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_expr_only_rhythm_pos_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_expr_only_surface_regularity_roberta_base_no_syntax_aa_rank_seed*.yaml`

## Composition And Ranking Controls

- `hart_race_comp_fixed_average_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_comp_concat_no_gate_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_comp_hard_factorized_roberta_base_no_syntax_aa_rank_seed*.yaml`
- `hart_race_rank_ablate_no_margin_no_rank_roberta_base_no_syntax_seed42.yaml`
- `hart_race_rank_ablate_margin_only_roberta_base_no_syntax_seed42.yaml`
- `hart_race_rank_ablate_aa_ovr_only_roberta_base_no_syntax_seed42.yaml`
- `hart_race_rank_ablate_classwise_hard_ovr_roberta_base_no_syntax_seed42.yaml`

## Robustness And Backbone Controls

- `hart_race_group_*`: group-aware robustness configurations.
- `hart_race_lodo_*`: leave-one-domain-out configurations.
- `hart_race_gated_distilroberta_no_syntax_aa_rank_seed42.yaml`
- `hart_race_gated_longformer_base512_no_syntax_aa_rank_seed42.yaml`
- `hart_race_gated_deberta_base_no_syntax_aa_rank_seed42.yaml`
- `hart_race_gated_roberta_large_tpr_seed*.yaml`
- `hart_race_textonly_roberta_large_tpr_seed*.yaml`
