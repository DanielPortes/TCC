# STATUS

## Initial State

This file records the current state of the investigation to keep the work from returning to a directionless trial-and-error loop.

Reference date: `2026-04-17`

## Confirmed Facts

- The official scope of the current pipeline is described in `AGENTS.md`.
- The current main flow goes through `scripts/ablation/run_tcc_ablation.py`.
- The official period is `2016-01-01` to `2020-12-31`.
- The current official main task is `48 -> 24`.
- The current official target is still `PM2.5`.
- The core stations in the work are `Piratininga` and `Cascata`.
- The official selection criterion is `val/selection_score`.
- The score uses weights for global error and peak behavior.
- The latest official consolidated ablation summary found is `runtime/reports/ablation/tcc_ablation_20260320_152900.json`.

## Relevant Evidence Already Found

### Official Consolidated Ablation

Summary from `runtime/reports/ablation/tcc_ablation_20260320_152900.json`:

- `step1` selected `residual_learning=true` with `metric_value=14.4526948928833`
- `step2_imputation` selected `linear` with `metric_value=14.167346954345703`
- `step2_physics` selected `fs_base_meteo` with `metric_value=15.740787506103516`
- `step3` selected `seq2seq_attention` with `metric_value=14.406501770019531`
- `step5` selected `seq2seq_attention_knn_lag_seq_len_24h_consolidated_log_delta` with `metric_value=16.875038146972656`

### Tensions Observed in Summary Reports

- In the architecture CSV, `lstm_direct` and `lstm_recursive` look better in MAE/RMSE than `seq2seq_attention`, but they lose on `val/selection_score`.
- `step5` appears to worsen the score relative to the best point from `step3`, which must be explained before turning it into a champion narrative.
- `step2_imputation` selects `linear`, even though the initial state described by the current flow uses `knn`.
- `step2_physics` selects `base_meteo`, which conflicts with the current emphasis on `fs_lag` as a strong feature set.
- The saturation reports suggest that stride and scheduled sampling change behavior significantly, including test gains that do not always track the selection score.

## Active Hypotheses

1. The main bottleneck may be the dataset, not the architecture.
2. `val/selection_score` may be choosing models that are better on peaks but worse on global metrics.
3. Part of the old history may be contaminated by training choices, bugs, or misaligned criteria.
4. The current official scope may be too large for the signal available in the data.
5. A pivot to `PM10`, a single station, or a shorter horizon may produce a better and more defensible thesis.

## Current Risks

- Too many experiments without conclusion closure.
- Possible interpretation of old results that were never audited.
- Conflict between the old report narrative and the current pipeline.
- Possible misalignment between "best selection score" and "best experiment to present in the thesis."
- A heavily modified worktree, requiring care not to treat in-transition material as definitive truth.

## Recommended Next Actions

1. Audit the formula and practical behavior of `val/selection_score`.
2. Review whether the best older results are reproducible and methodologically reliable.
3. Run a comparative viability diagnosis for `PM2.5` vs `PM10`.
4. Measure the gain or loss of using a single station instead of two.
5. Decide whether the thesis should keep `48 -> 24` or reduce the horizon.

## Decisions Not Yet Made

- Keep `PM2.5` or pivot to `PM10`
- Keep two stations or use a single station
- Keep `48 -> 24` or reduce the horizon
- Keep `val/selection_score` as the primary criterion without changes
- Keep `seq2seq_attention` as the central model family

## Update Rule

Whenever important new evidence appears, update this file with:

- confirmed fact
- resolved contradiction or new contradiction
- decision taken
- next objective step
