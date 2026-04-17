# AGENTS.md

## Source Of Truth For The Thesis
- This directory, `TCC-wsl`, is the experimental pipeline for the PM2.5 forecasting thesis.
- The monograph is in the sibling directory `../TCC-RELATORIO`, but the current state of the thesis should be inferred from the code first.
- The primary sources for understanding the current thesis are:
  - `scripts/ablation/run_tcc_ablation.py`
  - `scripts/ablation/README.md`
  - `configs/ablation_new/*.yaml`
  - `configs/model/*.yaml`
  - `src/models/*.py`
  - `src/training/trainer.py`
  - `src/data/datasets.py`
  - `src/data/imputation.py`
- The LaTeX report no longer represents, by itself, the current scope, operational goals, or reproducible pipeline of the thesis.
- The report preserves an earlier phase of the work. It can be used as historical record and narrative support, but not as the definition of the current scope.

## Old Scope Vs Current Scope
- Old scope, still reflected in parts of the report:
  - broader comparative-study narrative across recurrent and encoder-decoder models
  - emphasis on SAITS-based imputation
  - M0-M4 textual progression as the main thesis axis
  - passages still aligned with older formulations and forecasting horizons, including around 12h
- Current scope, which should be treated as official in the code:
  - sequential automated ablation in `scripts/ablation/run_tcc_ablation.py`
  - fixed main task `48 -> 24` in `seq_len_24h`
  - official period from `2016-01-01` to `2020-12-31`
  - champion selection by `val/selection_score`
  - focus on the comparison core among `lstm_direct`, `lstm_recursive`, and `seq2seq_attention`
  - final champion refinement through `step5_champion`
- In any future documentation, text revision, presentation, or technical answer, make it explicit when something belongs to the old report scope and when it belongs to the current pipeline scope.

## Old Objective Vs Current Objective
- Old objective, inferred from the report:
  - demonstrate a broad methodological progression of models for probabilistic PM2.5 forecasting, starting from baseline LSTMs and reaching encoder-decoder models with attention and scheduled sampling
- Current objective, inferred from the code:
  - justify the champion configuration of the current pipeline through reproducible ablation
  - isolate the impact of residual learning, imputation, feature set, and architecture
  - choose the champion through validation using a criterion aligned with both global error and peak behavior

## Technical Scope Of The Current Thesis
- Core problem: hourly probabilistic forecasting of PM2.5 concentration.
- Standard stations in the thesis core: `Piratininga` and `Cascata`, in Ibirite/MG.
- Standard data source: `configs/data_source/default_source.yaml`, pointing to `data/ibirite/estacoes/{cascata,piratininga}_consolidado.csv`.
- Target variable: `PM2.5`.
- Official time span of the automated core:
  - `period=consolidated` in `configs/period/consolidated.yaml`
  - range: `2016-01-01 00:00:00` to `2020-12-31 23:00:00`
- Main task fixed in the ablation:
  - `experiment=seq_len_24h`
  - `in_seq_len=48`
  - `out_seq_len=24`

## What Actually Defines The Thesis Today
- The methodological heart of the current thesis is the automated ablation in `scripts/ablation/run_tcc_ablation.py`.
- The orchestrator runs the steps sequentially and carries the winning state from one step into the next.
- Winner selection is done by `val/selection_score`, never by test metrics.
- Runs are tracked with tags such as `ablation_run_id`, `ablation_batch_id`, and `ablation_step`.
- The consolidated round summary is stored at `runtime/reports/ablation/<run_id>.json`.

## Initial State And Ablation Steps
- Initial state of the orchestrator:
  - `model=seq2seq_attention`
  - `imputation=knn`
  - `feature_set=fs_lag`
  - `experiment=seq_len_24h`
  - `period=consolidated`
  - `loss_type=regime_asymmetric_huber`
  - `log_target=false`
  - `residual_learning=true`
- Steps of the current core:
  1. `step1_delta_impact`: compares `residual_learning=true/false`.
  2. `step2_imputation_impact`: compares `linear`, `knn`, and `iterative_rf`.
  3. `step2_physics_impact`: compares `fs_base_meteo` vs `fs_physics`.
  4. `step3_architectures`: compares `lstm_direct`, `lstm_recursive`, and `seq2seq_attention`.
  5. `step5_champion`: refines the champion with combinations of `feature_set`, `log_target`, and `loss`.
- `step0_min_lookback` and `step4_temporal_dynamics` exist, but were left out of the main thesis flow.

## Selection Criterion And Training
- `val/selection_score` is calculated in `src/models/base.py`.
- In `base_config`, the score uses by default:
  - `0.4 * val/loss`
  - `0.4 * peak35_mae`
  - `0.2 * abs(peak35_mbe)`
- The main peak threshold is `35.0`.
- Base training also uses:
  - `ignore_imputed_target_for_loss=true`
  - `ignore_imputed_target_for_metrics=true`
  - `regime_sampling` to give more weight to `moderate`, `peak`, and `pre_peak` windows
  - `monitor_metric_hpo=val/selection_score`
  - `monitor_metric_final=val/selection_score`
- There is an XGBoost baseline, but it works as an external comparator. In the ablation core, steps such as delta and architecture may disable it.

## Imputation And Leakage Care
- The current pipeline imputation does not use SAITS.
- The methods implemented and used in the ablation are:
  - `linear`
  - `knn`
  - `iterative_rf`
- The imputation logic in `src/data/imputation.py` is causal:
  - it fits only on the training block
  - it applies `transform` to the future
  - it adds missingness columns with the `__miss` suffix
- Therefore, when talking about the current thesis pipeline, treat causal classical imputation as the reproducible implementation.

## Models That Are Actually Relevant To The Thesis
- `src/models/lstm_recursive.py`
  - autoregressive baseline that predicts one step at a time
  - reuses the last input vector and replaces the target channel with its own previous prediction
- `src/models/lstm_direct.py`
  - direct baseline that summarizes the historical window and predicts the full horizon at once
  - returns mean and standard deviation for each future step
- `src/models/seq2seq_basic.py`
  - encoder-decoder without attention
  - supports `residual_learning`
  - it is important for the classic narrative of the report, but it is not the focus of the main `ablation_new`
- `src/models/seq2seq_attention.py`
  - this is the central family of the current thesis
  - uses Bahdanau-style additive attention
  - supports `scheduled_sampling`
  - supports `residual_learning`
  - supports a bidirectional encoder
  - uses allowlists to control which future exogenous variables enter the decoder
  - contains optional paths such as `MoE` and `wide connection`, but that does not define the ablation core
- `src/models/seq2seq_attention_residual.py`
  - experimental variant with explicit residual connections in the encoder/decoder
  - it appears in campaigns and quick runs, but it is not the core of `ablation_new`

## Models Outside The Current Scope
- `autoformer`, `koslm`, `p_slstm`, and any equivalent models outside the core above are no longer part of the current thesis scope.
- These models represent old tests, temporary attempts, or side experiments that are not part of:
  - the main ablation
  - the champion definition
  - the central methodological argument of the current thesis
- If these names still appear in old files, treat them as technical legacy rather than as an active part of the work.
- The external directories `KOSLM/` and `P-sLSTM/`, when present in the worktree, should also be treated as legacy material outside the scope of the current thesis.

## Important Note About Feature Sets
- `fs_lag` is richer than the name suggests.
- In `configs/feature_set/fs_lag.yaml`, it enables:
  - temporal features
  - Fourier features
  - 24h lag
  - missingness features
  - physics features
  - causal meteorological proxies
- `fs_base_meteo` is a much simpler baseline.
- `fs_physics` also uses time, lag, and physics, but without the same profile of causal proxies as `fs_lag`.
- Therefore, do not treat `fs_lag` as "just lag".

## Divergences Between Report And Code
- The report in `../TCC-RELATORIO` still mentions:
  - SAITS-based imputation
  - some passages with a 12h horizon
  - M0-M4 progression with `seq2seq_basic` and `attention + scheduled sampling` as explicit steps
- The current reproducible pipeline in `TCC-wsl` is centered on:
  - causal `linear`/`knn`/`iterative_rf` imputation
  - fixed `48 -> 24` task
  - selection by `val/selection_score`
  - sequential ablation `step1`, `step2_imputation`, `step2_physics`, `step3`, `step5`
- Therefore, the report should no longer be treated as the current definition of scope, experimental objective, or official model list for the thesis.
- When writing, reviewing, or explaining the thesis, always state whether you are referring to the historical monograph or the current versioned pipeline.

## Practical Rules For Future Agents
- If the question is "what is the champion model?", do not assume it from the config alone.
- The code indicates that `seq2seq_attention` is the main candidate family, but the factual champion must be read from MLflow or from the ablation summary JSON.
- If the question is about "what supports the thesis", prioritize `scripts/ablation` and `configs/ablation_new`.
- Use `../TCC-RELATORIO` as narrative support, not as the only source of the real pipeline state.
- Do not use old campaigns or `impact_after_*` experiments to summarize the main thesis without warning that they are later branches.

## Useful Commands
- Start the local stack: `make start-stack`
- Run a specific config: `make run-config CONFIG=ablation_new/step3_architectures`
- Run the full ablation: `.venv/bin/python scripts/ablation/run_tcc_ablation.py --step all`
- Validate the automation with a lightweight version: `.venv/bin/python scripts/ablation/run_tcc_ablation.py --step all --smoke`
- Run a quick pipeline check: `make run-config CONFIG=smoke_test_config`
