# Live Status

## Current Milestone

`L4. Final Results Package (completed)`

## Active L4 Package

- Status: completed extension
- Active package goal: extend the final metrics table with verified `lstm_direct` and `lstm_recursive` results under the same locked `PM2.5/Cascata/48 -> 24` protocol.
- Exact artifacts being frozen: `results/reports/thesis_final_metrics_pm25_cascata.csv` and `results/reports/thesis_final_decision_pm25_cascata.md`
- Expected decision it supported: confirm whether the negative `seq2seq_attention` result is weaker or stronger than the simpler LSTM families under the final protocol.
- Stop condition: met on `2026-04-18` after one verified `lstm_direct` row and one verified `lstm_recursive` row were added to the final metrics table, with raw artifact roots and verified test metrics.

## Thesis Definition

- Definition status: final for the technical phase
- Final thesis scope: `PM2.5`, one station (`Cascata`), `48 -> 24`, comparing a repaired `XGBoost` baseline against one `seq2seq_attention` run under the same causal split and using the result as a benchmark/failure-analysis study
- Evaluated backup scope: `PM2.5`, one station (`Cascata`), `48 -> 12`, rejected after fresh evidence
- Primary target: `PM2.5`
- Station scope: `Cascata` only
- Forecast horizon: input `48h`, output `24h`
- Split protocol: chronological `2016-01-01 00:00:00` to `2020-12-31 23:00:00`, `70/15/15` train/val/test by timestamp, no shuffle, same dates for deep model and baseline, imputation and normalization fit on train only, official reporting from window-level test predictions
- Primary metrics: test window-level `MAE`, `RMSE`, and `peak35_MAE`
- Auxiliary metrics: `MBE`, `R²`, horizon `1/6/12/24` MAE/RMSE, peak underestimation rate, persistence skill, `test/timeline_overall_*` only for auxiliary plots
- Required plots: full test-period actual-vs-predicted timeline, `2-3` peak-event zoom plots, horizon degradation plot, predicted-vs-actual scatter, error-by-pollution-level plot
- Core comparison narrative: under one fixed causal split on the more event-rich station, `lstm_direct` is the best tested model on headline error, the repaired `XGBoost` remains the official non-neural baseline reference, `lstm_recursive` is an intermediate recurrent reference, and `seq2seq_attention` improves peak underestimation behavior but loses badly on headline error. No tested model satisfies the full peak-aware adequacy gate, so the thesis remains a benchmark-and-limitations study rather than a strong operational-forecasting win.
- Why this is currently the best definition: it is the smallest defensible finish path that already has clean baseline evidence, clean deep-model evidence, reproducible artifacts, and presentable plots. Reopening `PM10` would require extra metric/threshold integration work and a new experiment chain without improving delivery confidence enough to justify the added risk at this stage.
- Locked configs used for the final decision: `configs/thesis_pm25_cascata_48x24.yaml` and `configs/thesis_pm25_cascata_48x12.yaml`
- Scope comparison table: [SCOPE_DECISION.md](SCOPE_DECISION.md)

## Locked Hypothesis And Acceptance Rules

- Outcome under repaired evidence: falsified for the current `seq2seq_attention` path and only partially supported for simpler recurrent models. `lstm_direct` officially beats the repaired baseline on headline error under the locked acceptance rule, but no tested model satisfies the stronger peak-aware adequacy gate on `PM2.5/Cascata/48 -> 24`.
- Exact modeling hypothesis: under the fixed `PM2.5/Cascata/48 -> 24` scope, a `seq2seq_attention` model trained and selected with the existing peak-aware validation criterion should outperform the per-horizon `XGBoost` baseline mainly by reducing peak underforecast on `PM2.5 > 35` events while keeping overall error at least as good. The thesis claim is not that a larger model or a broader feature set wins by itself. The claim is that sequence modeling plus peak-aware training is better aligned to this noisy air-quality task than independent horizon regressors.
- Expected source of improvement: primarily training and model-selection alignment (`val/selection_score`, early stopping, loss behavior around peaks), secondarily the sequence architecture itself, not a new feature-set expansion. Cleaner evaluation is expected to remove false wins and false losses; it is not counted as a real modeling gain.
- `48 -> 24` is officially "good enough" if one locked-scope deep-model run reaches all of these on the test set: `overall_MAE <= 5.0`, `overall_RMSE <= 7.0`, `peak35_MAE <= 15.0`, and `horizon24_MAE / horizon1_MAE <= 1.6`, with plots that still show identifiable peak structure instead of flat mean reversion.
- Staying in `PM2.5` is justified if the locked `PM2.5/Cascata` comparison yields one reproducible baseline run and one deep-model run that meets the `48 -> 24` gate above, or the `48 -> 12` fallback gate if `48 -> 24` fails. `PM10` is reopened only if both `PM2.5` scopes fail to reach thesis-acceptable metrics or fail to produce defensible peak behavior under the repaired evaluation contract.
- Official acceptance definition for "beat the baseline": same station, same split, same target, same artifact contract, and the deep model must improve `test/overall_mae` by at least `max(3%, 0.15)` relative to baseline, must not worsen `test/overall_rmse`, and must keep `peak35_MAE` within `+5%` of baseline or better. If `peak35_under_rate` worsens by more than `0.03`, the run does not count as an official win even if `MAE` improves.
- Strong thesis win: the deep model beats the baseline under the rule above and also improves `peak35_MAE`. Weak thesis hold: the deep model meets the `48 -> 24` good-enough gate but does not beat the baseline, in which case the thesis narrative becomes "trustworthy benchmark and failure analysis" and `L3` must decide whether that is sufficient or whether the `48 -> 12` fallback is required.

## Official In-Scope / Out-Of-Scope Declaration

### Officially In Scope

- `PM2.5` forecasting only
- `Cascata` only
- `48 -> 24` as the final reported scope
- `48 -> 12` only as rejected fallback evidence
- One repaired baseline reference and one repaired deep-model comparison
- A fixed causal `70/15/15` split with train-only fit for imputation and normalization
- Final reporting from window-level test predictions
- One final thesis table with overall and peak-aware metrics
- One compact plot set that can be defended in presentation

### Excluded Unless Revived By New Evidence

- `PM10` as the main thesis target
- Two-station forecasting as the main thesis claim
- Broad architecture grids
- Auxiliary-event, teacher-forcing, regime-loss, and other large ablation branches as thesis-centerpiece results
- Additional stations such as `Puc_Barreiro`
- GNN, multitarget, or graph-based directions
- New long experimental campaigns that do not directly resolve `L2`, `L3`, or `L4`

### Legacy Material Only

- Most of `analysis/`
- Most historical summary CSVs under `runtime/reports/` and `results/reports/`
- The propagated `final_state` inside `runtime/reports/ablation/tcc_ablation_20260320_152900.json`
- Any pre-repair `test/overall_*` value that was logged before the window-level metric fix
- The old baseline implementation that used the hidden sample-order validation split

## Scope Decision Snapshot

- Keep: `PM2.5`, `Cascata`, `48 -> 24`
- Reject fallback: `PM2.5`, `Cascata`, `48 -> 12`
- Reject as primary: `PM2.5`, two stations, `48 -> 24`
- Reject as primary: `PM10`, one station, `48 -> 24`

## Confirmed Facts That Drive The Scope

- The code path is now trustworthy enough to compare baseline and deep model under the same official metric family: raw window-level `test/overall_*`.
- The baseline path is now trustworthy enough to compare against the deep model under the same official split: chronological `70/15/15`.
- All five stored winner runs from the sequential ablation have raw prediction artifacts, so they can be rescored instead of thrown away.
- `Cascata` is the stronger one-station PM2.5 candidate for a peak-aware thesis story. In raw `2016-2020` data it has `881` observed `PM2.5 >= 35` events, versus `440` for `Piratininga`.
- On the current champion run `83a79fe980cb4684baa6ec036f3a326f`, `Cascata` has `MAE=3.9872`, `RMSE=5.6244`, `peak35_MAE=13.5530`, and `peak35_under_rate=0.9108`. `Piratininga` has `MAE=3.9239`, `RMSE=6.5525`, `peak35_MAE=29.5953`, and `peak35_under_rate=0.9305`.
- `PM10` raw coverage is not the main problem. The main problem is that the current codebase is still coupled to PM2.5-specific thresholds, labels, feature defaults, and visualization logic.
- The current champion shows horizon degradation, but not collapse: `MAE≈3.1062` at `t+1` and `MAE≈4.2544` at `t+24`. That supports a shorter-horizon backup, not an immediate forced pivot.
- The current artifact contract is stable again for downstream analysis: sparse baseline horizons keep their real `horizon_step` labels, `test_predictions.csv` remains the legacy window-level artifact, `test_predictions_timeline.csv` carries the auxiliary aggregated view, and the locked baseline CLI prints the nested artifact-bearing MLflow run id.
- The locked thesis baseline configs now score every forecast step for official `test/overall_*`, so the baseline and deep-model headline metrics are comparable again under `48 -> 24` and `48 -> 12`.
- The baseline split now applies the configured embargo before validation and test evaluation, matching the deep-model holdout protocol.
- Horizon plots and `per_horizon_metrics.csv` now use the same clipped prediction rule as the logged `test/horizon_*` metrics.
- The current local test suite passes as `65 passed in 163.71s` after the comparability fixes.

## Key Contradictions And Untrusted Material

- `runtime/reports/ablation/tcc_ablation_20260320_152900.json` still contains canonical-state contamination. Winner params and propagated `final_state` do not fully agree.
- Historical `test/overall_*` summaries logged before the repair are not semantically aligned with the current code and cannot be mixed blindly with fresh runs.
- `docs/generated/` still does not exist even though some analysis scripts expect it.
- The old baseline implementation used a flawed validation split over concatenated station windows and is not thesis-safe.
- The official baseline is trustworthy enough now, but it is not yet thesis-sufficient: its window-level `overall_mae` is acceptable (`4.9773`) while `overall_rmse` (`7.2437`) and especially `peak35_MAE` (`23.5918`) fail the locked `48 -> 24` adequacy gate. `L3` is therefore about whether the deep model rescues `PM2.5`, not whether the baseline is present.
- The first `L3` deep-model attempt was aborted before producing thesis evidence because Optuna study names were keyed only by `run_name_tag`, which did not encode `target` or `station scope`. That made the HPO path methodologically unsafe for locked-scope comparison until fixed.

## Evidence Ledger

- E01. Default versioned path before the scope lock was `PM2.5`, `Piratininga + Cascata`, `48 -> 24`, with selection on `val/selection_score`.
- E02. The evaluation path was repaired so both baseline and deep model now report official `test/overall_*` from raw window-level predictions and auxiliary `test/timeline_overall_*` separately.
- E03. The XGBoost baseline path was repaired so it now uses the same chronological `70/15/15` split as the deep model.
- E04. All five stored winner runs from `runtime/reports/ablation/tcc_ablation_20260320_152900.json` have raw prediction CSVs and are salvageable for rescoring.
- E05. Rescored winner metrics under the repaired contract are:
  `step1` run `664150b9ba824003ba7593e539ee2e0d`: `MAE=7.933603`, `RMSE=10.606456`, `peak35_MAE=14.037668`
  `step2_imputation` run `3dc271270fd441e49b47aa0380a78971`: `MAE=14.699456`, `RMSE=19.002153`, `peak35_MAE=16.549529`
  `step2_physics` run `746df22d2b244bc09968a63e6521719f`: `MAE=10.588762`, `RMSE=12.753365`, `peak35_MAE=14.705355`
  `step3` run `2f8841b056134d5ab205573cb0915ecb`: `MAE=7.869793`, `RMSE=10.500730`, `peak35_MAE=13.993459`
  `step5` run `83a79fe980cb4684baa6ec036f3a326f`: `MAE=3.955510`, `RMSE=6.106122`, `peak35_MAE=19.407607`
- E06. In raw `2016-2020` data, `Piratininga` has `14.06%` missing in `PM2.5` and `8.17%` missing in `PM10`; `Cascata` has `16.72%` missing in `PM2.5` and `3.68%` missing in `PM10`.
- E07. In raw `2016-2020` data, `Piratininga` has `7,596` observed `PM10 >= 50` events and `Cascata` has `7,111`, so PM10 is data-viable but not code-ready.
- E08. Search over `src/`, `configs/`, and `tests/` shows PM2.5-specific coupling in `src/models/base.py`, `src/visualization/test_artifacts.py`, `configs/feature_set/*.yaml`, `src/training/callbacks.py`, and related tests.
- E09. Review regressions from the locked-scope cycle were repaired: baseline sparse horizons now preserve true forecast offsets in `test_predictions_window_level.csv`, the baseline CLI now surfaces the nested MLflow child run id, and `test_predictions.csv` again points to the official window-level predictions while the aggregated auxiliary view moved to `test_predictions_timeline.csv`.
- E10. The project now has locked thesis gates for the remaining milestones: one explicit modeling hypothesis, one explicit source-of-improvement expectation, one explicit `48 -> 24` adequacy threshold, one explicit `PM2.5` stay condition, and one explicit definition of "beat the baseline."
- E11. The locked baseline configs now override inherited sparse horizon lists, so `thesis_pm25_cascata_48x24` and `thesis_pm25_cascata_48x12` score official `test/overall_*` over all forecast steps, not only `[1, 6, 12, 24]` or `[1, 6, 12]`.
- E12. The baseline holdout split now mirrors the deep-model final split by applying `training.embargo_size` to `val_dates` and `test_dates` before fitting and evaluation.
- E13. Visualization horizon artifacts now use clipped denormalized predictions, keeping `per_horizon_metrics.csv` and horizon degradation plots consistent with the logged `test/horizon_*` metrics.
- E14. The first locked baseline attempt on `2026-04-18` failed at Prefect bootstrap with `ValueError: No Prefect API URL provided`, so `L2` remains pending for an environment/runtime fix, not for a modeling change.
- E15. The second locked baseline attempt on `2026-04-18` confirmed that the Prefect server is up (`curl http://127.0.0.1:4200/api/health -> true`), but the sandboxed run still cannot connect to the local API. The remaining blocker is execution privilege, not thesis logic.
- E16. The first successful locked baseline run on `2026-04-18` (`run_id=5eaf843d89b34857a4c95760bc96f75c`) produced the required CSVs and plots, but validation showed multi-station contamination: its plot set included both `Cascata` and `Piratininga`, and the cached dataset `data/processed/dataset_7515c017f26c.parquet` also contained both stations.
- E17. The contamination source is cache scoping, not model code: `imputation` and `feature` task cache keys did not include `data_source.estacoes`, allowing a multi-station intermediate result to be reused inside a locked single-station run.
- E18. The rerun after the first cache-key fix still reused stale Prefect task/result outputs because cache invalidation did not yet cover code-version changes or the `Save Processed Dataset` step. `L2` now requires both station-sensitive keys and stronger save-step invalidation.
- E19. The repaired locked baseline finally ran clean under `PREFECT_API_URL=http://127.0.0.1:4200/api` and produced a trusted mono-station dataset at `data/processed/dataset_91c5668bc242.parquet` with `43,820` rows and `Estacao=['Cascata']`.
- E20. The official locked baseline run is `962ba98b65a44b269d3808eb798c7b86` under experiment `TCC_Thesis_PM25_Cascata_48x24`, with `test/overall_mae=4.9772916`, `test/overall_rmse=7.2436590`, `test/overall_r2=0.3379608`, and `test/overall_mbe=-0.2890353`.
- E21. The same baseline run has poor peak behavior under the official window-level artifact: `peak35_n=5372`, `peak35_MAE=23.5917753`, `peak35_under_rate=0.9996277`, `peak50_n=600`, `peak50_MAE=36.1880303`, and `peak50_under_rate=1.0`.
- E22. The official baseline artifact package is complete for L2: `test_predictions.csv`, `test_predictions_window_level.csv`, `test_predictions_timeline.csv`, `per_horizon_metrics.csv`, `baseline_outputs/xgboost_horizon_metrics.csv`, and the required `plots/` set were all verified under run `962ba98b65a44b269d3808eb798c7b86`.
- E23. The first `L3` run attempt exposed a new trust gap: Optuna reused study `optuna_seq2seq_attention_linear_lag_seq_len_24h_consolidated_delta`, whose name did not encode target or station scope. The HPO isolation rule was repaired so the study name now includes `target_col` and sorted `estacoes`, and targeted regression tests now pass as `24 passed, 1 warning in 16.86s`.
- E24. The clean locked `48 -> 24` deep-model run is `40b5b80c898c49c7acd1fc8174cdf4b0`. It is artifact-complete and mono-station (`Cascata` only), but it fails the thesis gate decisively: `overall_MAE=6.5901`, `overall_RMSE=9.5887`, `peak35_MAE=20.8389`, `peak35_under_rate=0.9171`, and `h24/h1 MAE=1.9004`. It does improve peak error versus the XGBoost baseline (`23.5918 -> 20.8389`) and drastically lowers underestimation rate (`0.9996 -> 0.9171`), but it loses badly on headline error and does not support keeping `48 -> 24`.
- E25. The clean locked fallback run is `5f4d1b066d3f44c6998267f8b4a569ba` under experiment `TCC_Thesis_PM25_Cascata_48x12`. It is artifact-complete and mono-station, but it is worse than both the `48 -> 24` baseline and the `48 -> 24` deep-model run on headline error: `overall_MAE=9.1638`, `overall_RMSE=11.8769`, `peak35_MAE=16.4025`, `peak35_under_rate=0.8072`, and `h12/h1 MAE=3.6082`.
- E26. Both repaired PM2.5 deep-model runs are now negative evidence against the superiority hypothesis. The final technical story is therefore benchmark plus failure analysis, not "advanced sequence model wins."
- E27. The final results package now exists in the repository: `results/reports/thesis_final_metrics_pm25_cascata.csv` contains the frozen metrics table, and `results/reports/thesis_final_decision_pm25_cascata.md` contains the final scope decision, limitations note, plot inventory, and rerun commands.
- E28. Historical LSTM runs exist in the repository summaries and MLflow history, but they are not directly safe to append to the final metrics table because they do not obviously share the final locked `PM2.5/Cascata/48 -> 24` protocol. The final table will therefore be extended only with fresh verified `lstm_direct` and `lstm_recursive` runs under the locked scope.
- E29. The repository has only two directly comparable standalone `LSTM` families under the current training stack, `lstm_direct` and `lstm_recursive`, and both were rerun under the locked scope instead of relying on legacy summaries.
- E30. The clean locked `lstm_direct` run is `2189ba5226814e289038d3c384ce5bdc`. It is artifact-complete and mono-station (`Cascata` only), and it is the best tested model on headline error: `overall_MAE=4.6294`, `overall_RMSE=6.8409`, `peak35_MAE=23.1072`, `peak35_under_rate=1.0`, and `h24/h1 MAE=1.3157`. Under the locked acceptance rule it beats the repaired XGBoost baseline, but it still fails the stronger adequacy gate because `peak35_MAE` remains far above the `<= 15` target and peak underestimation remains total.
- E31. The clean locked `lstm_recursive` run is `fb98350af45548918e273b2ef042ae9e`. It is artifact-complete and mono-station, and it sits between the baseline and the `seq2seq_attention` result on headline error: `overall_MAE=5.3524`, `overall_RMSE=7.7159`, `peak35_MAE=22.3055`, `peak35_under_rate=0.9959`, and `h24/h1 MAE=1.2543`. It improves some peak metrics versus baseline but does not beat the baseline on headline error.
- E32. The final metrics table now contains five verified rows under the repaired contract: the official baseline reference, `lstm_direct`, `lstm_recursive`, the negative `seq2seq_attention 48 -> 24` comparison, and the rejected `48 -> 12` fallback.
- E33. The data-preparation cache contract was repaired again after review: processed-dataset filenames now inherit `DATA_PREP_CACHE_VERSION` through `get_data_config_hash_task`, so stale pre-fix `data/processed/dataset_{config_hash}.*` files are no longer silently reused, and the imputation/feature cache-key builders now accept `data_source.estacoes: null` as the valid all-stations case. Targeted regression validation passed as `5 passed, 10 deselected in 5.48s` for the affected cache-contract tests.

## Decisions Taken

- The project is no longer trying to preserve the two-station PM2.5 thesis as the default finish path.
- The final technical scope is `PM2.5`, `Cascata`, `48 -> 24`.
- The evaluated `48 -> 12` fallback is rejected and remains only as negative evidence.
- `PM10` is not the backup scope. It is excluded unless new evidence justifies the extra integration cost.
- Final thesis claims must be based on window-level test metrics, not the older aggregated headline metrics.
- The legacy artifact contract is preserved on purpose: any downstream consumer that reads `test_predictions.csv` is expected to see window-level test predictions, not aggregated timeline means.
- Real improvement is expected from peak-aware training plus sequence modeling, not from reopening broad feature engineering or architecture search.
- `48 -> 24` is no longer judged informally. It must pass the locked adequacy gate or yield to the `48 -> 12` fallback.
- "Beat the baseline" now has a hard acceptance rule; a cosmetic MAE win with clearly worse peak behavior does not count.
- `L2` is complete. The official thesis baseline is the clean mono-station run `962ba98b65a44b269d3808eb798c7b86`, and earlier contaminated baseline runs are legacy-only evidence.
- The first `L3` run was intentionally aborted once the Optuna study-scope ambiguity was confirmed. A clean rerun must use the repaired scoped study name, not the old generic one.
- The clean `48 -> 24` deep-model comparison is now settled and negative. The thesis no longer has permission to keep `PM2.5/Cascata/48 -> 24` alive unless the fallback also fails and a broader pivot is forced.
- The `48 -> 12` fallback is also settled and negative. It is no longer a live backup scope.
- The final thesis narrative is now locked as a compact repaired comparison: trustworthy XGBoost baseline, directly comparable `lstm_direct` and `lstm_recursive` references, and a negative `seq2seq_attention` result under the same protocol.
- `lstm_direct` is the best tested model on headline error under the locked scope, but no tested model reaches the full adequacy gate because peak-event error remains too high.
- `seq2seq_attention` is weaker than both simpler LSTM families on headline error under the locked `PM2.5/Cascata/48 -> 24` protocol.
- The data-preparation cache no longer has permission to reuse pre-fix processed datasets under the same filename, and `estacoes: null` remains a supported all-stations configuration.

## Next-Action Freeze

- Milestone action: write the thesis results/discussion section using the repaired five-row final metrics table and the locked comparison story.
- Exact artifacts to cite:
  `results/reports/thesis_final_metrics_pm25_cascata.csv`
  `results/reports/thesis_final_decision_pm25_cascata.md`
  `mlruns/34/962ba98b65a44b269d3808eb798c7b86/artifacts/plots/`
  `mlruns/34/2189ba5226814e289038d3c384ce5bdc/artifacts/plots/`
  `mlruns/34/fb98350af45548918e273b2ef042ae9e/artifacts/plots/`
  `mlruns/34/40b5b80c898c49c7acd1fc8174cdf4b0/artifacts/plots/`
- Concrete output required before anything else:
  one results chapter subsection that states `lstm_direct` is the best tested model on MAE/RMSE
  one discussion subsection that states no tested model is peak-adequate enough for a stronger operational claim
  one limitations subsection explaining why `seq2seq_attention` does not justify extra complexity here
