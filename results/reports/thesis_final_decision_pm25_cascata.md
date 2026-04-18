# Final Thesis Decision

## Final Scope

- Final technical scope: `PM2.5`, `Cascata`, `48 -> 24`
- Final thesis story: repaired benchmark plus compact recurrent-model comparison and failure analysis of `seq2seq_attention`
- Official baseline reference: `XGBoost` run `962ba98b65a44b269d3808eb798c7b86`
- Official recurrent reference: `lstm_direct` run `2189ba5226814e289038d3c384ce5bdc`
- Secondary recurrent reference: `lstm_recursive` run `fb98350af45548918e273b2ef042ae9e`
- Official advanced-model comparison: `seq2seq_attention` run `40b5b80c898c49c7acd1fc8174cdf4b0`
- Evaluated and rejected fallback: `seq2seq_attention` `48 -> 12` run `5f4d1b066d3f44c6998267f8b4a569ba`

## Decision

The final thesis does not claim that the advanced attention-based sequence model is better than simpler alternatives.
Under the repaired causal split and repaired window-level metric contract, `lstm_direct` is the best tested model on headline error, while the repaired `XGBoost` remains the official non-neural baseline reference.

The compact `48 -> 24` comparison now looks like this:

- `overall_mae`: `4.6294` `lstm_direct`, `4.9773` baseline, `5.3524` `lstm_recursive`, `6.5901` `seq2seq_attention`
- `overall_rmse`: `6.8409` `lstm_direct`, `7.2437` baseline, `7.7159` `lstm_recursive`, `9.5887` `seq2seq_attention`
- `peak35_mae`: `23.1072` `lstm_direct`, `23.5918` baseline, `22.3055` `lstm_recursive`, `20.8389` `seq2seq_attention`
- `peak35_under_rate`: `1.0000` `lstm_direct`, `0.9996` baseline, `0.9959` `lstm_recursive`, `0.9171` `seq2seq_attention`

`lstm_direct` is the only tested model that officially beats the repaired baseline under the locked beat-baseline rule, because it improves both `overall_mae` and `overall_rmse` while keeping `peak35_mae` within tolerance.
It still does not satisfy the stronger adequacy gate for the thesis because `peak35_mae` remains far above the `<= 15` target and peak underestimation remains effectively total.

The `48 -> 24` `seq2seq_attention` run reduced peak underestimation relative to the baseline and the simpler LSTMs, but it lost badly on headline error and therefore does not justify the extra complexity.

The `48 -> 12` fallback was worse overall and is rejected:

- `overall_mae`: `9.1638`
- `overall_rmse`: `11.8769`
- `peak35_mae`: `16.4025`
- `h12/h1 MAE`: `3.6082`

## Why This Scope Stays Final

- It now has one clean baseline run and three clean recurrent-model runs under the same repaired protocol.
- `lstm_direct` is a real improvement over the non-neural baseline on headline error, which makes the final table more useful than a pure negative result.
- The stronger peak-aware adequacy target still fails across all tested models, so there is no justification for claiming reliable operational PM2.5 forecasting.
- The fallback `48 -> 12` did not rescue the thesis.
- Reopening `PM10` would require extra threshold, metric, and visualization integration work plus a new experiment chain, while the current PM2.5 evidence already supports a defensible benchmark/failure-analysis thesis.

## Required Artifacts

- Final metrics table: `results/reports/thesis_final_metrics_pm25_cascata.csv`
- Baseline plots: `mlruns/34/962ba98b65a44b269d3808eb798c7b86/artifacts/plots/`
- `lstm_direct` plots: `mlruns/34/2189ba5226814e289038d3c384ce5bdc/artifacts/plots/`
- `lstm_recursive` plots: `mlruns/34/fb98350af45548918e273b2ef042ae9e/artifacts/plots/`
- Final negative comparison plots: `mlruns/34/40b5b80c898c49c7acd1fc8174cdf4b0/artifacts/plots/`
- Rejected fallback plots: `mlartifacts/35/5f4d1b066d3f44c6998267f8b4a569ba/artifacts/plots/`

Recommended presentation plots:

- `prediction_vs_actual.png`
- `error_by_pollution_level.png`
- `horizon_degradation.png`
- `scatter_real_vs_pred.png`

## Limitations Note

- The repaired `PM2.5/Cascata` comparison is reproducible and usable, but peak behavior remains weak across all tested models.
- `lstm_direct` is the best tested model on MAE/RMSE, but its `peak35_under_rate=1.0` shows that the practical reliability of peak forecasts is still poor.
- The current `seq2seq_attention` family did not justify a superiority claim and is worse than both simpler LSTM references on headline error.
- The technical contribution is the repaired evaluation contract, trustworthy compact comparison, and honest limitation analysis, not a strong operational forecasting win.

## Rerun Commands

```bash
PREFECT_API_URL=http://127.0.0.1:4200/api .venv/bin/python scripts/run_locked_scope_baseline.py thesis_pm25_cascata_48x24

PREFECT_API_URL=http://127.0.0.1:4200/api MLFLOW_TRACKING_URI=http://127.0.0.1:5000 PYTHONPATH=/home/portes/TCC/TCC-wsl .venv/bin/python -c "from pipelines.flows.main_experiment import main_experiment_flow; main_experiment_flow(config_name='thesis_pm25_cascata_48x24', config_overrides=['baseline.enabled=false','model=lstm_direct'])"

PREFECT_API_URL=http://127.0.0.1:4200/api MLFLOW_TRACKING_URI=http://127.0.0.1:5000 PYTHONPATH=/home/portes/TCC/TCC-wsl .venv/bin/python -c "from pipelines.flows.main_experiment import main_experiment_flow; main_experiment_flow(config_name='thesis_pm25_cascata_48x24', config_overrides=['baseline.enabled=false','model=lstm_recursive'])"

PREFECT_API_URL=http://127.0.0.1:4200/api MLFLOW_TRACKING_URI=http://127.0.0.1:5000 PYTHONPATH=/home/portes/TCC/TCC-wsl .venv/bin/python -c "from pipelines.flows.main_experiment import main_experiment_flow; main_experiment_flow(config_name='thesis_pm25_cascata_48x24', config_overrides=['baseline.enabled=false'])"

PREFECT_API_URL=http://127.0.0.1:4200/api MLFLOW_TRACKING_URI=http://127.0.0.1:5000 PYTHONPATH=/home/portes/TCC/TCC-wsl .venv/bin/python -c "from pipelines.flows.main_experiment import main_experiment_flow; main_experiment_flow(config_name='thesis_pm25_cascata_48x12', config_overrides=['baseline.enabled=false'])"
```

## Writing Handoff

Use `lstm_direct` as the best-tested headline result, `XGBoost` as the official non-neural baseline, and the `48 -> 24` `seq2seq_attention` run as the main counterexample showing that extra architectural complexity did not pay off here. Treat `48 -> 12` only as rejected fallback evidence, not as a live candidate.
