# Final Thesis Decision

## Final Scope

- Final technical scope: `PM2.5`, `Cascata`, `48 -> 24`
- Evaluation contract: observed-only on the same masked targets for all models, including `XGBoost`
- Official baseline reference: `XGBoost` run `b658ef982e5e4eb29509ffb6de2e6ed5`
- Direct LSTM reference: `lstm_direct` run `1e7b329831d249b596f7598b5b5b3138`
- Final champion: `lstm_recursive` run `22368308fa4444a0bd00b8ea60babde6`
- Best seq2seq found after reruns: `seq2seq_attention` run `e15e24f593a349249599e9621446ead9`

## Decision

The repaired final comparison no longer supports the old conclusion that every model loses to `XGBoost`.
After fixing the evaluation mask contract and repairing the recursive use of known future inputs, the ranking is now:

- `lstm_recursive`: `MAE=3.6939`, `RMSE=5.3606`, `R²=0.6314`, `peak35_mae=14.6502`
- `seq2seq_attention`: `MAE=4.7617`, `RMSE=6.8456`, `R²=0.3989`, `peak35_mae=22.3876`
- `xgboost_baseline`: `MAE=4.7686`, `RMSE=6.9033`, `R²=0.3888`, `peak35_mae=22.4811`
- `lstm_direct`: `MAE=4.8230`, `RMSE=6.9653`, `R²=0.3777`, `peak35_mae=22.7535`

The final thesis winner is now `lstm_recursive`, not `lstm_direct`.
That change is structural, not cosmetic: once the recursive model was allowed to consume known future exogenous inputs instead of freezing them after the first step, it became clearly superior on headline error and on peak-aware error.

The best `seq2seq_attention` found in the reruns is no longer a pure failure case.
It now beats both `xgboost_baseline` and `lstm_direct` on `overall_mae`, `overall_rmse`, and `overall_r2`.
However, it still fails the stronger adequacy test because it underestimates essentially every `35+` and `50+` event (`peak35_under_rate=1.0`, `peak50_under_rate=1.0`) and remains far behind the repaired `lstm_recursive` on peaks.

## Interpretation

- The original fairness problem is fixed. All four final models are scored on the same `140,337` observed test targets.
- The original `lstm_recursive` comparison was invalid because the decoder stopped using future covariates after `t+1`. That design bug is fixed and materially changes the outcome.
- The `seq2seq_attention` family improved substantially after reconfiguration.
  It moved from a clearly negative result to a model that is competitive on average error.
- Even after multiple reruns, the seq2seq family still collapses the upper tail too aggressively.
  It became better calibrated globally, but not enough to win on both averages and peaks at the same time.

## Final Position

- Use `lstm_recursive` as the final best model in the thesis.
- Use `XGBoost` as the fair non-neural baseline reference.
- Use the tuned `seq2seq_attention` as evidence that the architecture can surpass simpler baselines on global metrics, but still fails on peak fidelity.
- Present the main technical contribution as the repaired evaluation contract plus the corrected architectural comparison, not as a seq2seq superiority claim.

## Required Artifacts

- Final metrics table: `results/reports/thesis_final_metrics_pm25_cascata.csv`
- Baseline artifacts: `/home/portes/TCC/TCC-wsl/mlruns/555171154295849261/b658ef982e5e4eb29509ffb6de2e6ed5/artifacts`
- `lstm_direct` artifacts: `/home/portes/TCC/TCC-wsl/mlruns/555171154295849261/1e7b329831d249b596f7598b5b5b3138/artifacts`
- `lstm_recursive` artifacts: `/home/portes/TCC/TCC-wsl/mlruns/555171154295849261/22368308fa4444a0bd00b8ea60babde6/artifacts`
- Best `seq2seq_attention` artifacts: `/home/portes/TCC/TCC-wsl/runtime/mlflow/seq2seq_final_store/981748924786578234/e15e24f593a349249599e9621446ead9/artifacts`

## Rerun Commands

```bash
PREFECT_API_URL=http://127.0.0.1:4200/api \
PYTHONPATH=/home/portes/TCC/TCC-wsl \
MLFLOW_TRACKING_URI=file:///home/portes/TCC/TCC-wsl/mlruns \
.venv/bin/python scripts/run_locked_scope_baseline.py thesis_pm25_cascata_48x24

PREFECT_API_URL=http://127.0.0.1:4200/api \
PYTHONPATH=/home/portes/TCC/TCC-wsl \
MLFLOW_TRACKING_URI=file:///home/portes/TCC/TCC-wsl/mlruns \
.venv/bin/python scripts/run_config_flow.py thesis_pm25_cascata_48x24 \
  --override baseline.enabled=false \
  --override optimization.n_trials=0 \
  --override model=lstm_direct

PREFECT_API_URL=http://127.0.0.1:4200/api \
PYTHONPATH=/home/portes/TCC/TCC-wsl \
MLFLOW_TRACKING_URI=file:///home/portes/TCC/TCC-wsl/mlruns \
.venv/bin/python scripts/run_config_flow.py thesis_pm25_cascata_48x24 \
  --override baseline.enabled=false \
  --override optimization.n_trials=0 \
  --override model=lstm_recursive

PREFECT_API_URL=http://127.0.0.1:4200/api \
PYTHONPATH=/home/portes/TCC/TCC-wsl \
MLFLOW_TRACKING_URI=file:///home/portes/TCC/TCC-wsl/runtime/mlflow/seq2seq_final_store \
.venv/bin/python scripts/run_config_flow.py thesis_pm25_cascata_48x24 \
  --override baseline.enabled=false \
  --override optimization.n_trials=0 \
  --override model=seq2seq_attention
```
