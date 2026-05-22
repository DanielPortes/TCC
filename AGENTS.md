# Repository Guidelines

## Project Structure & Module Organization
`src/` holds reusable domain code: `data/`, `models/`, `training/`, and `visualization/`. `pipelines/flows/` contains Prefect entrypoints, while `pipelines/tasks/` and `pipelines/utils/` hold orchestration helpers. Hydra config composition lives in `configs/` with grouped settings such as `model/`, `experiment/`, `imputation/`, `feature_set/`, and `period/`. Use `scripts/analysis/`, `scripts/ablation/`, and `scripts/data/` for one-off utilities, not shared library logic. Tests live in `tests/`. Treat `mlruns/`, `mlartifacts/`, `runtime/`, `plots/`, and `results/` as generated outputs.

## Build, Test, and Development Commands
Create the local environment with `python -m venv .venv` and install dependencies via `.venv/bin/pip install -r requirements.txt`. Start local orchestration services with `make start-stack`; stop them with `make stop-stack`. List runnable Hydra configs with `make list-run-configs`. Run a specific experiment with `make run-config CONFIG=smoke_test_config`. For a fast end-to-end check, use `bash scripts/run_smoke_test.sh` or `make run-smoke-test`. Run tests with `.venv/bin/pytest -q` or narrow the scope, for example `.venv/bin/pytest -q tests/test_models.py`.

## Coding Style & Naming Conventions
Follow the existing Python style: 4-space indentation, `snake_case` for modules, functions, and config names, and `PascalCase` for classes. Add explicit type hints to new public functions and keep comments brief and technical. Keep reusable modeling or preprocessing logic in `src/`; keep Prefect and Hydra wiring in `pipelines/`. No formatter or linter config is checked in, so match the surrounding code and keep imports and docstrings consistent with nearby modules.

## Testing Guidelines
Pytest is the standard test runner. Add or update `tests/test_*.py` files close to the affected area, such as `tests/test_data_processing.py` or `tests/test_models.py`. Prefer focused unit tests first, then run a smoke path when you touch configs, flows, or training orchestration. Changes that affect metrics, splits, or leakage checks should include regression assertions.

## Commit & Pull Request Guidelines
Recent history mostly uses short imperative commits with conventional prefixes, for example `feat(config): ...`, `fix(config): ...`, `refactor(scope): ...`, and `docs(scope): ...`. Keep scopes narrow and mention the subsystem or config group changed. Pull requests should summarize pipeline impact, list the commands or tests run, link the related issue or thesis task, and include key metric deltas or artifact paths when results change.

## Local State & Data
Do not commit `.env` files, raw data extracts, or local service state. `make nuke-db` is destructive: it removes local Prefect, MLflow, Optuna, and artifact state.

## Experiment Knowledge: Sapo PM2.5
For the CMD Sapo hourly 48x24 forecasting task, the best current feature contract is `clean_pm10_decoder_proxy`. It means:
- Use the clean hourly Sapo dataset, 70/15/15 split, linear imputation, and keep imputed target values out of loss and metrics.
- Keep only `PM2.5`, `PM10`, their `__miss` flags, time/Fourier columns, and two causal decoder features derived from PM10.
- `PM10_proxy_exante` is PM10 at the same hour one day earlier (`t-24`).
- `PM10_trend_exante` is the causal trend `PM10(t-24) - PM10(t-27)`.
- For DL decoder/future inputs, allow known-future features only through `sin_*`, `cos_*`, `PM10_proxy_exante`, and `PM10_trend_exante`.
- Do not re-add sparse meteorological/gas variables for Sapo unless explicitly testing a new hypothesis; they were mostly absent and added noise.

Best current Sapo model is still `lstm_direct_clean_pm10_hpo`, not seq2seq. Configuration:
- Model: `lstm_direct`, `use_known_future_inputs=true`, `known_future_mode=strict_causal`.
- HPO params: `lr=0.0025`, `weight_decay=1e-5`, `dropout=0.2`, `hidden_dim=256`, `num_layers=1`, `pooling=attention`, `loss_config.type=huber`, `loss_config.huber_delta=1.0`.
- Final seed-42 test metrics: `MAE=2.7713`, `RMSE=3.8346`, `R2=0.5154`, `h1 MAE=2.6725`, `h24 MAE=2.8670`, `Peak35 MAE=13.6112`.
- Four-seed mean: `MAE=2.8055`.
- Artifacts: `runtime/reports/sapo_final_new_seq2seq_suite_20260522/`.

Other Sapo results on the same `clean_pm10_decoder_proxy` contract:
- New seq2seq reference `reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_mw105`: second by seed-42 MAE and best for peak/event behavior. Seed-42 metrics: `MAE=2.8132`, `RMSE=3.8799`, `R2=0.5039`, `h1 MAE=2.6222`, `h24 MAE=2.9138`, `Peak35 MAE=11.0815`, `Peak50 MAE=20.0331`, event MAE `12.4138`, p99 prediction `32.50`. Four-seed mean: `MAE=2.8218`, `Peak35 MAE=11.5855`.
- `xgboost_clean_pm10_hpo`: still competitive but below LSTM direct and the new seq2seq on the final seed-42 suite. `MAE=2.8786`, `h1 MAE=2.5618`.
- Canonical `seq2seq_attention_clean_pm10_hpo`: `MAE=2.8811` on seed 42, behind the new seq2seq variant.
- `lstm_recursive_clean_pm10_hpo`: four-seed best `RMSE=3.8006` and `R2=0.5239`, but not best by MAE and has bias issues.
- `seq2seq_basic_clean_pm10_hpo`: worse than attention variants. Seed-42 `MAE=2.9553`.
