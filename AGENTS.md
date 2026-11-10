# Repository Guidelines

## Project Structure & Module Organization
`src/` holds reusable domain code: `data/`, `models/`, `training/`, and `visualization/`. `pipelines/flows/` contains Prefect entrypoints, while `pipelines/tasks/` and `pipelines/utils/` hold orchestration helpers. Hydra config composition lives in `configs/` with grouped settings such as `model/`, `experiment/`, `imputation/`, `feature_set/`, and `period/`. Use `scripts/thesis/` for the official experimental protocol and analysis; old exploratory campaigns were removed and live only in git tag `legacy-exploratory-campaigns` (do not treat their numbers as truth); `scripts/data/` and `scripts/analysis/` (EDA only) are one-off utilities, not shared library logic. Tests live in `tests/`. Treat `mlruns/`, `mlartifacts/`, `runtime/`, `plots/`, and `results/` as generated outputs.

## Build, Test, and Development Commands
Create the local environment with `python -m venv .venv` and install dependencies via `.venv/bin/pip install -r requirements.txt`. Start local orchestration services with `make start-stack`; stop them with `make stop-stack`. List runnable Hydra configs with `make list-run-configs`. Run a specific experiment with `make run-config CONFIG=<name>`. For a fast end-to-end check, use the protocol smoke run described below (`run_protocol ... --smoke`); `make run-smoke-test` and `scripts/run_smoke_test.sh` point to a config that no longer exists. Run tests with `.venv/bin/pytest -q` or narrow the scope, for example `.venv/bin/pytest -q tests/test_models.py`.

## Coding Style & Naming Conventions
Follow the existing Python style: 4-space indentation, `snake_case` for modules, functions, and config names, and `PascalCase` for classes. Add explicit type hints to new public functions and keep comments brief and technical. Keep reusable modeling or preprocessing logic in `src/`; keep Prefect and Hydra wiring in `pipelines/`. No formatter or linter config is checked in, so match the surrounding code and keep imports and docstrings consistent with nearby modules.

## Testing Guidelines
Pytest is the standard test runner. Add or update `tests/test_*.py` files close to the affected area, such as `tests/test_data_processing.py` or `tests/test_models.py`. Prefer focused unit tests first, then run a smoke path when you touch configs, flows, or training orchestration. Changes that affect metrics, splits, or leakage checks should include regression assertions.

## Commit & Pull Request Guidelines
Recent history mostly uses short imperative commits with conventional prefixes, for example `feat(config): ...`, `fix(config): ...`, `refactor(scope): ...`, and `docs(scope): ...`. Keep scopes narrow and mention the subsystem or config group changed. Pull requests should summarize pipeline impact, list the commands or tests run, link the related issue or thesis task, and include key metric deltas or artifact paths when results change.

## Local State & Data
Do not commit `.env` files, raw data extracts, or local service state. `make nuke-db` is destructive: it removes local Prefect, MLflow, Optuna, and artifact state.

## Official Experimental Protocol (current source of truth)
All final results must come from `scripts/thesis/` under `configs/thesis_protocol.yaml` (see `docs/PROTOCOLO_EXPERIMENTAL.md`). Key rules:
- Every model shares the same training protocol; each case in `scripts/thesis/protocol.py` changes one factor (architecture, loss, residual baseline, event loss, feature contract) and `tests/test_thesis_protocol.py` enforces it.
- Split is by dates: train until 2019-10-21 14:30, validation until 2020-05-27 06:30, test afterwards (jun-dec/2020 + 2021-2023, reported separately; tables and text call them "teste preliminar" and "teste final", while code keys remain `teste_historico` and `holdout`).
- HPO is walk-forward with fold-specific imputation and causal PM10 proxies (`src/data/thesis_dataset.py`); never impute the whole series before forming folds.
- Report WAPE/sMAPE next to MAE/RMSE/R2; compare models with paired block bootstrap and Diebold-Mariano (`src/evaluation/`), never with raw point differences alone.
- Do not select variants by looking at the test period; the historical test block was already consulted in earlier campaigns.
- XGBoost and Ridge are direct per-horizon models (one model per hour, all windows whose target at that hour was observed); the old multi_output_tree needed 24 observed targets per window (~70% of windows dropped) and exhausted the 8 GB GPU. XGBoost uses the GPU when available and the CPU otherwise (`THESIS_XGB_DEVICE` forces one); a GPU out-of-memory trial is pruned and counted, never retried on CPU.
- `src/models/seq2seq_attention.py` is the lean version (semi-direct decoder, single-head additive attention). Removed options raise `ValueError` (see `REMOVED_OPTIONS`); `tests/test_seq2seq_golden.py` pins outputs of every protocol case and `tests/test_reference_implementations.py` compares attention, losses, DM test and bootstrap with independent reference implementations. Regenerate golden files only when behaviour is meant to change (`python -m scripts.thesis.seq2seq_golden --write`).
- Seeds: 4 in `primary`, 3 elsewhere. Window sensitivity (`window` group) is judged on validation MAE only.
- Run `THESIS_OUTPUT_DIR=/tmp/x python -m scripts.thesis.run_protocol all --group primary --smoke` to validate code changes without touching official outputs.

## Historical Sapo PM2.5 findings (earlier campaign, pre-protocol; exploratory)
These numbers came from campaigns whose training protocols differed across models (window stride, epochs, loss, HPO budget) and whose Seq2Seq variant was selected by looking at the test block. Use them as context only.
- Feature contract `clean_pm10_decoder_proxy`: clean hourly Sapo dataset, linear imputation, imputed target values excluded from loss/metrics, `PM2.5`, `PM10`, their `__miss` flags, time/Fourier columns and two causal PM10 decoder features (`PM10_proxy_exante` = PM10(t-24); `PM10_trend_exante` = PM10(t-24) - PM10(t-27)). Do not re-add sparse meteorological/gas variables unless explicitly testing a new hypothesis.
- Previous best by MAE (seed 42, old test block): `lstm_direct` with the HPO-selected parameters `lr=0.007`, `weight_decay=5e-5`, `dropout=0.2`, `hidden_dim=256`, `num_layers=3`, `pooling=mean`, `huber_delta=2.0` (source: `sapo_final_pre_delivery_suite_20260510/cv_hpo_summary.csv`; an older note listed the script's fallback defaults `lr=0.0025, num_layers=1, pooling=attention`, which were NOT the values used). MAE 2.7713, RMSE 3.8346, R2 0.5154; four-seed mean MAE 2.8055.
- Previous new Seq2Seq (weighted L1 + event auxiliary loss + lag buckets, stride 2): MAE 2.8132, best peak/event behaviour (Peak35 MAE 11.08). Paired block bootstrap showed a statistical tie with LSTM direct in MAE (CI of the difference contains zero) and a consistent advantage on the 21 high-concentration events.
- Best naive reference: 24 h moving average (MAE 3.0377). Ridge on lags reached MAE 2.7635 on a slightly different coverage.
- Artifacts: `runtime/reports/sapo_final_new_seq2seq_suite_20260522/` (historical).

