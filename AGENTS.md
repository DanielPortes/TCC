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
