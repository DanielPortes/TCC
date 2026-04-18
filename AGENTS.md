# Thesis Rescue Map

This repository exists to turn a messy air-pollution forecasting thesis into a defensible, reproducible study with clear scope, solid metrics, and presentable plots.

## Source Of Truth

Use this priority order when deciding what is true:

1. Versioned code and configs under `src/`, `pipelines/`, `configs/`, `scripts/ablation/`
2. Tests under `tests/`
3. Reproducible data and run artifacts under `data/`, `runtime/`, `mlruns/`, `mlartifacts/`
4. Historical summaries under `runtime/reports/` and `results/reports/`
5. Narrative docs such as `README.md` and `docs/TCC_DOSSIE_UNIFICADO.md`

If docs, code, and stored results disagree, trust runnable code plus raw artifacts. Log the contradiction in `STATUS.md` before acting on it.

## Current Control Points

- Official data root: `data/ibirite/`
- Default data source and target: `configs/data_source/default_source.yaml`
- Default period: `configs/period/consolidated.yaml`
- Default task shape: `configs/experiment/seq_len_24h.yaml`
- Default training stack: `configs/base_config.yaml`
- Official sequential ablation entry point: `scripts/ablation/run_tcc_ablation.py`
- Main execution flow: `pipelines/flows/main_experiment.py`
- Data split / imputation / report generation: `pipelines/tasks/data_tasks.py`
- Training runtime behavior: `src/training/trainer.py`
- Metric computation and test aggregation behavior: `src/models/base.py`

## What Is In Scope

- Deciding the final thesis task, not preserving old assumptions
- Verifying the split, metrics, baselines, and model comparison protocol
- Rebuilding a clean baseline and a compact comparison matrix
- Producing final metrics tables and plots for the chosen scope

## What Is Legacy Until Re-Verified

- Most of `analysis/`
- Most ad hoc runs under `runtime/training/`
- CSV summaries in `results/reports/`
- Any narrative that assumes the stored ablation chain is already trustworthy end to end

Known sharp edge: `runtime/reports/ablation/tcc_ablation_20260320_152900.json` contains winner information, but its propagated `final_state` is not automatically trustworthy. Check the winning run params directly.

## Commands That Matter

- `source .venv/bin/activate`
- `.venv/bin/python -m pytest -q`
- `.venv/bin/python scripts/ablation/run_tcc_ablation.py --step all --smoke`
- `bash scripts/ablation/run_step3_architectures.sh`
- `make start-stack`
- `make stop-stack`

## Validation Rules

- Run tests before trusting a new pipeline change.
- Prefer smoke validation before long training.
- For reported performance, inspect raw prediction artifacts or code paths, not only summary CSVs.
- Treat `STATUS.md` as the live handoff and decision log.

