from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.legacy.analysis.run_seq2seq_improvement_suite import (
    _analyze_test_outputs,
    _artifact_cache_dir,
    _artifact_test_outputs_dir,
    _best_checkpoint_epoch,
    _prepare_dataset_for_cfg,
    _write_json,
)
from scripts.legacy.analysis.run_seq2seq_open_hypotheses import VARIANTS, _compose_cfg
from src.training.trainer import run_final_model_training, run_optuna_study

OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_hpo_followup_2026_04_21"
EXPERIMENT_NAME = "Seq2Seq_HPO_Followup_2026_04_21"


def _find_variant(name: str) -> dict[str, Any]:
    for spec in VARIANTS:
        if spec["name"] == name:
            return spec
    raise KeyError(f"Unknown variant: {name}")


def main() -> None:
    base_variant_name = str(os.environ.get("BASE_VARIANT_NAME", "semi_direct_decoder") or "semi_direct_decoder")
    n_trials = int(os.environ.get("HPO_TRIALS", "8") or 8)
    max_epochs = int(os.environ.get("HPO_MAX_EPOCHS", "12") or 12)
    run_name = str(os.environ.get("RUN_NAME", f"{base_variant_name}_hpo_final") or f"{base_variant_name}_hpo_final")

    spec = _find_variant(base_variant_name)
    hpo_overrides = [
        *spec["overrides"],
        f"optimization.n_trials={n_trials}",
        f"optimization.max_epochs={max_epochs}",
        "training.n_splits_validation=1",
        "training.patience_hpo=4",
        "training.cv_val_size_ratio=0.15",
        "training.compile_for_hpo=false",
        f"mlflow.experiment_name={EXPERIMENT_NAME}",
    ]
    cfg = _compose_cfg(hpo_overrides, run_name)
    dataset_path = _prepare_dataset_for_cfg(cfg)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    print(f"=== {run_name} ===", flush=True)
    print(spec["description"], flush=True)
    print(f"dataset={dataset_path}", flush=True)
    print(f"hpo_trials={n_trials} hpo_max_epochs={max_epochs}", flush=True)

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        best_params = run_optuna_study(cfg, dataset_path, parent_run_id=run_id)
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=best_params,
            parent_run_id=run_id,
        )

        test_outputs_dir = _artifact_test_outputs_dir(
            client=client,
            run_id=run_id,
            dst_dir=_artifact_cache_dir(OUTPUT_DIR, run_name),
        )
        analysis = _analyze_test_outputs(test_outputs_dir)

        row = {
            "name": run_name,
            "base_name": base_variant_name,
            "description": spec["description"],
            "run_id": run_id,
            "dataset_path": dataset_path,
            "seed": int(cfg.seed),
            "hpo_trials": n_trials,
            "hpo_max_epochs": max_epochs,
            "best_params_json": json.dumps(best_params, sort_keys=True),
            "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
            **metrics,
            **analysis,
        }

        per_run_dir = OUTPUT_DIR / run_name
        per_run_dir.mkdir(parents=True, exist_ok=True)
        _write_json(per_run_dir / "summary.json", row)
        _write_json(per_run_dir / "best_params.json", best_params)
        print(
            json.dumps(
                {
                    "name": run_name,
                    "run_id": run_id,
                    "best_params": best_params,
                    "overall_mae": row.get("test/overall_mae"),
                    "overall_rmse": row.get("test/overall_rmse"),
                    "overall_r2": row.get("test/overall_r2"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                    "h24_over_h1": row.get("horizon_last_over_h1"),
                },
                indent=2,
                default=float,
            ),
            flush=True,
        )

    rows = []
    for summary_path in OUTPUT_DIR.glob("*/summary.json"):
        rows.append(json.loads(summary_path.read_text(encoding="utf-8")))
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "seq2seq_hpo_followup_summary.csv", index=False)
    _write_json(OUTPUT_DIR / "seq2seq_hpo_followup_summary.json", rows)
    print(f"Saved summary to {OUTPUT_DIR / 'seq2seq_hpo_followup_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
