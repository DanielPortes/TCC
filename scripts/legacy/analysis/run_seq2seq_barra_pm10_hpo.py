from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.legacy.analysis.run_seq2seq_barra_feature_ablation import (  # noqa: E402
    MODEL_STACK,
    PM10_DECODER_EXACT,
    VARIANTS as FEATURE_VARIANTS,
    _build_feature_dataset,
)
from scripts.legacy.analysis.run_seq2seq_improvement_suite import (  # noqa: E402
    _analyze_test_outputs,
    _artifact_cache_dir,
    _artifact_test_outputs_dir,
    _best_checkpoint_epoch,
    _write_json,
)
from scripts.legacy.analysis.run_seq2seq_root_cause_ablation import _amplitude_analysis  # noqa: E402
from scripts.run_quick_experiment import prepare_dataset_simple  # noqa: E402
from src.training.trainer import run_final_model_training, run_optuna_study  # noqa: E402


CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_pm25_barra_longa_centro_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_barra_pm10_hpo_20260509"
EXPERIMENT_NAME = "Seq2Seq_Barra_PM10_HPO_2026_05_09"

COMMON_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    "training.max_epochs_final=36",
    "training.patience_final=8",
    "training.patience_hpo=5",
    "training.accumulate_grad_batches=1",
    "training.dataset_device=auto",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_learning_curves=true",
    "training.log_test_artifacts=true",
    "training.log_test_artifacts_max_rows=2000000",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=3",
    "training.compile_for_hpo=false",
    "training.hpo_fold_specific_imputation=false",
    "dataset.train_window_stride=4",
    "dataset.eval_window_stride=1",
    "model.compile_model=false",
    "data_source.disable_cache=false",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

HPO_SEARCH_SPACE = {
    "model.lr": "choice(0.0002,0.0004,0.0008,0.0012,0.0018,0.0025,0.0035)",
    "model.weight_decay": "choice(0,0.000001,0.000005,0.00001,0.00005,0.0001,0.0005)",
    "model.dropout": "choice(0.05,0.10,0.15,0.20,0.25,0.30)",
    "model.hidden_dim_encoder": "choice(64,96,128,160,192)",
    "model.hidden_dim_decoder": "choice(64,96,128,160,192)",
    "model.num_layers": "choice(1,2,3)",
    "model.input_attention_hidden_dim": "choice(64,96,128)",
    "model.horizon_embedding_dim": "choice(8,16,24,32)",
    "model.loss_config.huber_delta": "choice(0.5,1.0,1.5,2.0,3.0)",
}

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "fixed_long_val_mae",
        "family": "fixed",
        "description": "Mesmo clean_pm10_decoder_proxy, sem HPO, com o mesmo budget final dos HPO.",
        "n_trials": 0,
        "hpo_epochs": 0,
        "monitor_metric": "val/mae",
    },
    {
        "name": "hpo_val_mae",
        "family": "hpo_metric",
        "description": "HPO Optuna buscando hiperparametros para minimizar MAE de validacao.",
        "n_trials": 12,
        "min_completed_trials": 8,
        "hpo_epochs": 18,
        "monitor_metric": "val/mae",
    },
    {
        "name": "hpo_selection_score",
        "family": "hpo_metric",
        "description": "HPO Optuna usando selection_score: MAE geral + pico + viés em pico.",
        "n_trials": 12,
        "min_completed_trials": 8,
        "hpo_epochs": 18,
        "monitor_metric": "val/selection_score",
    },
]


def _compose_cfg(run_name: str, spec: dict[str, Any]):
    overrides = [
        *COMMON_OVERRIDES,
        *MODEL_STACK,
        f"optimization.n_trials={int(spec['n_trials'])}",
        f"optimization.max_epochs={int(spec['hpo_epochs'])}",
        f"+optimization.min_completed_trials={int(spec.get('min_completed_trials', 0))}",
        f"training.monitor_metric_hpo={spec['monitor_metric']}",
        "training.monitor_mode_hpo=min",
        f"training.monitor_metric_final={spec['monitor_metric']}",
        "training.monitor_mode_final=min",
    ]
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=overrides)

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = run_name
    cfg.model.decoder_exog_allowlist_exact = list(PM10_DECODER_EXACT)
    cfg.hydra = {"sweeper": {"params": HPO_SEARCH_SPACE}}
    OmegaConf.set_struct(cfg, True)
    return cfg


def _attention_analysis(test_outputs_dir: Path) -> dict[str, Any]:
    path = test_outputs_dir / "attention_diagnostics.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {f"diag_{key}": value for key, value in payload.items()}


def _clean_pm10_spec() -> dict[str, Any]:
    for spec in FEATURE_VARIANTS:
        if spec["name"] == "clean_pm10_decoder_proxy":
            return dict(spec)
    raise RuntimeError("clean_pm10_decoder_proxy variant not found.")


def _prepare_clean_pm10_dataset() -> tuple[str, dict[str, Any]]:
    cfg = _compose_cfg("barra_pm10_hpo_dataset_base", {"n_trials": 0, "hpo_epochs": 0, "monitor_metric": "val/mae"})
    base_dataset_path = str(prepare_dataset_simple(cfg))
    return _build_feature_dataset(base_dataset_path, _clean_pm10_spec())


def _variant_summary(
    *,
    client: MlflowClient,
    run_id: str,
    run_name: str,
    spec: dict[str, Any],
    dataset_summary: dict[str, Any],
    best_params: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    artifact_dir = _artifact_test_outputs_dir(
        client=client,
        run_id=run_id,
        dst_dir=_artifact_cache_dir(OUTPUT_DIR, run_name),
    )
    return {
        "name": run_name,
        "family": spec["family"],
        "description": spec["description"],
        "run_id": run_id,
        "monitor_metric": spec["monitor_metric"],
        "n_trials": int(spec["n_trials"]),
        "hpo_epochs": int(spec["hpo_epochs"]),
        "best_params": best_params,
        "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
        **dataset_summary,
        **metrics,
        **_analyze_test_outputs(artifact_dir),
        **_amplitude_analysis(artifact_dir),
        **_attention_analysis(artifact_dir),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_names = {
        name.strip()
        for name in os.environ.get("HPO_VARIANTS", "").split(",")
        if name.strip()
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    dataset_path, dataset_summary = _prepare_clean_pm10_dataset()
    print(f"dataset={dataset_path}", flush=True)
    print(
        json.dumps(
            {
                "feature_rows": dataset_summary.get("feature_rows"),
                "feature_numeric_count": dataset_summary.get("feature_numeric_count"),
                "feature_constant_count": dataset_summary.get("feature_constant_count"),
                "feature_min_date": dataset_summary.get("feature_min_date"),
                "feature_max_date": dataset_summary.get("feature_max_date"),
            },
            indent=2,
        ),
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    for spec in VARIANTS:
        if selected_names and spec["name"] not in selected_names:
            continue
        run_name = spec["name"]
        cfg = _compose_cfg(run_name, spec)
        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            if int(spec["n_trials"]) > 0:
                best_params = run_optuna_study(cfg, dataset_path, run_id)
            else:
                best_params = {}
            metrics = run_final_model_training(
                cfg=cfg,
                dataset_path=dataset_path,
                best_params=best_params,
                parent_run_id=run_id,
            )
            row = _variant_summary(
                client=client,
                run_id=run_id,
                run_name=run_name,
                spec=spec,
                dataset_summary=dataset_summary,
                best_params=best_params,
                metrics=metrics,
            )

        per_run_dir = OUTPUT_DIR / run_name
        per_run_dir.mkdir(parents=True, exist_ok=True)
        _write_json(per_run_dir / "summary.json", row)
        rows.append(row)

        print(
            json.dumps(
                {
                    "name": run_name,
                    "run_id": run_id,
                    "monitor_metric": spec["monitor_metric"],
                    "best_params": best_params,
                    "mae": row.get("test/overall_mae"),
                    "rmse": row.get("test/overall_rmse"),
                    "r2": row.get("test/overall_r2"),
                    "mbe": row.get("test/overall_mbe"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                    "h1_mae": row.get("horizon_1_mae"),
                    "h12_mae": row.get("horizon_12_mae"),
                    "h24_mae": row.get("horizon_24_mae"),
                },
                indent=2,
                default=float,
            ),
            flush=True,
        )

        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT_DIR / "seq2seq_barra_pm10_hpo_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_barra_pm10_hpo_summary.json", rows)

    if not rows:
        raise SystemExit("No HPO variants selected.")
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_barra_pm10_hpo_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
