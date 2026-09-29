from __future__ import annotations

import json
import logging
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

from pipelines.tasks import model_tasks
from scripts.legacy.analysis.run_seq2seq_imputation_ablation import (
    MODEL_STACK,
    _analyze_test_outputs,
    _amplitude_analysis,
    _artifact_cache_dir,
    _artifact_test_outputs_dir,
    _best_checkpoint_epoch,
    _dataset_quality_summary,
    _target_truth_analysis,
    _write_json,
)
from scripts.run_quick_experiment import prepare_dataset_simple
from src.training.trainer import run_final_model_training


CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_pm25_cmd_sapo_48x24_seq2seq_70_15_15"
EXPERIMENT_NAME = "Seq2Seq_KNN_vs_XGBoost_2026_05_08"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "knn_seq2seq_vs_xgboost_20260508"


COMMON_OVERRIDES = [
    "imputation=knn",
    "optimization.n_trials=0",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    "training.max_epochs_final=12",
    "training.patience_final=4",
    "training.accumulate_grad_batches=1",
    "training.dataset_device=auto",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_learning_curves=false",
    "training.log_test_artifacts=true",
    "training.log_test_artifacts_max_rows=2000000",
    "training.monitor_metric_final=val/selection_score",
    "training.monitor_mode_final=min",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=2",
    "dataset.train_window_stride=4",
    "dataset.eval_window_stride=1",
    "data_source.disable_cache=false",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

SEQ2SEQ_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "model.compile_model=false",
    *COMMON_OVERRIDES,
    *MODEL_STACK,
    "ignore_imputed_target_for_loss=true",
    "ignore_imputed_target_for_metrics=true",
]

XGBOOST_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=true",
    *COMMON_OVERRIDES,
    "baseline.mode=per_experiment",
    "baseline.multi_strategy=multi_output_tree",
    "baseline.horizons=null",
    "baseline.max_horizons=null",
    "baseline.horizon_stride=1",
    "baseline.log_models=false",
    "baseline.append_known_future_inputs=true",
    "baseline.known_future_mode=strict_causal",
    "baseline.include_historical_target=true",
    "baseline.train_window_stride=null",
    "baseline.eval_window_stride=null",
    "baseline.max_bin=64",
    "baseline.max_depth=4",
    "baseline.max_cached_hist_node=2048",
    "baseline.n_estimators=200",
    "baseline.learning_rate=0.05",
    "baseline.subsample=0.8",
    "baseline.colsample_bytree=0.8",
    "baseline.early_stopping_rounds=10",
]


def _compose_cfg(overrides: list[str], run_name: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = run_name
    OmegaConf.set_struct(cfg, True)
    return cfg


def _metric(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    return float(value) if value is not None else None


def _compact_row(name: str, kind: str, run_id: str, dataset_path: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "kind": kind,
        "run_id": run_id,
        "dataset_path": dataset_path,
        "test/overall_mae": _metric(metrics, "test/overall_mae"),
        "test/overall_rmse": _metric(metrics, "test/overall_rmse"),
        "test/overall_mape": _metric(metrics, "test/overall_mape"),
        "test/overall_r2": _metric(metrics, "test/overall_r2"),
        "test/overall_mbe": _metric(metrics, "test/overall_mbe"),
        "test/timeline_overall_mae": _metric(metrics, "test/timeline_overall_mae"),
        "test/horizon_1_mae": _metric(metrics, "test/horizon_1_mae"),
        "test/horizon_6_mae": _metric(metrics, "test/horizon_6_mae"),
        "test/horizon_12_mae": _metric(metrics, "test/horizon_12_mae"),
        "test/horizon_24_mae": _metric(metrics, "test/horizon_24_mae"),
    }


def _xgb_child_run_id(client: MlflowClient, experiment_id: str, parent_run_id: str) -> str:
    children = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.mlflow.parentRunId = '{parent_run_id}' "
            "and tags.model_type = 'xgboost_baseline'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return children[0].info.run_id if children else parent_run_id


def _run_xgboost_without_prefect(dataset_path: str, cfg, parent_run_id: str) -> dict[str, float]:
    logger = logging.getLogger("xgboost-baseline-direct")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler(sys.stdout))

    original_get_run_logger = model_tasks.get_run_logger
    original_create_artifact = model_tasks.create_markdown_artifact_on_root_flow
    model_tasks.get_run_logger = lambda: logger
    model_tasks.create_markdown_artifact_on_root_flow = lambda **_: None
    try:
        return model_tasks.train_evaluate_xgboost_baseline_task.fn(
            dataset_path=dataset_path,
            cfg_full=cfg,
            mlflow_parent_run_id=parent_run_id,
        )
    finally:
        model_tasks.get_run_logger = original_get_run_logger
        model_tasks.create_markdown_artifact_on_root_flow = original_create_artifact


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {EXPERIMENT_NAME}")

    seq_cfg = _compose_cfg(SEQ2SEQ_OVERRIDES, "seq2seq_attention_knn_masked_huber")
    dataset_path = str(prepare_dataset_simple(seq_cfg))

    rows: list[dict[str, Any]] = []

    print("\n=== seq2seq_attention_knn_masked_huber ===", flush=True)
    with mlflow.start_run(run_name=seq_cfg.run_name_tag) as run:
        seq_metrics = run_final_model_training(
            cfg=seq_cfg,
            dataset_path=dataset_path,
            best_params={},
            parent_run_id=run.info.run_id,
        )
        seq_artifacts = _artifact_test_outputs_dir(
            client=client,
            run_id=run.info.run_id,
            dst_dir=_artifact_cache_dir(OUTPUT_DIR, "seq2seq_attention_knn_masked_huber"),
        )
        seq_row = {
            **_compact_row(seq_cfg.run_name_tag, "seq2seq_attention", run.info.run_id, dataset_path, seq_metrics),
            "best_checkpoint_epoch": _best_checkpoint_epoch(run.info.run_id, experiment_name=EXPERIMENT_NAME),
            **_analyze_test_outputs(seq_artifacts),
            **_amplitude_analysis(seq_artifacts),
            **_target_truth_analysis(dataset_path, seq_artifacts),
            **_dataset_quality_summary(dataset_path),
        }
        rows.append(seq_row)
        mlflow.log_metrics(
            {
                "comparison_test_mae": seq_row["test/overall_mae"],
                "comparison_test_rmse": seq_row["test/overall_rmse"],
            }
        )

    xgb_cfg = _compose_cfg(XGBOOST_OVERRIDES, "xgboost_knn_multi_output_tree")
    print("\n=== xgboost_knn_multi_output_tree ===", flush=True)
    parent_run = mlflow.start_run(run_name=xgb_cfg.run_name_tag)
    xgb_parent_run_id = parent_run.info.run_id
    mlflow.end_run()
    xgb_metrics = _run_xgboost_without_prefect(
        dataset_path=dataset_path,
        cfg=xgb_cfg,
        parent_run_id=xgb_parent_run_id,
    )
    child_run_id = _xgb_child_run_id(client, experiment.experiment_id, xgb_parent_run_id)
    xgb_row = _compact_row(xgb_cfg.run_name_tag, "xgboost_baseline", child_run_id, dataset_path, xgb_metrics)
    with mlflow.start_run(run_id=xgb_parent_run_id):
        rows.append(xgb_row)
        mlflow.log_metrics(
            {
                "comparison_test_mae": xgb_row["test/overall_mae"],
                "comparison_test_rmse": xgb_row["test/overall_rmse"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "knn_seq2seq_vs_xgboost_summary.csv", index=False)
    _write_json(OUTPUT_DIR / "knn_seq2seq_vs_xgboost_summary.json", rows)
    print("\n" + df.to_string(index=False), flush=True)
    print(f"\nSaved summary to {OUTPUT_DIR / 'knn_seq2seq_vs_xgboost_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
