#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.utils import config_materialization as cm
from src.training.trainer import (
    _apply_model_runtime_safety_overrides,
    _auto_select_precision,
    _get_gpu_info,
    run_final_model_training,
)


CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_NAME = "ablation_new/step3_architectures_sapo_70_15_15"

VARIANTS: dict[str, list[str]] = {
    "control": [],
    "patience8": ["training.patience_final=8"],
    "patience10": ["training.patience_final=10"],
    "batch4096": [
        "training.batch_size_train=4096",
        "training.batch_size_val=8192",
        "training.batch_size_test=8192",
    ],
    "bf16": ["training.precision=bf16-mixed"],
    "compile_on": ["pipeline.model.compile_model=true"],
    "artifacts_min": [
        "training.log_test_artifacts=false",
        "training.log_learning_curves=false",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run direct DL runtime A/B tests without Prefect orchestration."
    )
    parser.add_argument("--config-name", default=DEFAULT_CONFIG_NAME)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument(
        "--experiment-name",
        default=f"TCC_DL_Runtime_AB_Sapo_70_15_15_{datetime.now():%Y%m%d_%H%M%S}",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to runtime/reports/dl_runtime_ablation_<timestamp>.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=list(VARIANTS),
        choices=list(VARIANTS),
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset of model names.",
    )
    return parser.parse_args()


def default_best_params(cfg: DictConfig) -> dict[str, Any]:
    params: dict[str, Any] = {
        "lr": cfg.model.lr,
        "dropout": cfg.model.dropout,
    }
    for key in (
        "hidden_dim",
        "hidden_dim_encoder",
        "hidden_dim_decoder",
        "num_layers",
        "d_inner",
        "n_layers",
        "segment_len",
        "weight_decay",
    ):
        if key in cfg.model:
            params[key] = cfg.model[key]
    return params


def materialize_variant(
    config_name: str,
    experiment_name: str,
    variant_name: str,
) -> list[DictConfig]:
    overrides = [
        "baseline.enabled=false",
        f"mlflow.experiment_name={experiment_name}",
        *VARIANTS[variant_name],
    ]
    raw_cfg = cm.load_hydra_config(
        config_name,
        config_dir=CONFIGS_DIR,
        overrides=overrides,
    )
    raw_cfg = cm.apply_ablation_guardrails(raw_cfg)
    return cm.expand_campaign_configs(
        raw_cfg,
        config_dir=CONFIGS_DIR,
        source_config_name=config_name,
    )


def with_variant_run_name(cfg: DictConfig, variant_name: str) -> DictConfig:
    run_cfg = deepcopy(cfg)
    OmegaConf.set_struct(run_cfg, False)
    OmegaConf.update(
        run_cfg,
        "run_name_tag",
        f"{variant_name}_{run_cfg.run_name_tag}",
        force_add=True,
    )
    OmegaConf.set_struct(run_cfg, True)
    return run_cfg


def effective_runtime_preview(cfg: DictConfig) -> dict[str, Any]:
    preview = deepcopy(cfg)
    OmegaConf.set_struct(preview, False)
    gpu_info = _get_gpu_info()
    precision = _auto_select_precision(preview.training, gpu_info)
    OmegaConf.update(preview, "training.precision", precision)
    _apply_model_runtime_safety_overrides(preview, gpu_info)
    return {
        "effective_precision": preview.training.get("precision"),
        "effective_batch_size_train": int(preview.training.get("batch_size_train")),
        "effective_batch_size_val": int(preview.training.get("batch_size_val")),
        "effective_batch_size_test": int(preview.training.get("batch_size_test")),
        "effective_accumulate_grad_batches": int(
            preview.training.get("accumulate_grad_batches", 1)
        ),
    }


def metric(metrics: dict[str, float], key: str) -> float | None:
    value = metrics.get(key)
    return float(value) if value is not None else None


def run_one(
    cfg: DictConfig,
    dataset_path: Path,
    variant_name: str,
    client: MlflowClient,
) -> dict[str, Any]:
    run_name = cfg.run_name_tag
    data_contract_key = cm.data_preparation_contract_key(cfg)
    requested_params = {
        "requested_precision": cfg.training.get("precision"),
        "requested_batch_size_train": int(cfg.training.get("batch_size_train")),
        "requested_batch_size_val": int(cfg.training.get("batch_size_val")),
        "requested_batch_size_test": int(cfg.training.get("batch_size_test")),
        "requested_patience_final": int(cfg.training.get("patience_final")),
        "requested_compile_model": bool(cfg.model.get("compile_model", False)),
        "requested_log_test_artifacts": cfg.training.get("log_test_artifacts"),
        "requested_log_learning_curves": cfg.training.get("log_learning_curves"),
    }
    effective_params = effective_runtime_preview(cfg)

    run = mlflow.start_run(run_name=run_name)
    run_id = run.info.run_id
    started = time.perf_counter()
    status = "FINISHED"
    error: str | None = None
    returned_metrics: dict[str, float] = {}
    try:
        mlflow.set_tags(
            {
                "ablation.kind": "dl_runtime",
                "ablation.variant": variant_name,
                "config.selected.model": str(cfg.model.name),
            }
        )
        mlflow.log_params(
            {
                "ablation_variant": variant_name,
                "dataset_path": str(dataset_path),
                "dataset_contract_key": data_contract_key,
                "model_name": str(cfg.model.name),
                "run_name_tag": str(cfg.run_name_tag),
                **requested_params,
                **effective_params,
            }
        )
        returned_metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=str(dataset_path),
            best_params=default_best_params(cfg),
            parent_run_id=run_id,
        )
    except Exception as exc:
        status = "FAILED"
        error = repr(exc)
        mlflow.set_tag("ablation.error", error)
    finally:
        elapsed = time.perf_counter() - started
        try:
            mlflow.log_metric("runtime/direct_final_training_seconds", elapsed)
        except Exception:
            pass
        mlflow.end_run(status=status)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    run_data = client.get_run(run_id).data
    metrics = {**returned_metrics, **run_data.metrics}
    return {
        "variant": variant_name,
        "model": str(cfg.model.name),
        "run_name": run_name,
        "run_id": run_id,
        "status": status,
        "error": error,
        "duration_s": elapsed,
        "epochs_trained": metric(metrics, "epochs_trained"),
        "best_monitor_metric": metric(metrics, "best_monitor_metric"),
        "test_overall_mae": metric(metrics, "test/overall_mae"),
        "test_overall_rmse": metric(metrics, "test/overall_rmse"),
        "test_overall_mape": metric(metrics, "test/overall_mape"),
        "test_overall_mbe": metric(metrics, "test/overall_mbe"),
        "test_selection_score": metric(metrics, "test/selection_score"),
        "test_peak_mae": metric(metrics, "test/peak_mae"),
        "test_peak_mbe": metric(metrics, "test/peak_mbe"),
        **requested_params,
        **effective_params,
    }


def write_summary(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "summary.csv", index=False)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, default=str)


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_ROOT
        / "runtime"
        / "reports"
        / f"dl_runtime_ablation_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(args.experiment_name)
    client = MlflowClient()

    rows: list[dict[str, Any]] = []
    for variant_name in args.variants:
        materialized = materialize_variant(
            args.config_name,
            args.experiment_name,
            variant_name,
        )
        if args.models:
            selected_models = set(args.models)
            materialized = [
                run_cfg
                for run_cfg in materialized
                if str(run_cfg.model.name) in selected_models
            ]
        print(
            f"\n=== Variant {variant_name}: {len(materialized)} model(s), "
            f"experiment={args.experiment_name} ===",
            flush=True,
        )
        for cfg in materialized:
            run_cfg = with_variant_run_name(cfg, variant_name)
            print(f"--- Running {run_cfg.run_name_tag}", flush=True)
            row = run_one(run_cfg, dataset_path, variant_name, client)
            rows.append(row)
            write_summary(rows, output_dir)
            print(
                f"--- Done {row['run_name']}: {row['status']} "
                f"{row['duration_s'] / 60:.2f} min "
                f"MAE={row.get('test_overall_mae')}",
                flush=True,
            )

    write_summary(rows, output_dir)
    print(f"\nSummary written to: {output_dir / 'summary.csv'}", flush=True)
    print(f"MLflow experiment: {args.experiment_name}", flush=True)


if __name__ == "__main__":
    main()
