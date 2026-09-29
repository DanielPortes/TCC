from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.legacy.analysis.run_seq2seq_improvement_suite import (
    _analyze_test_outputs,
    _artifact_cache_dir,
    _artifact_test_outputs_dir,
    _best_checkpoint_epoch,
    _write_json,
)
from scripts.legacy.analysis.run_seq2seq_root_cause_ablation import _amplitude_analysis
from scripts.run_quick_experiment import prepare_dataset_simple
from src.training.trainer import run_final_model_training


CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_pm25_cmd_sapo_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_hourly_vs_daily_ablation_20260508"
EXPERIMENT_NAME = "Seq2Seq_Hourly_vs_Daily_Ablation_2026_05_08"
DAILY_MIN_OBSERVED_FRACTION = 0.75

BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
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
    "training.monitor_metric_final=val/mae",
    "training.monitor_mode_final=min",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=2",
    "dataset.train_window_stride=4",
    "dataset.eval_window_stride=1",
    "model.compile_model=false",
    "data_source.disable_cache=false",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

COMMON_MODEL_STACK = [
    "model.residual_learning=true",
    "model.residual_baseline_mode=lag_ensemble",
    "model.decoder_strategy=semi_direct",
    "model.horizon_embedding_dim=16",
    "model.use_input_attention_encoder=true",
    "model.input_attention_mode=contextual",
    "model.input_attention_hidden_dim=96",
    "model.input_attention_use_softmax=false",
    "model.use_decoder_exog_gate=false",
    "model.attention_conditioning=current_state",
    "model.attention_bias_mode=none",
    "model.attention_recency_strength=0.0",
    "model.attention_seasonal_strength=0.0",
    "model.attention_num_heads=1",
    "model.attention_score_type=additive",
    "model.attention_score_activation=softmax",
    "model.attention_temperature=1.0",
    "model.attention_group_mode=none",
    "model.attention_local_window=0",
    "model.attention_local_center=none",
    "model.attention_query_use_horizon=false",
    "model.attention_query_use_decoder_exog=false",
    "model.attention_guidance_weight=0.0",
    "model.aux_event.loss_weight=0.0",
    "model.loss_config.type=huber",
    "model.loss_config.huber_delta=1.0",
    "ignore_imputed_target_for_loss=true",
    "ignore_imputed_target_for_metrics=true",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "hourly_48x24",
        "granularity": "hourly",
        "description": "Controle horario original: 48h de entrada -> 24h de previsao.",
        "overrides": [
            *COMMON_MODEL_STACK,
            "experiment.name=seq_len_48x24_cmd_sapo_70_15_15",
            "experiment.in_seq_len=48",
            "experiment.out_seq_len=24",
            "model.residual_baseline_lags=[24,48]",
            "++dataset.freq=h",
            "dataset.train_window_stride=4",
            "dataset.eval_window_stride=1",
        ],
    },
    {
        "name": "daily_2x1_aggregate",
        "granularity": "daily",
        "description": "Dataset horario agregado por dia: 2 dias de entrada -> 1 dia de previsao.",
        "overrides": [
            *COMMON_MODEL_STACK,
            "experiment.name=seq_len_2x1_daily_cmd_sapo_70_15_15",
            "experiment.in_seq_len=2",
            "experiment.out_seq_len=1",
            "model.residual_baseline_lags=[1,2]",
            "++dataset.freq=D",
            "dataset.train_window_stride=1",
            "dataset.eval_window_stride=1",
            "training.batch_size_train=256",
            "training.batch_size_val=512",
            "training.batch_size_test=512",
        ],
    },
]


def _compose_cfg(overrides: list[str], variant_name: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=[*BASE_OVERRIDES, *overrides])
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = variant_name
    OmegaConf.set_struct(cfg, True)
    return cfg


def _load_existing_rows() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not OUTPUT_DIR.exists():
        return rows
    for summary_path in OUTPUT_DIR.glob("*/summary.json"):
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        name = str(payload.get("name", "")).strip()
        if name:
            rows[name] = payload
    return rows


def _attention_analysis(test_outputs_dir: Path) -> dict[str, Any]:
    path = test_outputs_dir / "attention_diagnostics.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {f"diag_{key}": value for key, value in payload.items()}


def _aggregate_processed_dataset_daily(hourly_dataset_path: str) -> tuple[str, dict[str, Any]]:
    hourly_path = Path(hourly_dataset_path)
    df = pd.read_parquet(hourly_path)
    if "Data e Hora" not in df.columns or "Estacao" not in df.columns:
        raise ValueError(f"Dataset sem colunas obrigatorias: {hourly_path}")

    df = df.copy()
    df["Data e Hora"] = pd.to_datetime(df["Data e Hora"])
    df["Data e Hora"] = df["Data e Hora"].dt.floor("D")
    numeric_cols = [
        col
        for col in df.columns
        if col not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(df[col])
    ]
    grouped = df.groupby(["Data e Hora", "Estacao"], as_index=False)
    daily = grouped[numeric_cols].mean()
    daily_counts = grouped.size().rename(columns={"size": "hourly_rows"})
    daily = daily.merge(daily_counts, on=["Data e Hora", "Estacao"], how="left")
    daily = daily[daily["hourly_rows"] >= 24].copy()
    daily = daily.sort_values(["Data e Hora", "Estacao"]).reset_index(drop=True)

    target_missing_col = "PM2.5__miss"
    if target_missing_col in daily.columns:
        observed_fraction = 1.0 - daily[target_missing_col].fillna(1.0)
        daily[target_missing_col] = (observed_fraction < DAILY_MIN_OBSERVED_FRACTION).astype(float)

    dropped_incomplete_days = int(daily_counts["hourly_rows"].lt(24).sum())
    daily = daily.drop(columns=["hourly_rows"])

    output_path = OUTPUT_DIR / "datasets" / f"{hourly_path.stem}_daily_minobs75.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(output_path, index=False)

    summary = {
        "daily_dataset_path": str(output_path),
        "daily_rows": int(len(daily)),
        "daily_unique_dates": int(daily["Data e Hora"].nunique()),
        "daily_min_date": str(daily["Data e Hora"].min()),
        "daily_max_date": str(daily["Data e Hora"].max()),
        "daily_dropped_incomplete_days": dropped_incomplete_days,
        "daily_target_observed_fraction": (
            float((daily[target_missing_col] < 0.5).mean())
            if target_missing_col in daily.columns
            else None
        ),
        "daily_min_observed_fraction_threshold": DAILY_MIN_OBSERVED_FRACTION,
    }
    return str(output_path), summary


def _daily_predictions_frame(test_outputs_dir: Path) -> pd.DataFrame:
    path = test_outputs_dir / "test_predictions_timeline.csv"
    if not path.exists():
        path = test_outputs_dir / "test_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing predictions file under {test_outputs_dir}")

    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["date"] = df["datetime"].dt.floor("D")
    station_cols = ["station"] if "station" in df.columns else []
    grouped = (
        df.groupby(["date", *station_cols], as_index=False)[["y_true", "y_pred"]]
        .mean()
        .sort_values(["date", *station_cols])
        .reset_index(drop=True)
    )
    grouped["error"] = grouped["y_pred"] - grouped["y_true"]
    grouped["abs_error"] = grouped["error"].abs()
    return grouped


def _daily_metric_analysis(test_outputs_dir: Path, output_dir: Path) -> dict[str, Any]:
    daily = _daily_predictions_frame(test_outputs_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_dir / "daily_predictions.csv", index=False)

    return {
        "daily_eval_rows": int(len(daily)),
        "daily_eval_unique_dates": int(daily["date"].nunique()),
        "daily_eval_mae": float(daily["abs_error"].mean()),
        "daily_eval_rmse": float(np.sqrt(np.square(daily["error"]).mean())),
        "daily_eval_mbe": float(daily["error"].mean()),
        "daily_eval_true_mean": float(daily["y_true"].mean()),
        "daily_eval_pred_mean": float(daily["y_pred"].mean()),
    }


def _add_aligned_daily_metrics(rows_by_name: dict[str, dict[str, Any]]) -> None:
    frames: dict[str, pd.DataFrame] = {}
    for name in rows_by_name:
        path = OUTPUT_DIR / name / "daily_predictions.csv"
        if path.exists():
            frames[name] = pd.read_csv(path, parse_dates=["date"])
    if len(frames) < 2:
        return

    common_keys = None
    for frame in frames.values():
        key_cols = ["date"] + (["station"] if "station" in frame.columns else [])
        keys = set(tuple(row) for row in frame[key_cols].itertuples(index=False, name=None))
        common_keys = keys if common_keys is None else common_keys & keys
    if not common_keys:
        return

    for name, frame in frames.items():
        key_cols = ["date"] + (["station"] if "station" in frame.columns else [])
        keyed = frame.set_index(key_cols)
        aligned = keyed.loc[sorted(common_keys)].reset_index()
        errors = aligned["y_pred"] - aligned["y_true"]
        rows_by_name[name]["aligned_daily_rows"] = int(len(aligned))
        rows_by_name[name]["aligned_daily_mae"] = float(errors.abs().mean())
        rows_by_name[name]["aligned_daily_rmse"] = float(np.sqrt(np.square(errors).mean()))
        rows_by_name[name]["aligned_daily_mbe"] = float(errors.mean())


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_names = {
        name.strip()
        for name in os.environ.get("ABLATION_NAMES", "").split(",")
        if name.strip()
    }
    extra_overrides = [
        item.strip()
        for item in os.environ.get("EXTRA_OVERRIDES", "").split(";")
        if item.strip()
    ]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    rows_by_name = _load_existing_rows()
    hourly_cfg = _compose_cfg(VARIANTS[0]["overrides"], VARIANTS[0]["name"])
    hourly_dataset_path = str(prepare_dataset_simple(hourly_cfg))
    daily_dataset_path, daily_dataset_summary = _aggregate_processed_dataset_daily(hourly_dataset_path)

    ran_any = False
    for spec in VARIANTS:
        if selected_names and spec["name"] not in selected_names:
            continue
        ran_any = True
        run_name = spec["name"]
        cfg = _compose_cfg([*spec["overrides"], *extra_overrides], run_name)
        dataset_path = hourly_dataset_path if spec["granularity"] == "hourly" else daily_dataset_path

        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        print(f"dataset={dataset_path}", flush=True)

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            metrics = run_final_model_training(
                cfg=cfg,
                dataset_path=dataset_path,
                best_params={},
                parent_run_id=run_id,
            )
            artifact_dir = _artifact_test_outputs_dir(
                client=client,
                run_id=run_id,
                dst_dir=_artifact_cache_dir(OUTPUT_DIR, run_name),
            )
            analysis = _analyze_test_outputs(artifact_dir)
            amplitude = _amplitude_analysis(artifact_dir)
            attention = _attention_analysis(artifact_dir)
            daily_metrics = _daily_metric_analysis(artifact_dir, OUTPUT_DIR / run_name)

            row = {
                "name": run_name,
                "description": spec["description"],
                "run_id": run_id,
                "granularity": spec["granularity"],
                "dataset_path": dataset_path,
                "seed": int(cfg.seed),
                "in_seq_len": int(cfg.experiment.in_seq_len),
                "out_seq_len": int(cfg.experiment.out_seq_len),
                "dataset_freq": str(cfg.get("dataset", {}).get("freq", "h")),
                "monitor_metric": str(cfg.training.monitor_metric_final),
                "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
                **(daily_dataset_summary if spec["granularity"] == "daily" else {}),
                **metrics,
                **analysis,
                **amplitude,
                **attention,
                **daily_metrics,
            }
            rows_by_name[run_name] = row
            _add_aligned_daily_metrics(rows_by_name)

            per_run_dir = OUTPUT_DIR / run_name
            per_run_dir.mkdir(parents=True, exist_ok=True)
            _write_json(per_run_dir / "summary.json", row)
            print(
                json.dumps(
                    {
                        "name": run_name,
                        "run_id": run_id,
                        "granularity": row.get("granularity"),
                        "in_seq_len": row.get("in_seq_len"),
                        "out_seq_len": row.get("out_seq_len"),
                        "overall_mae": row.get("test/overall_mae"),
                        "overall_rmse": row.get("test/overall_rmse"),
                        "daily_eval_mae": row.get("daily_eval_mae"),
                        "aligned_daily_mae": row.get("aligned_daily_mae"),
                    },
                    indent=2,
                    default=float,
                ),
                flush=True,
            )

        rows = list(rows_by_name.values())
        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT_DIR / "seq2seq_hourly_vs_daily_ablation_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_hourly_vs_daily_ablation_summary.json", rows)

    if not ran_any:
        raise SystemExit("No variants selected for execution.")
    _add_aligned_daily_metrics(rows_by_name)
    rows = list(rows_by_name.values())
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "seq2seq_hourly_vs_daily_ablation_summary.csv", index=False)
    _write_json(OUTPUT_DIR / "seq2seq_hourly_vs_daily_ablation_summary.json", rows)
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_hourly_vs_daily_ablation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
