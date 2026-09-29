from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.tasks import model_tasks  # noqa: E402
from scripts.legacy.analysis.run_sapo_clean_pm10_hpo_all_models import (  # noqa: E402
    CONFIG_NAME,
    CONFIGS_DIR,
    PM10_DECODER_EXACT,
    SEQ2SEQ_STACK,
    XGB_BASE_OVERRIDES,
    _artifact_cache_dir,
    _artifact_test_outputs_dir,
    _best_checkpoint_epoch,
    _compact_metrics,
    _prediction_metric_block,
    _target_truth_analysis,
    _write_json,
)
from scripts.legacy.analysis.run_seq2seq_barra_feature_ablation import (  # noqa: E402
    COMMON_TRIM_STEPS,
    _add_proxy,
    _time_columns,
)
from scripts.legacy.analysis.run_seq2seq_imputation_ablation import _dataset_quality_summary  # noqa: E402
from scripts.legacy.analysis.run_seq2seq_improvement_suite import _analyze_test_outputs  # noqa: E402
from scripts.legacy.analysis.run_seq2seq_root_cause_ablation import _amplitude_analysis  # noqa: E402
from scripts.run_quick_experiment import prepare_dataset_simple  # noqa: E402
from src.data import processing  # noqa: E402
from src.training.trainer import run_final_model_training, run_optuna_study  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "sapo_final_pre_delivery_suite_20260510"
EXPERIMENT_NAME = "Sapo_Final_Pre_Delivery_Suite_2026_05_10"

DEFAULT_SEEDS = [7, 21, 123]
FINAL_MAX_EPOCHS = int(os.environ.get("FINAL_MAX_EPOCHS", "36") or 36)
WEIGHTED_FINAL_MAX_EPOCHS = int(os.environ.get("WEIGHTED_FINAL_MAX_EPOCHS", "48") or 48)
SKIP_EXISTING = os.environ.get("SKIP_EXISTING", "1") != "0"
RUN_CV_HPO = os.environ.get("RUN_CV_HPO", "1") != "0"
CV_HPO_DL_TRIALS = int(os.environ.get("CV_HPO_DL_TRIALS", "24") or 24)
CV_HPO_XGB_TRIALS = int(os.environ.get("CV_HPO_XGB_TRIALS", "36") or 36)
CV_HPO_MAX_EPOCHS = int(os.environ.get("CV_HPO_MAX_EPOCHS", "18") or 18)
CV_HPO_FINAL_MAX_EPOCHS = int(os.environ.get("CV_HPO_FINAL_MAX_EPOCHS", str(FINAL_MAX_EPOCHS)) or FINAL_MAX_EPOCHS)
CV_N_SPLITS = int(os.environ.get("CV_N_SPLITS", "3") or 3)
CV_VAL_SIZE_RATIO = float(os.environ.get("CV_VAL_SIZE_RATIO", "0.15") or 0.15)
CV_MIN_TRAIN_SIZE_RATIO = float(os.environ.get("CV_MIN_TRAIN_SIZE_RATIO", "0.5") or 0.5)

WEIGHTED_L1_OVERRIDES = [
    *SEQ2SEQ_STACK,
    "model.decoder_exog_allowlist_prefixes=[sin_,cos_]",
    "model.decoder_exog_allowlist_exact=[PM10_proxy_exante,PM10_trend_exante]",
    "model.aux_event.loss_weight=0.0",
    "model.loss_config.type=weighted_l1",
    "model.loss_config.moderate_pollution_threshold=15.0",
    "model.loss_config.high_pollution_threshold=35.0",
    "training.monitor_metric_hpo=val/mae",
    "training.monitor_mode_hpo=min",
    "training.monitor_metric_final=val/mae",
    "training.monitor_mode_final=min",
]

LSTM_DIRECT_CV_SEARCH_SPACE: dict[str, str] = {
    "model.lr": "choice(0.0003,0.0005,0.0008,0.0012,0.0018,0.0025,0.0035,0.005,0.007)",
    "model.weight_decay": "choice(0,0.0000001,0.0000005,0.000001,0.000005,0.00001,0.00005,0.0001)",
    "model.dropout": "choice(0.0,0.05,0.10,0.15,0.20,0.25,0.30)",
    "model.hidden_dim": "choice(96,128,192,256,320)",
    "model.num_layers": "choice(1,2,3)",
    "model.pooling": "choice(last,mean,attention)",
    "model.loss_config.huber_delta": "choice(0.5,0.75,1.0,1.5,2.0)",
}

LSTM_RECURSIVE_CV_SEARCH_SPACE: dict[str, str] = {
    "model.lr": "choice(0.0003,0.0005,0.0008,0.0012,0.0018,0.0025,0.0035,0.005,0.007)",
    "model.weight_decay": "choice(0,0.0000001,0.0000005,0.000001,0.000005,0.00001,0.00005,0.0001)",
    "model.dropout": "choice(0.0,0.05,0.10,0.15,0.20,0.25,0.30)",
    "model.hidden_dim": "choice(96,128,192,256,320)",
    "model.num_layers": "choice(1,2,3)",
    "model.loss_config.huber_delta": "choice(0.5,0.75,1.0,1.5,2.0)",
}

WEIGHTED_L1_CV_SEARCH_SPACE: dict[str, str] = {
    "model.lr": "choice(0.0005,0.0008,0.0012,0.0018,0.0025,0.0035,0.005,0.007)",
    "model.weight_decay": "choice(0,0.0000001,0.0000005,0.000001,0.000005,0.00001,0.00005)",
    "model.dropout": "choice(0.05,0.10,0.15,0.20,0.25,0.30)",
    "model.hidden_dim_encoder": "choice(64,96,128,160)",
    "model.hidden_dim_decoder": "choice(64,96,128,160)",
    "model.num_layers": "choice(1,2,3)",
    "model.input_attention_hidden_dim": "choice(64,96,128,160)",
    "model.horizon_embedding_dim": "choice(8,16,24,32)",
    "model.loss_config.moderate_weight": "choice(1.00,1.05,1.10,1.15,1.20,1.30)",
    "model.loss_config.high_weight": "choice(1.10,1.20,1.35,1.50,1.75,2.00)",
    "model.loss_config.high_underestimate_factor": "choice(1.00,1.10,1.20,1.30,1.50)",
}

LSTM_DIRECT_PARAMS: dict[str, Any] = {
    "lr": 0.0025,
    "weight_decay": 1e-5,
    "dropout": 0.2,
    "hidden_dim": 256,
    "num_layers": 1,
    "pooling": "attention",
    "loss_huber_delta": 1.0,
}

LSTM_RECURSIVE_PARAMS: dict[str, Any] = {
    "lr": 0.0035,
    "weight_decay": 5e-6,
    "dropout": 0.2,
    "hidden_dim": 192,
    "num_layers": 1,
    "loss_huber_delta": 1.5,
}

WEIGHTED_L1_PARAMS: dict[str, Any] = {
    "lr": 0.005,
    "weight_decay": 0,
    "dropout": 0.15,
    "hidden_dim_encoder": 96,
    "hidden_dim_decoder": 96,
    "num_layers": 2,
    "input_attention_hidden_dim": 96,
    "horizon_embedding_dim": 8,
    "loss_moderate_weight": 1.05,
    "loss_high_weight": 1.20,
    "loss_high_underestimate_factor": 1.25,
}

XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 160,
    "learning_rate": 0.04456013902719323,
    "max_bin": 128,
    "max_depth": 4,
    "subsample": 0.9078434262776449,
    "colsample_bytree": 0.7713816832467988,
    "early_stopping_rounds": 10,
    "max_cached_hist_node": 2048,
}

OFFICIAL_RUNS = {
    "lstm_direct_clean_pm10_hpo": PROJECT_ROOT
    / "runtime/reports/sapo_clean_pm10_hpo_all_models_20260509/artifacts/lstm_direct_clean_pm10_hpo/test_outputs",
    "lstm_recursive_clean_pm10_hpo": PROJECT_ROOT
    / "runtime/reports/sapo_clean_pm10_hpo_all_models_20260509/artifacts/lstm_recursive_clean_pm10_hpo/test_outputs",
    "xgboost_clean_pm10_hpo": PROJECT_ROOT
    / "runtime/reports/sapo_clean_pm10_hpo_all_models_20260509/artifacts/xgboost_clean_pm10_hpo/test_outputs",
    "weighted_l1_hpo_mae": PROJECT_ROOT
    / "runtime/reports/seq2seq_weighted_l1_hpo_20260509/artifacts/weighted_l1_hpo_mae/test_outputs/test_outputs",
}


def _seeds() -> list[int]:
    raw = os.environ.get("FINAL_SUITE_SEEDS", "")
    if not raw.strip():
        return DEFAULT_SEEDS
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _compose_cfg(
    run_name: str,
    model_name: str,
    *,
    seed: int = 42,
    final_max_epochs: int = FINAL_MAX_EPOCHS,
    dataset_variant: str = "clean_pm10_decoder_proxy",
    decoder_exact: list[str] | None = None,
    for_xgboost: bool = False,
    imputation: str = "linear",
    ignore_imputed_target_for_loss: bool = True,
    ignore_imputed_target_for_metrics: bool = True,
    extra_overrides: list[str] | None = None,
):
    decoder_exact = list(PM10_DECODER_EXACT if decoder_exact is None else decoder_exact)
    common = [
        f"seed={seed}",
        f"imputation={imputation}",
        "optimization.n_trials=0",
        "optimization.max_epochs=0",
        "training.batch_size_train=2048",
        "training.batch_size_val=4096",
        "training.batch_size_test=4096",
        f"training.max_epochs_final={final_max_epochs}",
        "training.patience_final=8",
        "training.n_splits_validation=1",
        "training.cv_val_size_ratio=0.15",
        "training.hpo_fold_specific_imputation=false",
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
        "training.scheduler.warmup_epochs=3",
        "dataset.train_window_stride=4",
        "dataset.eval_window_stride=1",
        "data_source.disable_cache=false",
        f"ignore_imputed_target_for_loss={str(ignore_imputed_target_for_loss).lower()}",
        f"ignore_imputed_target_for_metrics={str(ignore_imputed_target_for_metrics).lower()}",
        f"mlflow.experiment_name={EXPERIMENT_NAME}",
    ]
    if for_xgboost:
        overrides = [*common, *XGB_BASE_OVERRIDES, *(extra_overrides or [])]
    else:
        overrides = [
            *common,
            f"model={model_name}",
            "baseline.enabled=false",
            "model.compile_model=false",
            *(extra_overrides or []),
        ]

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=overrides)

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = run_name
    cfg.final_suite_dataset_variant = dataset_variant
    if cfg.model.get("loss_config") is None:
        cfg.model.loss_config = {"type": "huber", "huber_delta": 1.0}
    if cfg.model.name in {"seq2seq_attention", "seq2seq_basic"}:
        cfg.model.decoder_exog_allowlist_exact = decoder_exact
        cfg.model.decoder_exog_allowlist_prefixes = ["sin_", "cos_"]
    else:
        cfg.model.known_future_allowlist_exact = decoder_exact
        cfg.model.known_future_allowlist_prefixes = ["sin_", "cos_"]
        cfg.model.known_future_mode = "strict_causal"
        cfg.model.use_known_future_inputs = True
        if cfg.model.name == "lstm_direct" and cfg.model.get("pooling") is None:
            cfg.model.pooling = "last"
    if for_xgboost:
        cfg.baseline.known_future_allowlist_exact = decoder_exact
        cfg.baseline.known_future_allowlist_prefixes = ["sin_", "cos_"]
        cfg.baseline.known_future_mode = "strict_causal"
    OmegaConf.set_struct(cfg, True)
    return cfg


def _dataset_summary(path: str, variant: str) -> dict[str, Any]:
    df = pd.read_parquet(path)
    numeric_cols = [
        col for col in df.columns if col not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(df[col])
    ]
    return {
        "dataset_variant": variant,
        "feature_dataset_path": path,
        "feature_rows": int(len(df)),
        "feature_min_date": str(df["Data e Hora"].min()),
        "feature_max_date": str(df["Data e Hora"].max()),
        "feature_numeric_count": int(len(numeric_cols)),
        "feature_columns": list(df.columns),
        "pm25_missing_pct": float(df["PM2.5__miss"].mean() * 100.0) if "PM2.5__miss" in df else None,
        "pm10_missing_pct": float(df["PM10__miss"].mean() * 100.0) if "PM10__miss" in df else None,
    }


def _build_feature_dataset(
    base_dataset_path: str,
    *,
    variant: str,
    include_pm10_history: bool,
    include_pm10_decoder_proxy: bool,
) -> tuple[str, dict[str, Any]]:
    df = pd.read_parquet(base_dataset_path).sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    if "PM10" in df.columns:
        _add_proxy(df, "PM10", "PM10")
    group_pos = df.groupby("Estacao").cumcount()
    df = df[group_pos >= COMMON_TRIM_STEPS].copy()

    keep_cols = ["Data e Hora", "Estacao", "PM2.5", "PM2.5__miss", *_time_columns(df)]
    if include_pm10_history:
        keep_cols.extend(["PM10", "PM10__miss"])
    if include_pm10_decoder_proxy:
        keep_cols.extend(PM10_DECODER_EXACT)
    keep_cols = [col for col in dict.fromkeys(keep_cols) if col in df.columns]

    out = df[keep_cols].dropna().reset_index(drop=True)
    output_path = OUTPUT_DIR / "datasets" / f"{variant}.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)
    return str(output_path), _dataset_summary(str(output_path), variant)


def _prepare_datasets() -> dict[str, tuple[str, dict[str, Any]]]:
    cfg = _compose_cfg("final_suite_dataset_base", "seq2seq_attention")
    base_dataset_path = str(prepare_dataset_simple(cfg))
    datasets: dict[str, tuple[str, dict[str, Any]]] = {
        "clean_pm10_decoder_proxy": _build_feature_dataset(
            base_dataset_path,
            variant="clean_pm10_decoder_proxy",
            include_pm10_history=True,
            include_pm10_decoder_proxy=True,
        ),
        "pm10_history_no_decoder_proxy": _build_feature_dataset(
            base_dataset_path,
            variant="pm10_history_no_decoder_proxy",
            include_pm10_history=True,
            include_pm10_decoder_proxy=False,
        ),
        "pm25_time_only": _build_feature_dataset(
            base_dataset_path,
            variant="pm25_time_only",
            include_pm10_history=False,
            include_pm10_decoder_proxy=False,
        ),
    }
    return datasets


def _prepare_knn_dataset() -> tuple[str, dict[str, Any]]:
    cfg = _compose_cfg("final_suite_knn_dataset_base", "seq2seq_attention", imputation="knn")
    base_dataset_path = str(prepare_dataset_simple(cfg))
    return _build_feature_dataset(
        base_dataset_path,
        variant="knn_clean_pm10_decoder_proxy",
        include_pm10_history=True,
        include_pm10_decoder_proxy=True,
    )


def _load_existing_rows(filename: str, key_cols: list[str]) -> dict[tuple[Any, ...], dict[str, Any]]:
    path = OUTPUT_DIR / filename
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    rows = {}
    for row in df.to_dict("records"):
        rows[tuple(row.get(col) for col in key_cols)] = row
    return rows


def _json_params(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return {}
    try:
        payload = json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _copy_or_download_outputs(client: MlflowClient, run_id: str, run_name: str) -> Path:
    dst_dir = OUTPUT_DIR / "artifacts" / run_name / "test_outputs"
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        client.download_artifacts(run_id, "test_outputs", str(dst_dir.parent))
    )


def _run_dl_fixed(
    *,
    client: MlflowClient,
    name: str,
    model_name: str,
    best_params: dict[str, Any],
    dataset_path: str,
    dataset_summary: dict[str, Any],
    seed: int,
    final_max_epochs: int,
    decoder_exact: list[str] | None = None,
    extra_overrides: list[str] | None = None,
    ignore_imputed_target_for_loss: bool = True,
    ignore_imputed_target_for_metrics: bool = True,
) -> dict[str, Any]:
    run_name = f"{name}_seed_{seed}"
    cfg = _compose_cfg(
        run_name,
        model_name,
        seed=seed,
        final_max_epochs=final_max_epochs,
        dataset_variant=str(dataset_summary["dataset_variant"]),
        decoder_exact=decoder_exact,
        extra_overrides=extra_overrides,
        ignore_imputed_target_for_loss=ignore_imputed_target_for_loss,
        ignore_imputed_target_for_metrics=ignore_imputed_target_for_metrics,
    )
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "suite": "sapo_final_pre_delivery",
                "feature_contract": dataset_summary["dataset_variant"],
                "model_family": model_name,
                "fixed_hparams": "true",
            }
        )
        mlflow.log_param("suite_seed", seed)
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=best_params,
            parent_run_id=run.info.run_id,
        )
        artifact_dir = _copy_or_download_outputs(client, run.info.run_id, run_name)
        row = {
            "name": run_name,
            "base_name": name,
            "kind": "dl",
            "model": model_name,
            "seed": seed,
            "run_id": run.info.run_id,
            "final_max_epochs": final_max_epochs,
            "best_params": best_params,
            "best_params_json": json.dumps(best_params, sort_keys=True, default=str),
            "best_checkpoint_epoch": _best_checkpoint_epoch(run.info.run_id, experiment_name=EXPERIMENT_NAME),
            "ignore_imputed_target_for_loss": ignore_imputed_target_for_loss,
            "ignore_imputed_target_for_metrics": ignore_imputed_target_for_metrics,
            **dataset_summary,
            **_compact_metrics(metrics),
            **_analyze_test_outputs(artifact_dir),
            **_amplitude_analysis(artifact_dir),
            **_target_truth_analysis(dataset_path, artifact_dir),
            **_dataset_quality_summary(dataset_path),
            **_prediction_metric_block(artifact_dir, "test"),
        }
    return row


def _with_cv_hpo(cfg, run_name: str, search_space: dict[str, str], n_trials: int, max_epochs: int):
    OmegaConf.set_struct(cfg, False)
    cfg.optimization.n_trials = int(n_trials)
    cfg.optimization.max_epochs = int(max_epochs)
    cfg.optimization.min_completed_trials = min(max(8, int(n_trials) // 3), int(n_trials))
    cfg.optimization.study_name_suffix = f"{run_name}_wide_cv{CV_N_SPLITS}"
    cfg.training.n_splits_validation = int(CV_N_SPLITS)
    cfg.training.cv_split_strategy = "ratio"
    cfg.training.cv_val_size_ratio = float(CV_VAL_SIZE_RATIO)
    cfg.training.cv_min_train_size_ratio = float(CV_MIN_TRAIN_SIZE_RATIO)
    cfg.training.hpo_fold_specific_imputation = False
    cfg.training.patience_hpo = max(5, min(8, int(max_epochs) // 2))
    cfg.training.compile_for_hpo = False
    cfg.hydra = {"sweeper": {"params": search_space}}
    OmegaConf.set_struct(cfg, True)
    return cfg


def _run_dl_cv_hpo(
    *,
    client: MlflowClient,
    name: str,
    model_name: str,
    search_space: dict[str, str],
    dataset_path: str,
    dataset_summary: dict[str, Any],
    final_max_epochs: int,
    decoder_exact: list[str] | None = None,
    extra_overrides: list[str] | None = None,
) -> dict[str, Any]:
    cfg = _compose_cfg(
        name,
        model_name,
        seed=42,
        final_max_epochs=final_max_epochs,
        dataset_variant=str(dataset_summary["dataset_variant"]),
        decoder_exact=decoder_exact,
        extra_overrides=extra_overrides,
    )
    cfg = _with_cv_hpo(cfg, name, search_space, CV_HPO_DL_TRIALS, CV_HPO_MAX_EPOCHS)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(
            {
                "suite": "sapo_final_pre_delivery",
                "feature_contract": dataset_summary["dataset_variant"],
                "model_family": model_name,
                "hpo_scope": "wide",
                "validation": "walk_forward_cv",
            }
        )
        best_params = run_optuna_study(cfg, dataset_path, run.info.run_id)
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=best_params,
            parent_run_id=run.info.run_id,
        )
        artifact_dir = _copy_or_download_outputs(client, run.info.run_id, name)
        row = {
            "name": name,
            "base_name": name,
            "kind": "dl_cv_hpo",
            "model": model_name,
            "seed": 42,
            "run_id": run.info.run_id,
            "hpo_trials": CV_HPO_DL_TRIALS,
            "hpo_max_epochs": CV_HPO_MAX_EPOCHS,
            "cv_n_splits": CV_N_SPLITS,
            "cv_split_strategy": "ratio_walk_forward",
            "cv_val_size_ratio": CV_VAL_SIZE_RATIO,
            "cv_min_train_size_ratio": CV_MIN_TRAIN_SIZE_RATIO,
            "final_max_epochs": final_max_epochs,
            "best_params": best_params,
            "best_params_json": json.dumps(best_params, sort_keys=True, default=str),
            "best_checkpoint_epoch": _best_checkpoint_epoch(run.info.run_id, experiment_name=EXPERIMENT_NAME),
            **dataset_summary,
            **_compact_metrics(metrics),
            **_analyze_test_outputs(artifact_dir),
            **_amplitude_analysis(artifact_dir),
            **_target_truth_analysis(dataset_path, artifact_dir),
            **_dataset_quality_summary(dataset_path),
            **_prediction_metric_block(artifact_dir, "test"),
        }
    return row


def _prepare_xgb_splits(dataset_path: str, cfg) -> dict[str, Any]:
    df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())
    train_dates, val_dates, test_dates = model_tasks._resolve_holdout_dates(unique_dates, cfg)
    target_col = cfg.data_source.target_col
    in_seq_len = cfg.experiment.in_seq_len
    out_seq_len = cfg.experiment.out_seq_len
    baseline_cfg = model_tasks._get_baseline_cfg(cfg)
    horizon_indices = model_tasks._resolve_horizon_indices(out_seq_len, baseline_cfg)
    horizon_labels = [idx + 1 for idx in horizon_indices]
    allow_prefixes = baseline_cfg.get("known_future_allowlist_prefixes")
    allow_exact = baseline_cfg.get("known_future_allowlist_exact")

    def build(split_dates, window_stride: int):
        df = df_full[df_full["Data e Hora"].isin(split_dates)]
        return model_tasks.create_xgboost_features(
            df,
            target_col,
            in_seq_len,
            out_seq_len,
            return_metadata=True,
            append_known_future_inputs=True,
            known_future_mode="strict_causal",
            known_future_allowlist_prefixes=allow_prefixes,
            known_future_allowlist_exact=allow_exact,
            window_stride=window_stride,
            include_historical_target=True,
            include_station_features=True,
        )

    train_stride = int(cfg.dataset.get("train_window_stride", 1) or 1)
    eval_stride = int(cfg.dataset.get("eval_window_stride", 1) or 1)
    X_train, y_train, train_meta = build(train_dates, train_stride)
    X_val, y_val, val_meta = build(val_dates, eval_stride)
    X_test, y_test, test_meta = build(test_dates, eval_stride)
    return {
        "horizon_indices": horizon_indices,
        "horizon_labels": horizon_labels,
        "X_train": X_train,
        "y_train": y_train,
        "train_meta": train_meta,
        "X_val": X_val,
        "y_val": y_val,
        "val_meta": val_meta,
        "X_test": X_test,
        "y_test": y_test,
        "test_meta": test_meta,
    }


def _xgb_native_params(params: dict[str, Any], seed: int) -> dict[str, Any]:
    native = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "multi_strategy": "multi_output_tree",
        "max_bin": int(params["max_bin"]),
        "max_depth": int(params["max_depth"]),
        "learning_rate": float(params["learning_rate"]),
        "subsample": float(params["subsample"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "verbosity": 0,
        "seed": int(seed),
        "nthread": model_tasks._resolve_xgb_n_jobs({"n_jobs": "auto"}),
    }
    for optional_key in ("min_child_weight", "reg_lambda", "reg_alpha", "gamma"):
        if optional_key in params and params[optional_key] is not None:
            native[optional_key] = float(params[optional_key])
    if params.get("max_cached_hist_node") is not None:
        native["max_cached_hist_node"] = int(params["max_cached_hist_node"])
    return native


def _xgb_params_from_trial(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_categorical("n_estimators", [160, 240, 320, 480]),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
        "max_bin": trial.suggest_categorical("max_bin", [64, 128, 256]),
        "max_depth": trial.suggest_int("max_depth", 2, 7),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 8.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.60, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.25, 8.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1e-2, log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 0.5, log=True),
        "early_stopping_rounds": trial.suggest_categorical("early_stopping_rounds", [10, 15, 25]),
        "max_cached_hist_node": 2048,
    }


def _build_xgb_split_for_dates(
    df_full: pd.DataFrame,
    dates,
    cfg,
    *,
    window_stride: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    target_col = cfg.data_source.target_col
    in_seq_len = cfg.experiment.in_seq_len
    out_seq_len = cfg.experiment.out_seq_len
    baseline_cfg = model_tasks._get_baseline_cfg(cfg)
    return model_tasks.create_xgboost_features(
        df_full[df_full["Data e Hora"].isin(dates)],
        target_col,
        in_seq_len,
        out_seq_len,
        return_metadata=True,
        append_known_future_inputs=True,
        known_future_mode="strict_causal",
        known_future_allowlist_prefixes=baseline_cfg.get("known_future_allowlist_prefixes"),
        known_future_allowlist_exact=baseline_cfg.get("known_future_allowlist_exact"),
        window_stride=window_stride,
        include_historical_target=True,
        include_station_features=True,
    )


def _prepare_xgb_cv_folds(dataset_path: str, cfg) -> list[dict[str, Any]]:
    df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())
    train_dates, val_dates, _test_dates = model_tasks._resolve_holdout_dates(unique_dates, cfg)
    train_val_dates = sorted(train_dates + val_dates)
    splits = processing.resolve_walk_forward_splits(train_val_dates, split_cfg=cfg.training)
    if not splits:
        raise ValueError("Nenhum fold walk-forward foi criado para o HPO do XGBoost.")
    baseline_cfg = model_tasks._get_baseline_cfg(cfg)
    horizon_indices = model_tasks._resolve_horizon_indices(cfg.experiment.out_seq_len, baseline_cfg)
    horizon_labels = [idx + 1 for idx in horizon_indices]
    train_stride = int(cfg.dataset.get("train_window_stride", 1) or 1)
    eval_stride = int(cfg.dataset.get("eval_window_stride", 1) or 1)
    folds = []
    for fold_idx, (fold_train_dates, fold_val_dates) in enumerate(splits, start=1):
        X_train, y_train, train_meta = _build_xgb_split_for_dates(
            df_full,
            fold_train_dates,
            cfg,
            window_stride=train_stride,
        )
        X_val, y_val, val_meta = _build_xgb_split_for_dates(
            df_full,
            fold_val_dates,
            cfg,
            window_stride=eval_stride,
        )
        folds.append(
            {
                "fold": fold_idx,
                "horizon_indices": horizon_indices,
                "horizon_labels": horizon_labels,
                "X_train": X_train,
                "y_train": y_train,
                "train_meta": train_meta,
                "X_val": X_val,
                "y_val": y_val,
                "val_meta": val_meta,
                "train_start": str(pd.to_datetime(fold_train_dates).min()),
                "train_end": str(pd.to_datetime(fold_train_dates).max()),
                "val_start": str(pd.to_datetime(fold_val_dates).min()),
                "val_end": str(pd.to_datetime(fold_val_dates).max()),
            }
        )
    return folds


def _xgb_cv_objective(trial: optuna.Trial, cfg, folds: list[dict[str, Any]]) -> float:
    params = _xgb_params_from_trial(trial)
    scores: list[float] = []
    for fold in folds:
        horizon_indices = fold["horizon_indices"]
        train_mask = np.asarray(fold["train_meta"]["target_observed_mask"], dtype=bool)
        val_mask = np.asarray(fold["val_meta"]["target_observed_mask"], dtype=bool)
        train_selector = model_tasks._complete_horizon_selector(train_mask, horizon_indices)
        val_selector = model_tasks._complete_horizon_selector(val_mask, horizon_indices)
        if not np.any(train_selector) or not np.any(val_selector):
            return float("inf")
        dtrain = xgb.DMatrix(
            fold["X_train"][train_selector],
            label=fold["y_train"][:, horizon_indices][train_selector],
        )
        dval = xgb.DMatrix(
            fold["X_val"][val_selector],
            label=fold["y_val"][:, horizon_indices][val_selector],
        )
        bst = xgb.train(
            _xgb_native_params(params, int(cfg.seed) + int(trial.number)),
            dtrain,
            num_boost_round=int(params["n_estimators"]),
            evals=[(dtrain, "train"), (dval, "eval")],
            early_stopping_rounds=int(params["early_stopping_rounds"]),
            verbose_eval=False,
        )
        y_pred_val = model_tasks._predict_xgboost_split(
            bst,
            fold["X_val"],
            horizon_count=len(horizon_indices),
            use_gpu=False,
            max_bin=int(params["max_bin"]),
            ref=dtrain,
            split_name="val",
        )
        val_eval = model_tasks._evaluate_xgboost_split_predictions(
            split_name="val",
            y=fold["y_val"],
            y_pred=y_pred_val,
            metadata=fold["val_meta"],
            target_mask=val_mask,
            horizon_indices=horizon_indices,
            horizon_labels=fold["horizon_labels"],
            logger=None,
        )
        score = val_eval.get("metrics", {}).get("val/overall_mae")
        if score is None or not np.isfinite(float(score)):
            return float("inf")
        scores.append(float(score))
        mlflow.log_metric(f"xgb_cv_fold_{fold['fold']}_val_mae", float(score), step=trial.number)
    final_score = float(np.mean(scores)) if scores else float("inf")
    mlflow.log_metric("xgb_cv_mean_val_mae", final_score, step=trial.number)
    return final_score


def _run_xgb_cv_hpo(
    *,
    name: str,
    dataset_path: str,
    dataset_summary: dict[str, Any],
    decoder_exact: list[str] | None = None,
) -> dict[str, Any]:
    cfg = _compose_cfg(
        name,
        "seq2seq_attention",
        seed=42,
        for_xgboost=True,
        dataset_variant=str(dataset_summary["dataset_variant"]),
        decoder_exact=decoder_exact,
    )
    OmegaConf.set_struct(cfg, False)
    cfg.training.n_splits_validation = int(CV_N_SPLITS)
    cfg.training.cv_split_strategy = "ratio"
    cfg.training.cv_val_size_ratio = float(CV_VAL_SIZE_RATIO)
    cfg.training.cv_min_train_size_ratio = float(CV_MIN_TRAIN_SIZE_RATIO)
    OmegaConf.set_struct(cfg, True)
    folds = _prepare_xgb_cv_folds(dataset_path, cfg)
    study = optuna.create_study(
        direction="minimize",
        study_name=f"sapo_final_xgb_{name}_wide_cv{CV_N_SPLITS}_v1",
        storage="sqlite:///runtime/optuna/optuna_studies.db",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=min(8, CV_HPO_XGB_TRIALS)),
    )
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(
            {
                "suite": "sapo_final_pre_delivery",
                "feature_contract": dataset_summary["dataset_variant"],
                "model_family": "xgboost",
                "hpo_scope": "wide",
                "validation": "walk_forward_cv",
            }
        )
        mlflow.log_params(
            {
                "xgb_hpo_trials": CV_HPO_XGB_TRIALS,
                "cv_n_splits": CV_N_SPLITS,
                "cv_split_strategy": "ratio_walk_forward",
                "cv_val_size_ratio": CV_VAL_SIZE_RATIO,
                "cv_min_train_size_ratio": CV_MIN_TRAIN_SIZE_RATIO,
            }
        )
        for fold in folds:
            mlflow.log_params(
                {
                    f"xgb_cv_fold_{fold['fold']}_train_start": fold["train_start"],
                    f"xgb_cv_fold_{fold['fold']}_train_end": fold["train_end"],
                    f"xgb_cv_fold_{fold['fold']}_val_start": fold["val_start"],
                    f"xgb_cv_fold_{fold['fold']}_val_end": fold["val_end"],
                }
            )
        finalized = [
            t
            for t in study.trials
            if t.state
            in {
                optuna.trial.TrialState.COMPLETE,
                optuna.trial.TrialState.PRUNED,
                optuna.trial.TrialState.FAIL,
            }
        ]
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        min_completed = min(max(10, CV_HPO_XGB_TRIALS // 3), CV_HPO_XGB_TRIALS)
        trials_to_run = max(0, CV_HPO_XGB_TRIALS - len(finalized), min_completed - len(completed))
        if trials_to_run > 0:
            study.optimize(
                lambda trial: _xgb_cv_objective(trial, cfg, folds),
                n_trials=trials_to_run,
                gc_after_trial=True,
                n_jobs=1,
            )
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            raise RuntimeError("XGBoost CV-HPO did not complete any trial.")
        best_params = dict(study.best_trial.params)
        best_params["max_cached_hist_node"] = 2048
        mlflow.log_params({f"best_xgb_{key}": value for key, value in best_params.items()})
        mlflow.log_metric("best_xgb_cv_mean_val_mae", float(study.best_value))
        row = _run_xgb_fixed(
            name=name,
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
            seed=42,
            decoder_exact=decoder_exact,
            params=best_params,
            include_seed_suffix=False,
        )
        row.update(
            {
                "name": name,
                "base_name": name,
                "kind": "xgboost_cv_hpo",
                "seed": 42,
                "parent_run_id": run.info.run_id,
                "hpo_trials": CV_HPO_XGB_TRIALS,
                "hpo_objective_cv_mean_val_mae": float(study.best_value),
                "cv_n_splits": CV_N_SPLITS,
                "cv_split_strategy": "ratio_walk_forward",
                "cv_val_size_ratio": CV_VAL_SIZE_RATIO,
                "cv_min_train_size_ratio": CV_MIN_TRAIN_SIZE_RATIO,
                "best_params": best_params,
                "best_params_json": json.dumps(best_params, sort_keys=True, default=str),
            }
        )
    return row


def _run_xgb_fixed(
    *,
    name: str,
    dataset_path: str,
    dataset_summary: dict[str, Any],
    seed: int,
    decoder_exact: list[str] | None = None,
    params: dict[str, Any] | None = None,
    include_seed_suffix: bool = True,
) -> dict[str, Any]:
    run_label = f"{name}_seed_{seed}" if include_seed_suffix else name
    cfg = _compose_cfg(
        run_label,
        "seq2seq_attention",
        seed=seed,
        for_xgboost=True,
        dataset_variant=str(dataset_summary["dataset_variant"]),
        decoder_exact=decoder_exact,
    )
    splits = _prepare_xgb_splits(dataset_path, cfg)
    horizon_indices = splits["horizon_indices"]
    train_mask = np.asarray(splits["train_meta"]["target_observed_mask"], dtype=bool)
    val_mask = np.asarray(splits["val_meta"]["target_observed_mask"], dtype=bool)
    train_selector = model_tasks._complete_horizon_selector(train_mask, horizon_indices)
    val_selector = model_tasks._complete_horizon_selector(val_mask, horizon_indices)
    if not np.any(train_selector):
        raise RuntimeError(f"XGBoost sem janelas completas de treino: {name}")
    X_train = splits["X_train"][train_selector]
    y_train = splits["y_train"][:, horizon_indices][train_selector]
    X_val = splits["X_val"][val_selector] if np.any(val_selector) else splits["X_train"][train_selector]
    y_val = (
        splits["y_val"][:, horizon_indices][val_selector]
        if np.any(val_selector)
        else splits["y_train"][:, horizon_indices][train_selector]
    )
    params = dict(XGB_PARAMS if params is None else params)
    native = _xgb_native_params(params, seed)
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    bst = xgb.train(
        native,
        dtrain,
        num_boost_round=int(params["n_estimators"]),
        evals=[(dtrain, "train"), (dval, "eval")],
        early_stopping_rounds=int(params["early_stopping_rounds"]),
        verbose_eval=False,
    )
    y_pred_test = model_tasks._predict_xgboost_split(
        bst,
        splits["X_test"],
        horizon_count=len(horizon_indices),
        use_gpu=False,
        max_bin=int(params["max_bin"]),
        ref=dtrain,
        split_name="test",
    )
    test_eval = model_tasks._evaluate_xgboost_split_predictions(
        split_name="test",
        y=splits["y_test"],
        y_pred=y_pred_test,
        metadata=splits["test_meta"],
        target_mask=np.asarray(splits["test_meta"]["target_observed_mask"], dtype=bool),
        horizon_indices=horizon_indices,
        horizon_labels=splits["horizon_labels"],
        logger=None,
    )
    out_dir = OUTPUT_DIR / "artifacts" / run_label / "test_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_eval["window_df"].to_csv(out_dir / "test_predictions_window_level.csv", index=False)
    test_eval["window_df"].to_csv(out_dir / "test_predictions.csv", index=False)
    test_eval["timeline_df"].to_csv(out_dir / "test_predictions_timeline.csv", index=False)
    horizon_df = pd.DataFrame(test_eval["horizon_metrics"])
    if "horizon_step" not in horizon_df.columns and "horizon" in horizon_df.columns:
        horizon_df = horizon_df.rename(columns={"horizon": "horizon_step"})
    horizon_df.to_csv(out_dir / "per_horizon_metrics.csv", index=False)
    metrics = test_eval["metrics"]
    return {
        "name": run_label,
        "base_name": name,
        "kind": "xgboost",
        "model": "xgboost_multi_output_tree",
        "seed": seed,
        "run_id": None,
        "best_iteration": int(getattr(bst, "best_iteration", params["n_estimators"] - 1)),
        "best_params": params,
        "best_params_json": json.dumps(params, sort_keys=True, default=str),
        **dataset_summary,
        **metrics,
        **_analyze_test_outputs(out_dir),
        **_amplitude_analysis(out_dir),
        **_prediction_metric_block(out_dir, "test"),
    }


def _build_test_windows(dataset_path: str) -> dict[str, Any]:
    df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())
    cfg = _compose_cfg("naive_window_cfg", "seq2seq_attention")
    _train_dates, _val_dates, test_dates = processing.resolve_holdout_split_dates(
        unique_dates,
        split_cfg=cfg.training,
        default_val_ratio=float(cfg.training.get("val_ratio", 0.15)),
        default_test_ratio=float(cfg.training.get("test_ratio", 0.15)),
    )
    df_test = df_full[df_full["Data e Hora"].isin(test_dates)].copy()
    in_seq_len = int(cfg.experiment.in_seq_len)
    out_seq_len = int(cfg.experiment.out_seq_len)
    histories, targets, dates, stations, masks = [], [], [], [], []
    total_window = in_seq_len + out_seq_len
    for station, group in df_test.groupby("Estacao"):
        group = group.sort_values("Data e Hora").reset_index(drop=True)
        if len(group) < total_window:
            continue
        target = group[cfg.data_source.target_col].to_numpy(dtype=float)
        target_missing = (
            group[f"{cfg.data_source.target_col}__miss"].to_numpy(dtype=float)
            if f"{cfg.data_source.target_col}__miss" in group
            else np.zeros(len(group), dtype=float)
        )
        dt = group["Data e Hora"].to_numpy(dtype="datetime64[ns]")
        dt_ns = dt.astype("datetime64[ns]").astype(np.int64)
        for start in range(0, len(group) - total_window + 1):
            end = start + total_window - 1
            if dt_ns[end] - dt_ns[start] != (total_window - 1) * 3600 * 1_000_000_000:
                continue
            h0 = start
            y0 = start + in_seq_len
            histories.append(target[h0:y0])
            targets.append(target[y0:y0 + out_seq_len])
            dates.append(dt[y0:y0 + out_seq_len])
            stations.append(station)
            masks.append(target_missing[y0:y0 + out_seq_len] < 0.5)
    return {
        "history": np.asarray(histories, dtype=float),
        "target": np.asarray(targets, dtype=float),
        "dates": np.asarray(dates),
        "stations": np.asarray(stations, dtype=object),
        "observed_mask": np.asarray(masks, dtype=bool),
    }


def _frame_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(finite):
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan, "r2": np.nan, "mbe": np.nan}
    yt = y_true[finite]
    yp = y_pred[finite]
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mape": float(np.mean(np.abs(yt - yp) / (np.abs(yt) + 1e-8)) * 100.0),
        "r2": float(r2_score(yt, yp)) if yt.size > 1 else np.nan,
        "mbe": float(np.mean(yp - yt)),
    }


def _evaluate_prediction_array(
    *,
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    observed_mask: np.ndarray,
    dates: np.ndarray,
    stations: np.ndarray,
    skill_reference_mae: float | None = None,
) -> dict[str, Any]:
    finite_mask = observed_mask & np.isfinite(y_true) & np.isfinite(y_pred)
    overall = _frame_metrics(y_true[finite_mask], y_pred[finite_mask])
    row = {
        "name": name,
        "test/overall_mae": overall["mae"],
        "test/overall_rmse": overall["rmse"],
        "test/overall_mape": overall["mape"],
        "test/overall_r2": overall["r2"],
        "test/overall_mbe": overall["mbe"],
        "observed_point_count": int(finite_mask.sum()),
    }
    for h in (1, 6, 12, 24):
        idx = h - 1
        hm = _frame_metrics(y_true[:, idx][finite_mask[:, idx]], y_pred[:, idx][finite_mask[:, idx]])
        row[f"test/horizon_{h}_mae"] = hm["mae"]
        row[f"test/horizon_{h}_rmse"] = hm["rmse"]
    if skill_reference_mae and math.isfinite(skill_reference_mae):
        row["skill_score_mae_vs_persistence"] = 1.0 - (overall["mae"] / skill_reference_mae)
    pred_frame = pd.DataFrame(
        {
            "sample_idx": np.repeat(np.arange(y_true.shape[0]), y_true.shape[1]),
            "horizon_step": np.tile(np.arange(1, y_true.shape[1] + 1), y_true.shape[0]),
            "datetime": dates.reshape(-1),
            "station": np.repeat(stations, y_true.shape[1]),
            "y_true": y_true.reshape(-1),
            "y_pred": np.clip(y_pred.reshape(-1), a_min=0.0, a_max=None),
        }
    )
    pred_frame = pred_frame[finite_mask.reshape(-1)].copy()
    timeline = (
        pred_frame.groupby(["datetime", "station"], as_index=False)[["y_true", "y_pred"]]
        .mean()
        .reset_index(drop=True)
    )
    out_dir = OUTPUT_DIR / "artifacts" / name / "test_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_frame.to_csv(out_dir / "test_predictions_window_level.csv", index=False)
    timeline.to_csv(out_dir / "test_predictions_timeline.csv", index=False)
    return row


def run_naive_baselines(dataset_path: str) -> list[dict[str, Any]]:
    windows = _build_test_windows(dataset_path)
    hist = windows["history"]
    target = windows["target"]
    mask = windows["observed_mask"]
    if hist.size == 0:
        return []
    horizon = target.shape[1]
    horizon_idx = np.arange(1, horizon + 1)
    predictions = {
        "naive_persistence_t": np.repeat(hist[:, [-1]], horizon, axis=1),
        "naive_seasonal_t_minus_24": hist[:, horizon_idx + 23],
        "naive_seasonal_t_minus_48": hist[:, horizon_idx - 1],
        "naive_moving_avg_6h": np.repeat(hist[:, -6:].mean(axis=1, keepdims=True), horizon, axis=1),
        "naive_moving_avg_24h": np.repeat(hist[:, -24:].mean(axis=1, keepdims=True), horizon, axis=1),
    }
    rows = []
    persistence_mae = None
    for name, pred in predictions.items():
        row = _evaluate_prediction_array(
            name=name,
            y_true=target,
            y_pred=pred,
            observed_mask=mask,
            dates=windows["dates"],
            stations=windows["stations"],
            skill_reference_mae=persistence_mae,
        )
        if name == "naive_persistence_t":
            persistence_mae = row["test/overall_mae"]
            row["skill_score_mae_vs_persistence"] = 0.0
        rows.append(row)
    return rows


def _timeline_path_for(name: str) -> Path | None:
    candidates = [
        OUTPUT_DIR / "artifacts" / name / "test_outputs" / "test_predictions_timeline.csv",
        OFFICIAL_RUNS.get(name, Path("__missing__")) / "test_predictions_timeline.csv",
    ]
    for path in candidates:
        if path and path.exists():
            return path
    return None


def _load_timeline(name: str) -> pd.DataFrame | None:
    path = _timeline_path_for(name)
    if path is None:
        return None
    df = pd.read_csv(path)
    if "datetime" not in df:
        return None
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime", "y_true", "y_pred"]).sort_values(["station", "datetime"])
    return df


def _event_ranges(reference_timeline: pd.DataFrame, threshold: float = 35.0) -> pd.DataFrame:
    high = reference_timeline[reference_timeline["y_true"] >= threshold].copy()
    if high.empty:
        return pd.DataFrame()
    rows = []
    event_id = 0
    for station, group in high.groupby("station"):
        group = group.sort_values("datetime").reset_index(drop=True)
        current = []
        previous = None
        for _, row in group.iterrows():
            if previous is None or (row["datetime"] - previous) <= pd.Timedelta(hours=1):
                current.append(row)
            else:
                event_id += 1
                rows.append(_summarize_event(event_id, station, pd.DataFrame(current)))
                current = [row]
            previous = row["datetime"]
        if current:
            event_id += 1
            rows.append(_summarize_event(event_id, station, pd.DataFrame(current)))
    return pd.DataFrame(rows)


def _summarize_event(event_id: int, station: str, frame: pd.DataFrame) -> dict[str, Any]:
    peak_idx = frame["y_true"].astype(float).idxmax()
    return {
        "event_id": event_id,
        "station": station,
        "start": frame["datetime"].min(),
        "end": frame["datetime"].max(),
        "duration_h": int(len(frame)),
        "observed_peak": float(frame.loc[peak_idx, "y_true"]),
        "observed_peak_time": frame.loc[peak_idx, "datetime"],
        "observed_mean": float(frame["y_true"].mean()),
    }


def run_event_level_analysis(model_names: list[str], threshold: float = 35.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    timelines = {name: _load_timeline(name) for name in model_names}
    timelines = {name: df for name, df in timelines.items() if df is not None and not df.empty}
    if not timelines:
        return pd.DataFrame(), pd.DataFrame()
    ref_name = "lstm_direct_clean_pm10_hpo" if "lstm_direct_clean_pm10_hpo" in timelines else next(iter(timelines))
    events = _event_ranges(timelines[ref_name], threshold=threshold)
    rows = []
    for event in events.to_dict("records"):
        start = pd.Timestamp(event["start"])
        end = pd.Timestamp(event["end"])
        obs_peak_time = pd.Timestamp(event["observed_peak_time"])
        station = event["station"]
        for model_name, timeline in timelines.items():
            event_df = timeline[
                (timeline["station"] == station)
                & (timeline["datetime"] >= start)
                & (timeline["datetime"] <= end)
                & (timeline["y_true"] >= threshold)
            ].copy()
            peak_window = timeline[
                (timeline["station"] == station)
                & (timeline["datetime"] >= start - pd.Timedelta(hours=12))
                & (timeline["datetime"] <= end + pd.Timedelta(hours=12))
            ].copy()
            if event_df.empty:
                continue
            pred_peak_time = pd.NaT
            pred_peak_value = np.nan
            lag_hours = np.nan
            if not peak_window.empty:
                pred_peak_idx = peak_window["y_pred"].astype(float).idxmax()
                pred_peak_time = peak_window.loc[pred_peak_idx, "datetime"]
                pred_peak_value = float(peak_window.loc[pred_peak_idx, "y_pred"])
                lag_hours = (pred_peak_time - obs_peak_time).total_seconds() / 3600.0
            at_peak = event_df[event_df["datetime"] == obs_peak_time]
            peak_pred_at_obs = float(at_peak["y_pred"].iloc[0]) if not at_peak.empty else np.nan
            rows.append(
                {
                    **event,
                    "model": model_name,
                    "event_mae": float(np.mean(np.abs(event_df["y_pred"] - event_df["y_true"]))),
                    "event_mbe": float(np.mean(event_df["y_pred"] - event_df["y_true"])),
                    "event_under_rate": float(np.mean(event_df["y_pred"] < event_df["y_true"])),
                    "pred_at_observed_peak": peak_pred_at_obs,
                    "peak_error_at_observed_peak": peak_pred_at_obs - float(event["observed_peak"])
                    if math.isfinite(peak_pred_at_obs)
                    else np.nan,
                    "pred_peak_value_pm12h": pred_peak_value,
                    "pred_peak_time_pm12h": pred_peak_time,
                    "pred_peak_lag_hours": lag_hours,
                }
            )
    return events, pd.DataFrame(rows)


def _append_and_save(filename: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path = OUTPUT_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    _write_json(path.with_suffix(".json"), rows)


def _aggregate_multi_seed(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    metrics = [
        "test/overall_mae",
        "test/overall_rmse",
        "test/overall_r2",
        "test/horizon_1_mae",
        "test/horizon_24_mae",
        "peak35_mae_recomputed",
        "pred_p99",
        "std_ratio",
        "test/overall_mbe",
    ]
    agg_rows = []
    for base_name, group in df.groupby("base_name"):
        row = {"base_name": base_name, "n": int(len(group))}
        for metric in metrics:
            if metric not in group:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_min"] = float(values.min())
            row[f"{metric}_max"] = float(values.max())
        agg_rows.append(row)
    return pd.DataFrame(agg_rows)


def _reference_multi_seed_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    references = [
        (
            "lstm_direct_clean_pm10_hpo",
            "lstm_direct",
            42,
            PROJECT_ROOT / "runtime/reports/sapo_clean_pm10_hpo_all_models_20260509/lstm_direct_clean_pm10_hpo/summary.json",
        ),
        (
            "lstm_recursive_clean_pm10_hpo",
            "lstm_recursive",
            42,
            PROJECT_ROOT / "runtime/reports/sapo_clean_pm10_hpo_all_models_20260509/lstm_recursive_clean_pm10_hpo/summary.json",
        ),
        (
            "weighted_l1_hpo_mae",
            "seq2seq_attention_weighted_l1",
            42,
            PROJECT_ROOT / "runtime/reports/seq2seq_weighted_l1_hpo_20260509/weighted_l1_hpo_mae/summary.json",
        ),
        (
            "weighted_l1_seed_7",
            "seq2seq_attention_weighted_l1",
            7,
            PROJECT_ROOT / "runtime/reports/seq2seq_weighted_l1_final_ablation_20260509/weighted_l1_seed_7/summary.json",
        ),
        (
            "weighted_l1_seed_21",
            "seq2seq_attention_weighted_l1",
            21,
            PROJECT_ROOT / "runtime/reports/seq2seq_weighted_l1_final_ablation_20260509/weighted_l1_seed_21/summary.json",
        ),
        (
            "weighted_l1_seed_123",
            "seq2seq_attention_weighted_l1",
            123,
            PROJECT_ROOT / "runtime/reports/seq2seq_weighted_l1_final_ablation_20260509/weighted_l1_seed_123/summary.json",
        ),
    ]
    for name, base_name, seed, path in references:
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["name"] = name
        payload["base_name"] = base_name
        payload["seed"] = seed
        payload["source"] = "existing_reference"
        rows.append(payload)
    xgb_csv = PROJECT_ROOT / "runtime/reports/sapo_clean_pm10_hpo_all_models_20260509/xgboost_clean_pm10_hpo/summary.json"
    if xgb_csv.exists():
        payload = json.loads(xgb_csv.read_text(encoding="utf-8"))
        payload["name"] = "xgboost_clean_pm10_hpo"
        payload["base_name"] = "xgboost_clean_pm10_hpo"
        payload["seed"] = 42
        payload["source"] = "existing_reference"
        rows.append(payload)
    return rows


def _load_cv_hpo_rows() -> dict[str, dict[str, Any]]:
    path = OUTPUT_DIR / "cv_hpo_summary.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    rows: dict[str, dict[str, Any]] = {}
    for row in df.to_dict("records"):
        name = str(row.get("name", "")).strip()
        if name:
            row["best_params"] = _json_params(row.get("best_params_json"))
            rows[name] = row
    return rows


def _save_cv_hpo_rows(rows_by_name: dict[str, dict[str, Any]]) -> None:
    rows = list(rows_by_name.values())
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "cv_hpo_summary.csv", index=False)
    _write_json(OUTPUT_DIR / "cv_hpo_summary.json", rows)


def _cv_hpo_seed42_rows(rows_by_name: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows_by_name.values():
        payload = dict(row)
        payload["source"] = "cv_hpo_seed42"
        payload["seed"] = 42
        payload["base_name"] = payload.get("base_name") or payload.get("name")
        out.append(payload)
    return out


def _select_final_params(
    rows_by_name: dict[str, dict[str, Any]],
    name: str,
    fallback: dict[str, Any],
) -> dict[str, Any]:
    params = _json_params(rows_by_name.get(name, {}).get("best_params_json"))
    if not params:
        params = _json_params(rows_by_name.get(name, {}).get("best_params"))
    return dict(params or fallback)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    print(f"Output: {OUTPUT_DIR}", flush=True)
    datasets = _prepare_datasets()
    for _name, (_path, summary) in datasets.items():
        _write_json(OUTPUT_DIR / "datasets" / f"{summary['dataset_variant']}_summary.json", summary)

    current_path, current_summary = datasets["clean_pm10_decoder_proxy"]
    seeds = _seeds()

    cv_hpo_rows = _load_cv_hpo_rows()
    selected_cv_models = {
        item.strip()
        for item in os.environ.get("FINAL_CV_HPO_MODELS", "").split(",")
        if item.strip()
    }
    cv_specs = [
        (
            "cv_hpo_lstm_direct_clean_pm10",
            "lstm_direct",
            LSTM_DIRECT_CV_SEARCH_SPACE,
            CV_HPO_FINAL_MAX_EPOCHS,
            [],
        ),
        (
            "cv_hpo_weighted_l1_clean_pm10",
            "seq2seq_attention",
            WEIGHTED_L1_CV_SEARCH_SPACE,
            WEIGHTED_FINAL_MAX_EPOCHS,
            WEIGHTED_L1_OVERRIDES,
        ),
        (
            "cv_hpo_lstm_recursive_clean_pm10",
            "lstm_recursive",
            LSTM_RECURSIVE_CV_SEARCH_SPACE,
            CV_HPO_FINAL_MAX_EPOCHS,
            [],
        ),
    ]
    if RUN_CV_HPO:
        for name, model_name, search_space, epochs, extra in cv_specs:
            if selected_cv_models and name not in selected_cv_models and model_name not in selected_cv_models:
                continue
            if SKIP_EXISTING and name in cv_hpo_rows:
                print(f"Skipping existing {name}", flush=True)
                continue
            print(f"\n=== CV-HPO amplo {name} ===", flush=True)
            row = _run_dl_cv_hpo(
                client=client,
                name=name,
                model_name=model_name,
                search_space=search_space,
                dataset_path=current_path,
                dataset_summary=current_summary,
                final_max_epochs=epochs,
                extra_overrides=extra,
            )
            cv_hpo_rows[name] = row
            _save_cv_hpo_rows(cv_hpo_rows)

        xgb_cv_name = "cv_hpo_xgboost_clean_pm10"
        if not selected_cv_models or xgb_cv_name in selected_cv_models or "xgboost" in selected_cv_models:
            if SKIP_EXISTING and xgb_cv_name in cv_hpo_rows:
                print(f"Skipping existing {xgb_cv_name}", flush=True)
            else:
                print(f"\n=== CV-HPO amplo {xgb_cv_name} ===", flush=True)
                row = _run_xgb_cv_hpo(
                    name=xgb_cv_name,
                    dataset_path=current_path,
                    dataset_summary=current_summary,
                )
                cv_hpo_rows[xgb_cv_name] = row
                _save_cv_hpo_rows(cv_hpo_rows)

    lstm_direct_params = _select_final_params(cv_hpo_rows, "cv_hpo_lstm_direct_clean_pm10", LSTM_DIRECT_PARAMS)
    weighted_l1_params = _select_final_params(cv_hpo_rows, "cv_hpo_weighted_l1_clean_pm10", WEIGHTED_L1_PARAMS)
    lstm_recursive_params = _select_final_params(cv_hpo_rows, "cv_hpo_lstm_recursive_clean_pm10", LSTM_RECURSIVE_PARAMS)
    xgb_params = _select_final_params(cv_hpo_rows, "cv_hpo_xgboost_clean_pm10", XGB_PARAMS)

    multi_rows = _reference_multi_seed_rows()
    multi_rows.extend(_cv_hpo_seed42_rows(cv_hpo_rows))
    existing_multi = _load_existing_rows("multi_seed_runs.csv", ["name"])
    for spec in [
        ("cv_hpo_lstm_direct_clean_pm10", "lstm_direct", lstm_direct_params, CV_HPO_FINAL_MAX_EPOCHS, []),
        (
            "cv_hpo_weighted_l1_clean_pm10",
            "seq2seq_attention",
            weighted_l1_params,
            WEIGHTED_FINAL_MAX_EPOCHS,
            WEIGHTED_L1_OVERRIDES,
        ),
        ("cv_hpo_lstm_recursive_clean_pm10", "lstm_recursive", lstm_recursive_params, CV_HPO_FINAL_MAX_EPOCHS, []),
    ]:
        base_name, model_name, params, epochs, extra = spec
        for seed in seeds:
            run_name = f"{base_name}_seed_{seed}"
            if SKIP_EXISTING and (run_name,) in existing_multi:
                print(f"Skipping existing {run_name}", flush=True)
                multi_rows.append(existing_multi[(run_name,)])
                continue
            print(f"\n=== multi-seed {run_name} ===", flush=True)
            row = _run_dl_fixed(
                client=client,
                name=base_name,
                model_name=model_name,
                best_params=params,
                dataset_path=current_path,
                dataset_summary=current_summary,
                seed=seed,
                final_max_epochs=epochs,
                extra_overrides=extra,
            )
            row["source"] = "new_run"
            multi_rows.append(row)
            _append_and_save("multi_seed_runs.csv", multi_rows)

    existing_xgb = {
        tuple(row.get(col) for col in ["name"]): row
        for row in pd.DataFrame(multi_rows).to_dict("records")
    }
    for seed in seeds:
        run_name = f"cv_hpo_xgboost_clean_pm10_seed_{seed}"
        if SKIP_EXISTING and (run_name,) in existing_multi:
            print(f"Skipping existing {run_name}", flush=True)
            continue
        if (run_name,) in existing_xgb:
            continue
        print(f"\n=== multi-seed {run_name} ===", flush=True)
        row = _run_xgb_fixed(
            name="cv_hpo_xgboost_clean_pm10",
            dataset_path=current_path,
            dataset_summary=current_summary,
            seed=seed,
            params=xgb_params,
        )
        row["source"] = "new_run"
        multi_rows.append(row)
        _append_and_save("multi_seed_runs.csv", multi_rows)

    multi_df = pd.DataFrame(multi_rows)
    multi_df.to_csv(OUTPUT_DIR / "multi_seed_runs.csv", index=False)
    multi_agg = _aggregate_multi_seed(multi_rows)
    multi_agg.to_csv(OUTPUT_DIR / "multi_seed_aggregate.csv", index=False)

    print("\n=== naive baselines ===", flush=True)
    naive_rows = run_naive_baselines(current_path)
    _append_and_save("naive_baselines.csv", naive_rows)

    print("\n=== PM10 causal ablation ===", flush=True)
    pm10_rows: list[dict[str, Any]] = []
    for variant, decoder_exact in [
        ("clean_pm10_decoder_proxy", PM10_DECODER_EXACT),
        ("pm10_history_no_decoder_proxy", []),
        ("pm25_time_only", []),
    ]:
        dataset_path, dataset_summary = datasets[variant]
        row = _run_dl_fixed(
            client=client,
            name=f"pm10_ablation_lstm_direct_cv_hpo_{variant}",
            model_name="lstm_direct",
            best_params=lstm_direct_params,
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
            seed=42,
            final_max_epochs=CV_HPO_FINAL_MAX_EPOCHS,
            decoder_exact=decoder_exact,
        )
        row["ablation_family"] = "pm10_causal"
        pm10_rows.append(row)
        xgb_row = _run_xgb_fixed(
            name=f"pm10_ablation_xgboost_cv_hpo_{variant}",
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
            seed=42,
            decoder_exact=decoder_exact,
            params=xgb_params,
        )
        xgb_row["ablation_family"] = "pm10_causal"
        pm10_rows.append(xgb_row)
        _append_and_save("pm10_causal_ablation.csv", pm10_rows)

    print("\n=== mask/imputation ablation ===", flush=True)
    mask_rows: list[dict[str, Any]] = []
    no_mask_row = _run_dl_fixed(
        client=client,
        name="mask_ablation_lstm_direct_cv_hpo_linear_loss_metrics_include_imputed",
        model_name="lstm_direct",
        best_params=lstm_direct_params,
        dataset_path=current_path,
        dataset_summary=current_summary,
        seed=42,
        final_max_epochs=CV_HPO_FINAL_MAX_EPOCHS,
        ignore_imputed_target_for_loss=False,
        ignore_imputed_target_for_metrics=False,
    )
    no_mask_row["ablation_family"] = "mask_imputation"
    no_mask_row["mask_imputation_variant"] = "linear_no_mask_loss_metrics"
    mask_rows.append(no_mask_row)
    knn_path, knn_summary = _prepare_knn_dataset()
    knn_row = _run_dl_fixed(
        client=client,
        name="mask_ablation_lstm_direct_cv_hpo_knn_masked",
        model_name="lstm_direct",
        best_params=lstm_direct_params,
        dataset_path=knn_path,
        dataset_summary=knn_summary,
        seed=42,
        final_max_epochs=CV_HPO_FINAL_MAX_EPOCHS,
        ignore_imputed_target_for_loss=True,
        ignore_imputed_target_for_metrics=True,
    )
    knn_row["ablation_family"] = "mask_imputation"
    knn_row["mask_imputation_variant"] = "knn_masked"
    mask_rows.append(knn_row)
    _append_and_save("mask_imputation_ablation.csv", mask_rows)

    print("\n=== event-level peak analysis ===", flush=True)
    event_model_names = [
        "cv_hpo_lstm_direct_clean_pm10",
        "cv_hpo_xgboost_clean_pm10",
        "cv_hpo_lstm_recursive_clean_pm10",
        "cv_hpo_weighted_l1_clean_pm10",
        "naive_persistence_t",
        "naive_seasonal_t_minus_24",
    ]
    events_df, event_rows_df = run_event_level_analysis(event_model_names)
    events_df.to_csv(OUTPUT_DIR / "event_level_observed_events.csv", index=False)
    event_rows_df.to_csv(OUTPUT_DIR / "event_level_model_metrics.csv", index=False)
    if not event_rows_df.empty:
        event_summary = (
            event_rows_df.groupby("model", as_index=False)
            .agg(
                events=("event_id", "nunique"),
                event_mae_mean=("event_mae", "mean"),
                event_mbe_mean=("event_mbe", "mean"),
                event_under_rate_mean=("event_under_rate", "mean"),
                peak_error_at_observed_peak_mean=("peak_error_at_observed_peak", "mean"),
                pred_peak_lag_hours_mean=("pred_peak_lag_hours", "mean"),
            )
        )
        event_summary.to_csv(OUTPUT_DIR / "event_level_model_summary.csv", index=False)

    summary_payload = {
        "output_dir": str(OUTPUT_DIR),
        "seeds": seeds,
        "datasets": {name: summary for name, (_path, summary) in datasets.items()},
        "cv_hpo_rows": len(cv_hpo_rows),
        "cv_hpo_trials_dl": CV_HPO_DL_TRIALS,
        "cv_hpo_trials_xgb": CV_HPO_XGB_TRIALS,
        "cv_hpo_max_epochs": CV_HPO_MAX_EPOCHS,
        "cv_n_splits": CV_N_SPLITS,
        "multi_seed_rows": len(multi_rows),
        "naive_rows": len(naive_rows),
        "pm10_ablation_rows": len(pm10_rows),
        "mask_imputation_rows": len(mask_rows),
        "event_count": int(len(events_df)),
    }
    _write_json(OUTPUT_DIR / "suite_manifest.json", summary_payload)
    print(json.dumps(summary_payload, indent=2, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
