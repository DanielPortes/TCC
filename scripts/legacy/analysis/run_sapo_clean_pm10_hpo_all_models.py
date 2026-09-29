from __future__ import annotations

import gc
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
import xgboost as xgb
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.tasks import model_tasks  # noqa: E402
from scripts.legacy.analysis.run_seq2seq_barra_feature_ablation import (  # noqa: E402
    COMMON_TRIM_STEPS,
    PM10_DECODER_EXACT,
    _add_proxy,
    _time_columns,
)
from scripts.legacy.analysis.run_seq2seq_barra_recent_ablation_suite import (  # noqa: E402
    _prediction_metric_block,
)
from scripts.legacy.analysis.run_seq2seq_improvement_suite import (  # noqa: E402
    _analyze_test_outputs,
    _artifact_cache_dir,
    _artifact_test_outputs_dir,
    _best_checkpoint_epoch,
    _write_json,
)
from scripts.legacy.analysis.run_seq2seq_imputation_ablation import (  # noqa: E402
    _dataset_quality_summary,
    _target_truth_analysis,
)
from scripts.legacy.analysis.run_seq2seq_root_cause_ablation import _amplitude_analysis  # noqa: E402
from scripts.run_quick_experiment import prepare_dataset_simple  # noqa: E402
from src.data import processing  # noqa: E402
from src.training.trainer import run_final_model_training, run_optuna_study  # noqa: E402


CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_pm25_cmd_sapo_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "sapo_clean_pm10_hpo_all_models_20260509"
EXPERIMENT_NAME = "Sapo_Clean_PM10_HPO_All_Models_2026_05_09"

DL_HPO_TRIALS = int(os.environ.get("DL_HPO_TRIALS", "10") or 10)
XGB_HPO_TRIALS = int(os.environ.get("XGB_HPO_TRIALS", "12") or 12)
HPO_MAX_EPOCHS = int(os.environ.get("HPO_MAX_EPOCHS", "12") or 12)
FINAL_MAX_EPOCHS = int(os.environ.get("FINAL_MAX_EPOCHS", "36") or 36)

COMMON_OVERRIDES = [
    "optimization.n_trials=0",
    "optimization.max_epochs=0",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    f"training.max_epochs_final={FINAL_MAX_EPOCHS}",
    "training.patience_final=8",
    "training.patience_hpo=4",
    "training.n_splits_validation=1",
    "training.cv_val_size_ratio=0.15",
    "training.hpo_fold_specific_imputation=false",
    "training.accumulate_grad_batches=1",
    "training.dataset_device=auto",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_learning_curves=true",
    "training.log_test_artifacts=true",
    "training.log_test_artifacts_max_rows=2000000",
    "training.monitor_metric_hpo=val/mae",
    "training.monitor_mode_hpo=min",
    "training.monitor_metric_final=val/mae",
    "training.monitor_mode_final=min",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=3",
    "training.compile_for_hpo=false",
    "dataset.train_window_stride=4",
    "dataset.eval_window_stride=1",
    "data_source.disable_cache=false",
    "ignore_imputed_target_for_loss=true",
    "ignore_imputed_target_for_metrics=true",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

SEQ2SEQ_STACK = [
    "model.residual_learning=true",
    "model.residual_baseline_mode=lag_ensemble",
    "model.residual_baseline_lags=[24,48]",
    "model.residual_baseline_use_observed_mask=false",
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
]

DL_VARIANTS: list[dict[str, Any]] = [
    {
        "name": "seq2seq_attention_clean_pm10_hpo",
        "model": "seq2seq_attention",
        "kind": "dl",
        "description": "Seq2Seq attention no contrato vencedor clean PM10 decoder proxy.",
        "overrides": [*SEQ2SEQ_STACK],
        "search_space": {
            "model.lr": "choice(0.0004,0.0008,0.0012,0.0018,0.0025,0.0035,0.005)",
            "model.weight_decay": "choice(0,0.000001,0.000005,0.00001,0.00005,0.0001)",
            "model.dropout": "choice(0.05,0.10,0.15,0.20,0.25)",
            "model.hidden_dim_encoder": "choice(64,96,128,160)",
            "model.hidden_dim_decoder": "choice(64,96,128,160,192)",
            "model.num_layers": "choice(1,2,3)",
            "model.input_attention_hidden_dim": "choice(64,96,128)",
            "model.horizon_embedding_dim": "choice(8,16,24,32)",
            "model.loss_config.huber_delta": "choice(0.5,1.0,1.5,2.0)",
        },
    },
    {
        "name": "seq2seq_basic_clean_pm10_hpo",
        "model": "seq2seq_basic",
        "kind": "dl",
        "description": "Seq2Seq básico com residual lag24/48 e PM10 proxy/trend no decoder.",
        "overrides": [
            "model.residual_learning=true",
            "model.residual_baseline_mode=lag_ensemble",
            "model.residual_baseline_lags=[24,48]",
            "model.residual_baseline_use_observed_mask=false",
            "model.decoder_output_activation=identity",
        ],
        "search_space": {
            "model.lr": "choice(0.0004,0.0008,0.0012,0.0018,0.0025,0.0035,0.005)",
            "model.weight_decay": "choice(0,0.000001,0.000005,0.00001,0.00005,0.0001)",
            "model.dropout": "choice(0.05,0.10,0.15,0.20,0.25)",
            "model.hidden_dim": "choice(64,96,128,160,192,256)",
            "model.num_layers": "choice(1,2,3)",
            "model.loss_config.huber_delta": "choice(0.5,1.0,1.5,2.0)",
        },
    },
    {
        "name": "lstm_direct_clean_pm10_hpo",
        "model": "lstm_direct",
        "kind": "dl",
        "description": "LSTM direto com future inputs causais PM10/time no mesmo dataset limpo.",
        "overrides": [
            "model.use_known_future_inputs=true",
        ],
        "search_space": {
            "model.lr": "choice(0.0004,0.0008,0.0012,0.0018,0.0025,0.0035,0.005)",
            "model.weight_decay": "choice(0,0.000001,0.000005,0.00001,0.00005,0.0001)",
            "model.dropout": "choice(0.05,0.10,0.15,0.20,0.25)",
            "model.hidden_dim": "choice(64,96,128,192,256)",
            "model.num_layers": "choice(1,2,3)",
            "model.pooling": "choice(last,mean,attention)",
            "model.loss_config.huber_delta": "choice(0.5,1.0,1.5,2.0)",
        },
    },
    {
        "name": "lstm_recursive_clean_pm10_hpo",
        "model": "lstm_recursive",
        "kind": "dl",
        "description": "LSTM recursivo com future inputs causais PM10/time no mesmo dataset limpo.",
        "overrides": [
            "model.use_known_future_inputs=true",
        ],
        "search_space": {
            "model.lr": "choice(0.0004,0.0008,0.0012,0.0018,0.0025,0.0035,0.005)",
            "model.weight_decay": "choice(0,0.000001,0.000005,0.00001,0.00005,0.0001)",
            "model.dropout": "choice(0.05,0.10,0.15,0.20,0.25)",
            "model.hidden_dim": "choice(64,96,128,192,256)",
            "model.num_layers": "choice(1,2,3)",
            "model.loss_config.huber_delta": "choice(0.5,1.0,1.5,2.0)",
        },
    },
]

XGB_BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=true",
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
    "baseline.use_gpu=auto",
    "baseline.n_jobs=auto",
    "baseline.max_cached_hist_node=2048",
]

SAPO_CLEAN_REFERENCE = {
    "name": "sapo_clean_pm10_decoder_proxy_no_hpo_reference",
    "kind": "reference",
    "run_id": "97d06e26e0e8432698a1619f17bcdab0",
    "test/overall_mae": 2.9287896156311035,
    "test/overall_rmse": 4.033632278442383,
    "test/overall_mape": 23.938386917114258,
    "test/overall_r2": 0.4638030230998993,
    "test/horizon_1_mae": 3.071751832962036,
    "test/horizon_12_mae": 2.9613399505615234,
    "test/horizon_24_mae": 3.0686795711517334,
    "test_wape": 21.54757146927498,
    "test_smape": 22.04239200475729,
    "peak35_mae_recomputed": 13.756230678313818,
}


def _compose_cfg(run_name: str, model_name: str, overrides: list[str], *, for_xgboost: bool = False):
    compose_overrides = [
        *COMMON_OVERRIDES,
        f"model={model_name}",
        "baseline.enabled=false",
        "model.compile_model=false",
        *overrides,
    ]
    if for_xgboost:
        compose_overrides = [*COMMON_OVERRIDES, *XGB_BASE_OVERRIDES, *overrides]

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=compose_overrides)

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = run_name
    if cfg.model.get("loss_config") is None:
        cfg.model.loss_config = {"type": "huber", "huber_delta": 1.0}
    if cfg.model.name in {"seq2seq_attention", "seq2seq_basic"}:
        cfg.model.decoder_exog_allowlist_exact = list(PM10_DECODER_EXACT)
        cfg.model.decoder_exog_allowlist_prefixes = ["sin_", "cos_"]
    else:
        cfg.model.known_future_allowlist_exact = list(PM10_DECODER_EXACT)
        cfg.model.known_future_allowlist_prefixes = ["sin_", "cos_"]
        cfg.model.known_future_mode = "strict_causal"
        cfg.model.use_known_future_inputs = True
        if cfg.model.name == "lstm_direct" and cfg.model.get("pooling") is None:
            cfg.model.pooling = "last"
    if for_xgboost:
        cfg.baseline.known_future_allowlist_exact = list(PM10_DECODER_EXACT)
        cfg.baseline.known_future_allowlist_prefixes = ["sin_", "cos_"]
        cfg.baseline.known_future_mode = "strict_causal"
    OmegaConf.set_struct(cfg, True)
    return cfg


def _with_hpo(cfg, run_name: str, search_space: dict[str, str], n_trials: int, max_epochs: int):
    OmegaConf.set_struct(cfg, False)
    cfg.optimization.n_trials = int(n_trials)
    cfg.optimization.max_epochs = int(max_epochs)
    cfg.optimization.min_completed_trials = min(5, int(n_trials))
    cfg.optimization.study_name_suffix = run_name
    cfg.hydra = {"sweeper": {"params": search_space}}
    OmegaConf.set_struct(cfg, True)
    return cfg


def _prepare_clean_pm10_dataset(base_dataset_path: str) -> tuple[str, dict[str, Any]]:
    df = pd.read_parquet(base_dataset_path).sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    _add_proxy(df, "PM10", "PM10")
    group_pos = df.groupby("Estacao").cumcount()
    df = df[group_pos >= COMMON_TRIM_STEPS].copy()
    keep_cols = [
        "Data e Hora",
        "Estacao",
        "PM2.5",
        "PM10",
        "PM2.5__miss",
        "PM10__miss",
        *_time_columns(df),
        *PM10_DECODER_EXACT,
    ]
    keep_cols = [col for col in dict.fromkeys(keep_cols) if col in df.columns]
    out = df[keep_cols].dropna().reset_index(drop=True)
    output_path = OUTPUT_DIR / "datasets" / "sapo_clean_pm10_decoder_proxy.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)
    numeric_cols = [
        col for col in out.columns if col not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(out[col])
    ]
    return str(output_path), {
        "feature_dataset_path": str(output_path),
        "feature_rows": int(len(out)),
        "feature_min_date": str(out["Data e Hora"].min()),
        "feature_max_date": str(out["Data e Hora"].max()),
        "feature_numeric_count": int(len(numeric_cols)),
        "feature_columns": keep_cols,
        "pm25_missing_pct": float(out["PM2.5__miss"].mean() * 100.0) if "PM2.5__miss" in out else None,
        "pm10_missing_pct": float(out["PM10__miss"].mean() * 100.0) if "PM10__miss" in out else None,
    }


def _metric(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    return float(value) if value is not None else None


def _compact_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    return {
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
        "val/overall_mae": _metric(metrics, "val/overall_mae"),
        "val/overall_rmse": _metric(metrics, "val/overall_rmse"),
        "val/overall_mape": _metric(metrics, "val/overall_mape"),
        "val/overall_r2": _metric(metrics, "val/overall_r2"),
    }


def _run_dl_variant(
    *,
    client: MlflowClient,
    spec: dict[str, Any],
    dataset_path: str,
    dataset_summary: dict[str, Any],
) -> dict[str, Any]:
    run_name = spec["name"]
    cfg = _compose_cfg(run_name, spec["model"], list(spec.get("overrides", [])))
    cfg = _with_hpo(cfg, run_name, spec["search_space"], DL_HPO_TRIALS, HPO_MAX_EPOCHS)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("feature_contract", "clean_pm10_decoder_proxy")
        mlflow.set_tag("model_family", spec["model"])
        best_params = run_optuna_study(cfg, dataset_path, run.info.run_id)
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=best_params,
            parent_run_id=run.info.run_id,
        )
        artifact_dir = _artifact_test_outputs_dir(
            client=client,
            run_id=run.info.run_id,
            dst_dir=_artifact_cache_dir(OUTPUT_DIR, run_name),
        )
        row = {
            "name": run_name,
            "kind": "dl",
            "model": spec["model"],
            "description": spec["description"],
            "run_id": run.info.run_id,
            "hpo_trials": DL_HPO_TRIALS,
            "hpo_max_epochs": HPO_MAX_EPOCHS,
            "final_max_epochs": FINAL_MAX_EPOCHS,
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


def _xgb_params_from_trial(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_categorical("n_estimators", [160, 240, 320]),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
        "max_bin": trial.suggest_categorical("max_bin", [64, 128]),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        "early_stopping_rounds": trial.suggest_categorical("early_stopping_rounds", [10, 15]),
        "max_cached_hist_node": 2048,
    }


def _xgb_native_params(params: dict[str, Any], cfg, use_gpu: bool, n_jobs: int) -> dict[str, Any]:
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
        "seed": int(cfg.seed),
    }
    if params.get("max_cached_hist_node") is not None:
        native["max_cached_hist_node"] = int(params["max_cached_hist_node"])
    if use_gpu:
        native["device"] = "cuda"
    else:
        native["nthread"] = int(n_jobs)
    return native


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


def _xgb_objective(trial: optuna.Trial, cfg, splits: dict[str, Any]) -> float:
    params = _xgb_params_from_trial(trial)
    baseline_cfg = model_tasks._get_baseline_cfg(cfg)
    xgb_device = model_tasks._resolve_xgb_runtime_device(baseline_cfg)
    xgb_use_gpu = xgb_device == "cuda"
    n_jobs = model_tasks._resolve_xgb_n_jobs(baseline_cfg)
    horizon_indices = splits["horizon_indices"]
    train_mask = np.asarray(splits["train_meta"]["target_observed_mask"], dtype=bool)
    val_mask = np.asarray(splits["val_meta"]["target_observed_mask"], dtype=bool)
    train_selector = model_tasks._complete_horizon_selector(train_mask, horizon_indices)
    val_selector = model_tasks._complete_horizon_selector(val_mask, horizon_indices)
    if not np.any(train_selector):
        return float("inf")
    if not np.any(val_selector):
        val_selector = train_selector
        X_val_selected = splits["X_train"][train_selector]
        y_val_selected = splits["y_train"][:, horizon_indices][train_selector]
    else:
        X_val_selected = splits["X_val"][val_selector]
        y_val_selected = splits["y_val"][:, horizon_indices][val_selector]

    X_train_selected = splits["X_train"][train_selector]
    y_train_selected = splits["y_train"][:, horizon_indices][train_selector]
    native_params = _xgb_native_params(params, cfg, xgb_use_gpu, n_jobs)
    actual_use_gpu = xgb_use_gpu
    dtrain = dval = None
    try:
        if actual_use_gpu and torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        dtrain = model_tasks._xgb_matrix(
            X_train_selected,
            label=y_train_selected,
            use_gpu=actual_use_gpu,
            max_bin=int(params["max_bin"]),
        )
        dval = model_tasks._xgb_matrix(
            X_val_selected,
            label=y_val_selected,
            use_gpu=actual_use_gpu,
            max_bin=int(params["max_bin"]),
            ref=dtrain if actual_use_gpu else None,
        )
        bst = xgb.train(
            native_params,
            dtrain,
            num_boost_round=int(params["n_estimators"]),
            evals=[(dtrain, "train"), (dval, "eval")],
            early_stopping_rounds=int(params["early_stopping_rounds"]),
            verbose_eval=False,
        )
    except xgb.core.XGBoostError as exc:
        if not (actual_use_gpu and model_tasks._is_xgb_cuda_oom(exc)):
            raise
        actual_use_gpu = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        cpu_params = _xgb_native_params(params, cfg, False, n_jobs)
        dtrain = xgb.DMatrix(X_train_selected, label=y_train_selected)
        dval = xgb.DMatrix(X_val_selected, label=y_val_selected)
        bst = xgb.train(
            cpu_params,
            dtrain,
            num_boost_round=int(params["n_estimators"]),
            evals=[(dtrain, "train"), (dval, "eval")],
            early_stopping_rounds=int(params["early_stopping_rounds"]),
            verbose_eval=False,
        )

    y_pred_val = model_tasks._predict_xgboost_split(
        bst,
        splits["X_val"],
        horizon_count=len(horizon_indices),
        use_gpu=actual_use_gpu,
        max_bin=int(params["max_bin"]),
        ref=dtrain,
        split_name="val",
    )
    val_eval = model_tasks._evaluate_xgboost_split_predictions(
        split_name="val",
        y=splits["y_val"],
        y_pred=y_pred_val,
        metadata=splits["val_meta"],
        target_mask=val_mask,
        horizon_indices=horizon_indices,
        horizon_labels=splits["horizon_labels"],
        logger=None,
    )
    score = val_eval.get("metrics", {}).get("val/overall_mae")
    if score is None or not np.isfinite(float(score)):
        return float("inf")
    mlflow.log_metric("xgb_hpo_val_mae", float(score), step=trial.number)
    return float(score)


def _run_xgboost_without_prefect(dataset_path: str, cfg, parent_run_id: str) -> dict[str, float]:
    logger = logging.getLogger("sapo-clean-pm10-xgboost-hpo")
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


def _run_xgb_hpo(
    *,
    client: MlflowClient,
    experiment_id: str,
    dataset_path: str,
    dataset_summary: dict[str, Any],
) -> dict[str, Any]:
    run_name = "xgboost_clean_pm10_hpo"
    cfg = _compose_cfg(
        run_name,
        "seq2seq_attention",
        [
            "baseline.n_estimators=240",
            "baseline.learning_rate=0.05",
            "baseline.max_bin=128",
            "baseline.max_depth=4",
            "baseline.subsample=0.8",
            "baseline.colsample_bytree=0.8",
            "baseline.early_stopping_rounds=15",
        ],
        for_xgboost=True,
    )
    splits = _prepare_xgb_splits(dataset_path, cfg)
    study = optuna.create_study(
        direction="minimize",
        study_name=f"sapo_clean_pm10_xgboost_{run_name}_v2",
        storage="sqlite:///runtime/optuna/optuna_studies.db",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )

    with mlflow.start_run(run_name=run_name) as parent_run:
        parent_run_id = parent_run.info.run_id
        mlflow.set_tag("feature_contract", "clean_pm10_decoder_proxy")
        mlflow.set_tag("model_family", "xgboost")
        mlflow.log_params(
            {
                "xgb_hpo_trials": XGB_HPO_TRIALS,
                "xgb_hpo_objective": "val/overall_mae",
                "xgb_hpo_train_window_stride": int(cfg.dataset.get("train_window_stride", 1) or 1),
                "xgb_hpo_eval_window_stride": int(cfg.dataset.get("eval_window_stride", 1) or 1),
            }
        )
        completed_before = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        trials_to_run = max(0, XGB_HPO_TRIALS - len(study.trials))
        if completed_before < min(5, XGB_HPO_TRIALS):
            trials_to_run = max(trials_to_run, min(5, XGB_HPO_TRIALS) - completed_before)
        if trials_to_run > 0:
            study.optimize(
                lambda trial: _xgb_objective(trial, cfg, splits),
                n_trials=trials_to_run,
                gc_after_trial=True,
                n_jobs=1,
            )
        if not [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]:
            raise RuntimeError("XGBoost HPO did not complete any trial.")
        best_params = dict(study.best_trial.params)
        best_params["max_cached_hist_node"] = 2048
        mlflow.log_params({f"best_xgb_{key}": value for key, value in best_params.items()})
        mlflow.log_metric("best_xgb_val_mae", float(study.best_value))

    OmegaConf.set_struct(cfg, False)
    for key, value in best_params.items():
        setattr(cfg.baseline, key, value)
    OmegaConf.set_struct(cfg, True)

    metrics = _run_xgboost_without_prefect(dataset_path, cfg, parent_run_id)
    child_run_id = _xgb_child_run_id(client, experiment_id, parent_run_id)
    artifact_dir = _artifact_test_outputs_dir(
        client=client,
        run_id=child_run_id,
        dst_dir=_artifact_cache_dir(OUTPUT_DIR, run_name),
    )
    return {
        "name": run_name,
        "kind": "xgboost",
        "model": "xgboost_multi_output_tree",
        "description": "XGBoost multi-output com HPO no mesmo contrato clean PM10 decoder proxy.",
        "run_id": child_run_id,
        "parent_run_id": parent_run_id,
        "hpo_trials": XGB_HPO_TRIALS,
        "hpo_objective_val_mae": float(study.best_value),
        "best_params": best_params,
        "best_params_json": json.dumps(best_params, sort_keys=True, default=str),
        **dataset_summary,
        **_compact_metrics(metrics),
        **_analyze_test_outputs(artifact_dir),
        **_amplitude_analysis(artifact_dir),
        **_prediction_metric_block(artifact_dir, "test"),
    }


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


def _save_outputs(rows_by_name: dict[str, dict[str, Any]]) -> None:
    rows = list(rows_by_name.values())
    comparison = [SAPO_CLEAN_REFERENCE, *sorted(
        rows,
        key=lambda row: float(row.get("test/overall_mae", float("inf")) or float("inf")),
    )]
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "sapo_clean_pm10_hpo_all_models_summary.csv", index=False)
    pd.DataFrame(comparison).to_csv(OUTPUT_DIR / "sapo_clean_pm10_hpo_vs_reference.csv", index=False)
    _write_json(OUTPUT_DIR / "sapo_clean_pm10_hpo_all_models_summary.json", rows)
    _write_json(OUTPUT_DIR / "sapo_clean_pm10_hpo_vs_reference.json", comparison)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected = {
        item.strip()
        for item in os.environ.get("SAPO_HPO_MODELS", "").split(",")
        if item.strip()
    }
    force = os.environ.get("FORCE_SAPO_HPO", "0") == "1"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {EXPERIMENT_NAME}")

    base_cfg = _compose_cfg("sapo_clean_pm10_dataset_base", "seq2seq_attention", SEQ2SEQ_STACK)
    base_dataset_path = str(prepare_dataset_simple(base_cfg))
    dataset_path, dataset_summary = _prepare_clean_pm10_dataset(base_dataset_path)
    _write_json(OUTPUT_DIR / "sapo_clean_pm10_dataset_summary.json", dataset_summary)
    print(json.dumps(dataset_summary, indent=2, ensure_ascii=False), flush=True)

    rows_by_name = _load_existing_rows()

    for spec in DL_VARIANTS:
        run_name = spec["name"]
        if selected and run_name not in selected and spec["model"] not in selected:
            continue
        if not force and run_name in rows_by_name:
            print(f"Skipping existing {run_name}", flush=True)
            continue
        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        row = _run_dl_variant(
            client=client,
            spec=spec,
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
        )
        rows_by_name[run_name] = row
        per_run_dir = OUTPUT_DIR / run_name
        per_run_dir.mkdir(parents=True, exist_ok=True)
        _write_json(per_run_dir / "summary.json", row)
        _write_json(per_run_dir / "best_params.json", row.get("best_params", {}))
        print(
            json.dumps(
                {
                    "name": row["name"],
                    "run_id": row["run_id"],
                    "best_params": row["best_params"],
                    "mae": row.get("test/overall_mae"),
                    "rmse": row.get("test/overall_rmse"),
                    "mape": row.get("test/overall_mape"),
                    "wape": row.get("test_wape"),
                    "r2": row.get("test/overall_r2"),
                    "h1": row.get("test/horizon_1_mae"),
                    "h24": row.get("test/horizon_24_mae"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                },
                indent=2,
                default=float,
                ensure_ascii=False,
            ),
            flush=True,
        )
        _save_outputs(rows_by_name)

    if not selected or "xgboost" in selected or "xgb" in selected or "xgboost_clean_pm10_hpo" in selected:
        run_name = "xgboost_clean_pm10_hpo"
        if force or run_name not in rows_by_name:
            print(f"\n=== {run_name} ===", flush=True)
            row = _run_xgb_hpo(
                client=client,
                experiment_id=experiment.experiment_id,
                dataset_path=dataset_path,
                dataset_summary=dataset_summary,
            )
            rows_by_name[run_name] = row
            per_run_dir = OUTPUT_DIR / run_name
            per_run_dir.mkdir(parents=True, exist_ok=True)
            _write_json(per_run_dir / "summary.json", row)
            _write_json(per_run_dir / "best_params.json", row.get("best_params", {}))
            print(
                json.dumps(
                    {
                        "name": row["name"],
                        "run_id": row["run_id"],
                        "best_params": row["best_params"],
                        "hpo_val_mae": row.get("hpo_objective_val_mae"),
                        "mae": row.get("test/overall_mae"),
                        "rmse": row.get("test/overall_rmse"),
                        "mape": row.get("test/overall_mape"),
                        "wape": row.get("test_wape"),
                        "r2": row.get("test/overall_r2"),
                        "h1": row.get("test/horizon_1_mae"),
                        "h24": row.get("test/horizon_24_mae"),
                    },
                    indent=2,
                    default=float,
                    ensure_ascii=False,
                ),
                flush=True,
            )
        else:
            print(f"Skipping existing {run_name}", flush=True)

    _save_outputs(rows_by_name)
    print(f"\nSaved summary to {OUTPUT_DIR / 'sapo_clean_pm10_hpo_all_models_summary.csv'}", flush=True)
    print(f"Saved comparison to {OUTPUT_DIR / 'sapo_clean_pm10_hpo_vs_reference.csv'}", flush=True)


if __name__ == "__main__":
    main()
