import os
import json
import gc
from typing import Dict, Any, List, Sequence

import mlflow
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from prefect import task, get_run_logger
from pipelines.utils.prefect_artifacts import create_markdown_artifact_on_root_flow
from pipelines.utils.config_materialization import config_contract_tags, validate_concrete_config
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.training.trainer import run_optuna_study, run_final_model_training
from src.data import processing
from src.evaluation import metrics as eval_metrics
from src.data import datasets as dataset_utils

# NOTA: Tasks de modelo (HPO, treinamento) NÃO usam cache do Prefect porque:
# 1. Cada run tem um parent_run_id diferente (invalidaria o cache de qualquer forma)
# 2. O MLflow já rastreia resultados e permite re-execução consciente
# 3. DictConfig tem hash instável, causando cache miss falsos

XGB_BASELINE_INPUT_CONTRACT_VERSION = 3.0
XGB_MULTI_STRATEGY = "multi_output_tree"


def _get_baseline_cfg(cfg_full: DictConfig) -> Dict[str, Any]:
    baseline_cfg = cfg_full.get("baseline", {})
    if isinstance(baseline_cfg, DictConfig):
        return OmegaConf.to_container(baseline_cfg, resolve=True) or {}
    if isinstance(baseline_cfg, dict):
        return baseline_cfg
    return {}


def _resolve_horizon_indices(out_seq_len: int, baseline_cfg: Dict[str, Any]) -> List[int]:
    horizons = baseline_cfg.get("horizons", None)
    if horizons:
        indices = sorted({int(h) - 1 for h in horizons if 1 <= int(h) <= out_seq_len})
        return indices

    max_horizons = baseline_cfg.get("max_horizons", None)
    stride = int(baseline_cfg.get("horizon_stride", 1) or 1)
    all_indices = list(range(0, out_seq_len, stride))
    if max_horizons:
        return all_indices[: int(max_horizons)]
    return all_indices


def _xgb_gpu_available() -> bool:
    try:
        # Check build_info for newer versions
        if hasattr(xgb, "build_info"):
            info = xgb.build_info()
            return info.get("USE_CUDA", False)
        # Fallback for older versions
        return bool(xgb.core._has_cuda_support())
    except Exception:
        return False


def _resolve_xgb_runtime_device(baseline_cfg: Dict[str, Any]) -> str:
    use_gpu_cfg = str(baseline_cfg.get("use_gpu", "auto")).lower().strip()
    if use_gpu_cfg in {"false", "0", "no", "off", "cpu"}:
        return "cpu"
    if torch.cuda.is_available() and _xgb_gpu_available():
        return "cuda"
    return "cpu"


def _resolve_xgb_n_jobs(baseline_cfg: Dict[str, Any]) -> int:
    cpu_count = os.cpu_count() or 1
    cfg_jobs = baseline_cfg.get("n_jobs", "auto")
    if cfg_jobs == "auto" or cfg_jobs is None:
        return min(8, max(1, cpu_count // 2))
    return max(1, int(cfg_jobs))


def _resolve_xgb_multi_strategy(baseline_cfg: Dict[str, Any]) -> str:
    strategy = str(baseline_cfg.get("multi_strategy", XGB_MULTI_STRATEGY) or XGB_MULTI_STRATEGY)
    if strategy != XGB_MULTI_STRATEGY:
        raise ValueError(
            "O baseline XGBoost do TCC usa apenas multi_strategy='multi_output_tree'. "
            f"Valor recebido: {strategy!r}."
        )
    return strategy


def _is_xgb_cuda_oom(exc: xgb.core.XGBoostError) -> bool:
    message = str(exc)
    return (
        "cudaErrorMemoryAllocation" in message
        or "Memory allocation error" in message
        or "out of memory" in message.lower()
    )


def _xgb_matrix(
    data: np.ndarray,
    *,
    label: np.ndarray | None = None,
    use_gpu: bool = False,
    max_bin: int | None = None,
    ref: xgb.DMatrix | None = None,
) -> xgb.DMatrix:
    if use_gpu and hasattr(xgb, "QuantileDMatrix"):
        return xgb.QuantileDMatrix(data, label=label, max_bin=max_bin, ref=ref)
    return xgb.DMatrix(data, label=label)


@task(name="Optuna HPO")
def optimize_hyperparameters_task(
        dataset_path: str,
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, Any]:
    """
    Task de otimização de hiperparâmetros usando Optuna com Cross-Validation.
    """
    logger = get_run_logger()
    validate_concrete_config(cfg_full)
    model_name = cfg_full.model.name
    run_tag = cfg_full.get("run_name_tag", model_name)

    logger.info("=" * 50)
    logger.info(f"🔍 OPTUNA HPO: {model_name}")
    logger.info("=" * 50)
    logger.info(f"📋 Run: {run_tag}")
    logger.info(f"📊 Configuração da otimização:")
    logger.info(f"   - Número de trials: {cfg_full.optimization.n_trials}")
    logger.info(f"   - Épocas por trial: {cfg_full.optimization.max_epochs}")
    logger.info(f"   - Splits de CV: {cfg_full.training.n_splits_validation}")
    logger.info(f"   - Timeout: {cfg_full.optimization.timeout_seconds or 'Sem limite'}")
    logger.info("-" * 50)

    best_params = run_optuna_study(
        cfg=cfg_full,
        dataset_path=dataset_path,
        parent_run_id=mlflow_parent_run_id
    )

    logger.info("=" * 50)
    logger.info(f"✅ OPTUNA HPO CONCLUÍDO: {model_name}")
    logger.info("=" * 50)
    logger.info("🏆 Melhores hiperparâmetros:")
    for k, v in best_params.items():
        logger.info(f"   - {k}: {v}")

    return best_params


@task(name="Train Final Model")
def train_final_model_task(
        dataset_path: str,
        best_params: Dict[str, Any],
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, float]:
    """
    Task de treinamento final do modelo com os melhores hiperparâmetros.
    """
    logger = get_run_logger()
    validate_concrete_config(cfg_full)
    model_name = cfg_full.model.name
    run_tag = cfg_full.get("run_name_tag", model_name)

    logger.info("=" * 50)
    logger.info(f"🚀 TREINAMENTO FINAL: {model_name}")
    logger.info("=" * 50)
    logger.info(f"📋 Run: {run_tag}")
    logger.info(f"📊 Configuração do treinamento:")
    logger.info(f"   - Épocas máximas: {cfg_full.training.max_epochs_final}")
    logger.info(f"   - Patience (early stop): {cfg_full.training.patience_final}")
    logger.info(f"   - Batch size treino: {cfg_full.training.batch_size_train}")
    logger.info(f"   - Batch size val: {cfg_full.training.batch_size_val}")
    logger.info(f"🔧 Hiperparâmetros aplicados:")
    for k, v in best_params.items():
        logger.info(f"   - {k}: {v}")
    logger.info("-" * 50)

    test_metrics = run_final_model_training(
        cfg=cfg_full,
        dataset_path=dataset_path,
        best_params=best_params,
        parent_run_id=mlflow_parent_run_id
    )

    logger.info("=" * 50)
    logger.info(f"✅ TREINAMENTO CONCLUÍDO: {model_name}")
    logger.info("=" * 50)
    logger.info("📈 Métricas de Teste:")
    for k, v in sorted(test_metrics.items()):
        if isinstance(v, float):
            logger.info(f"   - {k}: {v:.4f}")

    return test_metrics


def create_xgboost_features(
    df: pd.DataFrame,
    target_col: str,
    in_seq_len: int,
    out_seq_len: int,
    return_metadata: bool = False,
    append_known_future_inputs: bool = False,
    known_future_mode: str = "strict_causal",
    known_future_allowlist_prefixes: List[str] | None = None,
    known_future_allowlist_exact: List[str] | None = None,
    known_future_exclude_prefixes: List[str] | None = None,
    window_stride: int = 1,
    include_historical_target: bool = False,
    include_station_features: bool = False,
):
    """Cria features de janela deslizante para XGBoost."""
    X_list, y_list = [], []
    dates_list, stations_list, observed_masks_list, start_dates_list = [], [], [], []
    non_feature_cols = ['Data e Hora', 'Estacao']
    total_window = in_seq_len + out_seq_len
    window_stride = max(1, int(window_stride))
    station_names = sorted(df["Estacao"].dropna().unique()) if include_station_features else []
    station2idx = {station: idx for idx, station in enumerate(station_names)}

    for station, group in df.groupby('Estacao'):
        group = group.sort_values('Data e Hora').reset_index(drop=True)
        numeric_cols = sorted([
            col for col in group.columns
            if col not in non_feature_cols and pd.api.types.is_numeric_dtype(group[col])
        ])
        feature_cols = numeric_cols if include_historical_target else [col for col in numeric_cols if col != target_col]
        if not feature_cols:
            continue
        features = group[feature_cols].to_numpy(dtype=np.float32)
        station_feature_block = None
        if include_station_features and station in station2idx:
            station_feature_block = np.zeros((len(group), len(station_names)), dtype=np.float32)
            station_feature_block[:, station2idx[station]] = 1.0
            features = np.concatenate([features, station_feature_block], axis=1)
        target = group[target_col].to_numpy(dtype=np.float32)
        target_dates = group["Data e Hora"].to_numpy(dtype="datetime64[ns]")
        target_missing_col = f"{target_col}__miss"
        target_missing = (
            group[target_missing_col].to_numpy(dtype=np.float32)
            if target_missing_col in group.columns
            else np.zeros(len(group), dtype=np.float32)
        )
        future_known_features = None
        if append_known_future_inputs:
            known_future_indices = dataset_utils.resolve_known_future_feature_indices(
                numeric_cols=numeric_cols,
                target_col=target_col,
                num_stations=len(station_names) if include_station_features else 0,
                known_future_mode=known_future_mode,
                known_future_allowlist_prefixes=known_future_allowlist_prefixes,
                known_future_allowlist_exact=known_future_allowlist_exact,
                known_future_exclude_prefixes=known_future_exclude_prefixes,
            )
            future_known_cols = [
                numeric_cols[idx]
                for idx in known_future_indices
                if idx < len(numeric_cols) and numeric_cols[idx] != target_col
            ]
            future_parts = []
            if future_known_cols:
                future_parts.append(group[future_known_cols].to_numpy(dtype=np.float32))
            if include_station_features and any(idx >= len(numeric_cols) for idx in known_future_indices):
                if station_feature_block is not None:
                    future_parts.append(station_feature_block)
            if future_parts:
                future_known_features = np.concatenate(future_parts, axis=1)
        n_samples = features.shape[0]
        if n_samples < total_window:
            continue
        max_start = n_samples - total_window + 1
        valid_starts = np.arange(max_start)
        dates_ns = target_dates.astype("datetime64[ns]").astype(np.int64)
        freq_ns = 3600 * 1_000_000_000
        expected_delta = freq_ns * (total_window - 1)
        regular_mask = dates_ns[valid_starts + total_window - 1] - dates_ns[valid_starts] == expected_delta
        valid_starts = valid_starts[regular_mask]
        if window_stride > 1:
            valid_starts = valid_starts[::window_stride]
        if valid_starts.size == 0:
            continue
        try:
            from numpy.lib.stride_tricks import sliding_window_view
            x_windows = sliding_window_view(features, window_shape=in_seq_len, axis=0)
            y_windows = sliding_window_view(target, window_shape=out_seq_len, axis=0)
            date_windows = sliding_window_view(target_dates, window_shape=out_seq_len, axis=0)
            missing_windows = sliding_window_view(target_missing, window_shape=out_seq_len, axis=0)
            future_windows = None
            if future_known_features is not None:
                future_windows = sliding_window_view(future_known_features, window_shape=out_seq_len, axis=0)
            x_flat = x_windows[valid_starts].reshape(valid_starts.size, -1)
            if future_windows is not None:
                future_flat = future_windows[in_seq_len + valid_starts].reshape(valid_starts.size, -1)
                x_flat = np.concatenate([x_flat, future_flat], axis=1)
            X_list.append(x_flat)
            y_list.append(y_windows[in_seq_len + valid_starts])
            if return_metadata:
                dates_list.append(date_windows[in_seq_len + valid_starts])
                stations_list.append(np.full((valid_starts.size,), station, dtype=object))
                observed_masks_list.append((missing_windows[in_seq_len + valid_starts] < 0.5).astype(bool))
                start_dates_list.append(target_dates[valid_starts])
        except Exception:
            for i in valid_starts:
                x_window = features[i: i + in_seq_len].reshape(-1)
                if future_known_features is not None:
                    future_window = future_known_features[i + in_seq_len: i + in_seq_len + out_seq_len].reshape(-1)
                    x_window = np.concatenate([x_window, future_window], axis=0)
                y_window = target[i + in_seq_len: i + in_seq_len + out_seq_len]
                X_list.append(x_window)
                y_list.append(y_window)
                if return_metadata:
                    dates_list.append(target_dates[i + in_seq_len: i + in_seq_len + out_seq_len][None, :])
                    stations_list.append(np.array([station], dtype=object))
                    observed_masks_list.append(
                        (target_missing[i + in_seq_len: i + in_seq_len + out_seq_len] < 0.5).astype(bool)[None, :]
                    )
                    start_dates_list.append(np.array([target_dates[i]], dtype="datetime64[ns]"))

    if not X_list:
        empty_x = np.empty((0, 0), dtype=np.float32)
        empty_y = np.empty((0, 0), dtype=np.float32)
        if not return_metadata:
            return empty_x, empty_y
        metadata = {
            "dates": np.empty((0, out_seq_len), dtype="datetime64[ns]"),
            "stations": np.empty((0,), dtype=object),
            "target_observed_mask": np.empty((0, out_seq_len), dtype=bool),
            "window_start_dates": np.empty((0,), dtype="datetime64[ns]"),
        }
        return empty_x, empty_y, metadata
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    if not return_metadata:
        return X, y
    metadata = {
        "dates": np.concatenate(dates_list, axis=0),
        "stations": np.concatenate(stations_list, axis=0),
        "target_observed_mask": np.concatenate(observed_masks_list, axis=0),
        "window_start_dates": np.concatenate(start_dates_list, axis=0),
    }
    return X, y, metadata


def _build_window_level_prediction_frame(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    stations: np.ndarray,
    horizon_steps: List[int] | None = None,
    observed_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    if y_true.size == 0 or y_pred.size == 0:
        return pd.DataFrame(
            columns=["sample_idx", "horizon_step", "datetime", "station", "y_pred_raw", "y_pred", "y_true"]
        )

    num_samples, horizon = y_true.shape
    if horizon_steps is None:
        horizon_labels = np.arange(1, horizon + 1, dtype=int)
    else:
        horizon_labels = np.asarray(horizon_steps, dtype=int)
        if horizon_labels.shape[0] != horizon:
            raise ValueError(
                "horizon_steps deve ter o mesmo comprimento do horizonte de previsão "
                f"({horizon}), recebido {horizon_labels.shape[0]}."
            )

    frame = pd.DataFrame(
        {
            "sample_idx": np.repeat(np.arange(num_samples), horizon),
            "horizon_step": np.tile(horizon_labels, num_samples),
            "datetime": dates.reshape(-1),
            "station": np.repeat(stations, horizon),
            "y_pred_raw": np.asarray(y_pred, dtype=float).reshape(-1),
            "y_pred": np.clip(np.asarray(y_pred, dtype=float).reshape(-1), a_min=0.0, a_max=None),
            "y_true": np.asarray(y_true, dtype=float).reshape(-1),
        }
    )
    if observed_mask is not None:
        observed_mask_arr = np.asarray(observed_mask, dtype=bool)
        if observed_mask_arr.shape != (num_samples, horizon):
            raise ValueError(
                "observed_mask deve ter o mesmo shape de y_true/y_pred "
                f"({(num_samples, horizon)}), recebido {observed_mask_arr.shape}."
            )
        frame = frame[observed_mask_arr.reshape(-1)].copy()
    return frame


def _masked_horizon_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    selector: np.ndarray,
) -> float:
    return _masked_horizon_metrics(y_true, y_pred, selector)["mae"]


def _compute_mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    finite_mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    if not np.any(finite_mask):
        return float("nan")
    y_true_arr = y_true_arr[finite_mask]
    y_pred_arr = y_pred_arr[finite_mask]
    return float(np.mean(np.abs(y_true_arr - y_pred_arr) / (np.abs(y_true_arr) + epsilon)) * 100.0)


def _masked_horizon_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    selector: np.ndarray,
) -> Dict[str, float]:
    selector_arr = np.asarray(selector, dtype=bool)
    if not np.any(selector_arr):
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan")}
    y_true_sel = np.asarray(y_true, dtype=float)[selector_arr]
    y_pred_sel = np.asarray(y_pred, dtype=float)[selector_arr]
    finite_mask = np.isfinite(y_true_sel) & np.isfinite(y_pred_sel)
    if not np.any(finite_mask):
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan")}
    y_true_clean = y_true_sel[finite_mask]
    y_pred_clean = y_pred_sel[finite_mask]
    return {
        "mae": float(mean_absolute_error(y_true_clean, y_pred_clean)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))),
        "mape": _compute_mape(y_true_clean, y_pred_clean),
    }


def _complete_horizon_selector(
    target_observed_mask: np.ndarray,
    horizon_indices: Sequence[int],
) -> np.ndarray:
    mask = np.asarray(target_observed_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"target_observed_mask deve ser 2D; recebido shape={mask.shape}.")
    indices = np.asarray(list(horizon_indices), dtype=int)
    if indices.size == 0:
        return np.zeros(mask.shape[0], dtype=bool)
    if np.any(indices < 0) or np.any(indices >= mask.shape[1]):
        raise ValueError(
            "horizon_indices fora dos limites do target_observed_mask: "
            f"indices={indices.tolist()}, shape={mask.shape}."
        )
    return mask[:, indices].all(axis=1)


def _aggregate_prediction_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    grouped = (
        df.groupby(["datetime", "station"], as_index=False)[["y_true", "y_pred", "y_pred_raw"]]
        .mean()
        .reset_index(drop=True)
    )
    return grouped[np.isfinite(grouped["y_true"]) & np.isfinite(grouped["y_pred"])].copy()


def _save_prediction_artifact(
    df: pd.DataFrame,
    filename: str,
    artifact_dir: str = "test_outputs",
) -> None:
    if df.empty:
        return
    df.to_csv(filename, index=False)
    mlflow.log_artifact(filename, artifact_dir)
    os.remove(filename)


def _compute_frame_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    finite_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not finite_mask.any():
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "mape": float("nan"),
            "wape": float("nan"),
            "smape": float("nan"),
            "r2": float("nan"),
            "mbe": float("nan"),
        }

    y_true_clean = y_true[finite_mask]
    y_pred_clean = y_pred[finite_mask]
    r2 = float(r2_score(y_true_clean, y_pred_clean)) if y_true_clean.size >= 2 else float("nan")
    return {
        "mae": float(mean_absolute_error(y_true_clean, y_pred_clean)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))),
        "mape": _compute_mape(y_true_clean, y_pred_clean),
        "wape": eval_metrics.wape(y_true_clean, y_pred_clean),
        "smape": eval_metrics.smape(y_true_clean, y_pred_clean),
        "r2": r2,
        "mbe": float(np.mean(y_pred_clean - y_true_clean)),
    }


def _xgboost_split_names(metric_prefix: str) -> tuple[str, str]:
    split_name = "val" if metric_prefix in {"val", "validation"} else metric_prefix
    artifact_dir = "validation_outputs" if split_name == "val" else f"{split_name}_outputs"
    return split_name, artifact_dir


def _predict_xgboost_split(
    booster: xgb.Booster,
    X: np.ndarray,
    *,
    horizon_count: int,
    use_gpu: bool,
    max_bin: int,
    ref: xgb.DMatrix | None,
    split_name: str,
) -> np.ndarray:
    dmatrix = _xgb_matrix(
        X,
        use_gpu=use_gpu,
        max_bin=max_bin,
        ref=ref if use_gpu else None,
    )
    y_pred = np.asarray(booster.predict(dmatrix), dtype=np.float32)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, horizon_count)
    expected_shape = (X.shape[0], horizon_count)
    if y_pred.shape != expected_shape:
        raise ValueError(
            f"Predição XGBoost multi-output com shape inesperado em {split_name}: "
            f"recebido={y_pred.shape}, esperado={expected_shape}."
        )
    return np.clip(y_pred, a_min=0.0, a_max=None)


def _evaluate_xgboost_split_predictions(
    *,
    split_name: str,
    y: np.ndarray,
    y_pred: np.ndarray,
    metadata: Dict[str, np.ndarray],
    target_mask: np.ndarray,
    horizon_indices: Sequence[int],
    horizon_labels: List[int],
    logger: Any | None = None,
) -> Dict[str, Any]:
    metric_prefix, _ = _xgboost_split_names(split_name)
    y_subset = y[:, horizon_indices]
    dates_subset = metadata["dates"][:, horizon_indices]
    mask_subset = np.asarray(target_mask, dtype=bool)[:, horizon_indices]
    finite_eval_mask = mask_subset & np.isfinite(y_pred) & np.isfinite(y_subset)

    if not np.any(finite_eval_mask):
        return {
            "valid": False,
            "metrics": {},
            "horizon_metrics": [],
            "window_df": pd.DataFrame(),
            "timeline_df": pd.DataFrame(),
            "y_true_for_artifacts": y_subset.astype(float),
            "y_pred": y_pred,
            "observed_point_count": 0,
        }

    y_true_eval = y_subset[finite_eval_mask]
    y_pred_eval = y_pred[finite_eval_mask]
    overall_metrics = _compute_frame_metrics(y_true_eval, y_pred_eval)

    horizon_metrics = []
    for i, h_idx in enumerate(horizon_indices):
        selector = np.asarray(target_mask, dtype=bool)[:, h_idx]
        horizon_scores = _masked_horizon_metrics(y[:, h_idx], y_pred[:, i], selector)
        hm = {
            "horizon": h_idx + 1,
            "mae": horizon_scores["mae"],
            "rmse": horizon_scores["rmse"],
            "mape": horizon_scores["mape"],
        }
        horizon_metrics.append(hm)
        if logger is not None:
            if np.isnan(hm["mae"]):
                logger.warning(
                    f"   ⚠️ Horizonte t+{h_idx + 1} sem alvos observados em {metric_prefix}; "
                    "registrando métricas como NaN."
                )
            else:
                logger.info(
                    f"   ✓ {metric_prefix} t+{h_idx + 1}: MAE = {hm['mae']:.4f} "
                    f"RMSE = {hm['rmse']:.4f} MAPE = {hm['mape']:.2f}%"
                )

    window_df = _build_window_level_prediction_frame(
        y_true=y_subset,
        y_pred=y_pred,
        dates=dates_subset,
        stations=metadata["stations"],
        horizon_steps=horizon_labels,
        observed_mask=finite_eval_mask,
    )
    timeline_df = _aggregate_prediction_frame(window_df)
    timeline_metrics = _compute_frame_metrics(
        timeline_df["y_true"].to_numpy(dtype=float) if not timeline_df.empty else np.array([], dtype=float),
        timeline_df["y_pred"].to_numpy(dtype=float) if not timeline_df.empty else np.array([], dtype=float),
    )

    metrics = {
        f"{metric_prefix}/input_contract_version": XGB_BASELINE_INPUT_CONTRACT_VERSION,
        f"{metric_prefix}/overall_mae": overall_metrics["mae"],
        f"{metric_prefix}/overall_rmse": overall_metrics["rmse"],
        f"{metric_prefix}/overall_mape": overall_metrics["mape"],
        f"{metric_prefix}/overall_wape": overall_metrics["wape"],
        f"{metric_prefix}/overall_smape": overall_metrics["smape"],
        f"{metric_prefix}/overall_r2": overall_metrics["r2"],
        f"{metric_prefix}/overall_mbe": overall_metrics["mbe"],
        f"{metric_prefix}/timeline_overall_mae": timeline_metrics["mae"],
        f"{metric_prefix}/timeline_overall_rmse": timeline_metrics["rmse"],
        f"{metric_prefix}/timeline_overall_mape": timeline_metrics["mape"],
        f"{metric_prefix}/timeline_overall_r2": timeline_metrics["r2"],
        f"{metric_prefix}/timeline_overall_mbe": timeline_metrics["mbe"],
        f"{metric_prefix}/observed_point_count": float(finite_eval_mask.sum()),
        f"{metric_prefix}/window_count": float(y_subset.shape[0]),
    }
    for hm in horizon_metrics:
        metrics[f"{metric_prefix}/horizon_{hm['horizon']}_mae"] = hm["mae"]
        metrics[f"{metric_prefix}/horizon_{hm['horizon']}_rmse"] = hm["rmse"]
        metrics[f"{metric_prefix}/horizon_{hm['horizon']}_mape"] = hm["mape"]

    y_true_for_artifacts = y_subset.astype(float).copy()
    y_true_for_artifacts[~finite_eval_mask] = np.nan

    return {
        "valid": True,
        "metrics": metrics,
        "overall_metrics": overall_metrics,
        "timeline_metrics": timeline_metrics,
        "horizon_metrics": horizon_metrics,
        "window_df": window_df,
        "timeline_df": timeline_df,
        "y_true_for_artifacts": y_true_for_artifacts,
        "y_pred": y_pred,
        "observed_point_count": int(finite_eval_mask.sum()),
        "sample_stations": metadata["stations"],
    }


def _log_xgboost_split_metrics(
    eval_result: Dict[str, Any],
    *,
    metric_prefix: str,
    log_legacy_test_aliases: bool = False,
) -> None:
    if not eval_result.get("valid", False):
        return

    metric_prefix, _ = _xgboost_split_names(metric_prefix)
    metrics = eval_result["metrics"]
    non_horizon_metrics = {k: v for k, v in metrics.items() if "/horizon_" not in k}
    mlflow.log_metrics(non_horizon_metrics)

    for hm in eval_result["horizon_metrics"]:
        step = int(hm["horizon"])
        mlflow.log_metric(f"{metric_prefix}/horizon_{step}_mae", hm["mae"], step=step)
        mlflow.log_metric(f"{metric_prefix}/horizon_{step}_rmse", hm["rmse"], step=step)
        mlflow.log_metric(f"{metric_prefix}/horizon_{step}_mape", hm["mape"], step=step)

    if not log_legacy_test_aliases:
        return

    overall = eval_result["overall_metrics"]
    timeline = eval_result["timeline_metrics"]
    mlflow.log_metrics({
        "overall_mae": overall["mae"],
        "overall_rmse": overall["rmse"],
        "overall_mape": overall["mape"],
        "overall_r2": overall["r2"],
        "overall_mbe": overall["mbe"],
        "timeline_overall_mae": timeline["mae"],
        "timeline_overall_rmse": timeline["rmse"],
        "timeline_overall_mape": timeline["mape"],
        "timeline_overall_r2": timeline["r2"],
        "timeline_overall_mbe": timeline["mbe"],
    })
    for hm in eval_result["horizon_metrics"]:
        step = int(hm["horizon"])
        mlflow.log_metric(f"horizon_{step}_mae", hm["mae"], step=step)
        mlflow.log_metric(f"horizon_{step}_rmse", hm["rmse"], step=step)
        mlflow.log_metric(f"horizon_{step}_mape", hm["mape"], step=step)


def _save_xgboost_split_artifacts(
    eval_result: Dict[str, Any],
    *,
    metric_prefix: str,
    log_legacy_baseline_horizon: bool = False,
) -> None:
    if not eval_result.get("valid", False):
        return

    split_name, artifact_dir = _xgboost_split_names(metric_prefix)
    horizon_df = pd.DataFrame(eval_result["horizon_metrics"])
    horizon_path = f"xgboost_{split_name}_horizon_metrics.csv"
    horizon_df.to_csv(horizon_path, index=False)
    mlflow.log_artifact(horizon_path, artifact_dir)
    os.remove(horizon_path)
    if log_legacy_baseline_horizon:
        legacy_horizon_path = "xgboost_horizon_metrics.csv"
        horizon_df.to_csv(legacy_horizon_path, index=False)
        mlflow.log_artifact(legacy_horizon_path, "baseline_outputs")
        os.remove(legacy_horizon_path)

    _save_prediction_artifact(
        eval_result["window_df"],
        f"{split_name}_predictions.csv",
        artifact_dir,
    )
    _save_prediction_artifact(
        eval_result["window_df"],
        f"{split_name}_predictions_window_level.csv",
        artifact_dir,
    )
    _save_prediction_artifact(
        eval_result["timeline_df"],
        f"{split_name}_predictions_timeline.csv",
        artifact_dir,
    )


def _build_station_metrics(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    if df.empty or "station" not in df.columns:
        return {}

    station_metrics = {}
    for station in df["station"].dropna().unique():
        if station == "unknown":
            continue
        station_df = df[df["station"] == station]
        if station_df.empty:
            continue
        station_metrics[str(station)] = _compute_frame_metrics(
            station_df["y_true"].to_numpy(dtype=float),
            station_df["y_pred"].to_numpy(dtype=float),
        )
    return station_metrics


def _generate_baseline_visualizations(
    run_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timeline_df: pd.DataFrame,
    sample_stations: np.ndarray | None,
    artifact_context: str = "test",
) -> None:
    if y_true.size == 0 or y_pred.size == 0 or timeline_df.empty:
        return

    from mlflow.tracking import MlflowClient
    from src.visualization.test_artifacts import EvaluationArtifactGenerator

    datetimes = timeline_df["datetime"].to_numpy() if "datetime" in timeline_df.columns else None
    stations = timeline_df["station"].to_numpy() if "station" in timeline_df.columns else None
    station_metrics = _build_station_metrics(timeline_df)

    generator = EvaluationArtifactGenerator(mlflow_experiment=MlflowClient(), run_id=run_id)
    generator.generate_all(
        y_true=y_true,
        y_pred=y_pred,
        y_true_flat=timeline_df["y_true"].to_numpy(dtype=float),
        y_pred_flat=timeline_df["y_pred"].to_numpy(dtype=float),
        stations=stations,
        sample_stations=sample_stations if sample_stations is not None and len(sample_stations) == y_true.shape[0] else None,
        station_metrics=station_metrics if len(station_metrics) > 1 else None,
        datetimes=datetimes,
        artifact_context=artifact_context,
    )


def _resolve_holdout_dates(
    unique_dates: List[pd.Timestamp],
    cfg_full: DictConfig,
    test_ratio: float = 0.15,
    val_ratio: float = 0.15,
) -> tuple[List[pd.Timestamp], List[pd.Timestamp], List[pd.Timestamp]]:
    train_dates, val_dates, test_dates = processing.resolve_holdout_split_dates(
        unique_dates,
        split_cfg=cfg_full.training,
        default_val_ratio=val_ratio,
        default_test_ratio=test_ratio,
    )

    embargo_size = max(0, int(cfg_full.training.get("embargo_size", 0) or 0))
    if embargo_size > 0:
        if len(val_dates) <= embargo_size or len(test_dates) <= embargo_size:
            raise ValueError("Embargo muito grande para os splits de validacao/teste do baseline.")
        val_dates = val_dates[embargo_size:]
        test_dates = test_dates[embargo_size:]

    if processing.leakage_checks_enabled(cfg_full.training.get("leakage_checks", None)):
        processing.validate_temporal_split(
            train_dates,
            val_dates,
            test_dates=test_dates,
            embargo_hours=embargo_size,
        )

    return train_dates, val_dates, test_dates


@task(name="XGBoost Baseline")
def train_evaluate_xgboost_baseline_task(
        dataset_path: str,
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, float]:
    """
    Task de treinamento e avaliação do baseline XGBoost.
    Treina um único XGBoost multi-output para todos os horizontes selecionados.

    OTIMIZADO PARA GPU:
    - Usa DMatrix multi-output para evitar vantagem de modelos por horizonte
    - Batch predictions com um único Booster
    - Verbosity=0 para reduzir overhead de I/O
    - Evita predict desnecessário ao salvar modelos
    """
    logger = get_run_logger()
    validate_concrete_config(cfg_full)
    run_tag = cfg_full.get("run_name_tag", "xgboost_baseline")
    out_seq_len = cfg_full.experiment.out_seq_len
    baseline_cfg = _get_baseline_cfg(cfg_full)
    horizon_indices = _resolve_horizon_indices(out_seq_len, baseline_cfg)
    horizon_labels = [h + 1 for h in horizon_indices]
    multi_strategy = _resolve_xgb_multi_strategy(baseline_cfg)
    log_models = bool(baseline_cfg.get("log_models", True))
    append_known_future_inputs = bool(baseline_cfg.get("append_known_future_inputs", False))
    known_future_mode = str(baseline_cfg.get("known_future_mode", "strict_causal") or "strict_causal")
    dataset_cfg = cfg_full.get("dataset", {})
    model_cfg = cfg_full.get("model", {})
    train_window_stride_cfg = baseline_cfg.get("train_window_stride", None)
    if train_window_stride_cfg is None:
        train_window_stride_cfg = dataset_cfg.get("train_window_stride", 1) if dataset_cfg else 1
    eval_window_stride_cfg = baseline_cfg.get("eval_window_stride", None)
    if eval_window_stride_cfg is None:
        eval_window_stride_cfg = dataset_cfg.get("eval_window_stride", 1) if dataset_cfg else 1
    train_window_stride = int(train_window_stride_cfg or 1)
    eval_window_stride = int(eval_window_stride_cfg or 1)
    include_historical_target = bool(baseline_cfg.get("include_historical_target", True))
    include_station_features = bool(model_cfg.get("include_station_features", True)) if model_cfg else True
    known_future_allowlist_prefixes = baseline_cfg.get(
        "known_future_allowlist_prefixes",
        model_cfg.get("known_future_allowlist_prefixes", model_cfg.get("decoder_exog_allowlist_prefixes", None))
        if model_cfg else None,
    )
    known_future_allowlist_exact = baseline_cfg.get(
        "known_future_allowlist_exact",
        model_cfg.get("known_future_allowlist_exact", model_cfg.get("decoder_exog_allowlist_exact", None))
        if model_cfg else None,
    )
    known_future_exclude_prefixes = baseline_cfg.get(
        "known_future_exclude_prefixes",
        model_cfg.get("known_future_exclude_prefixes", model_cfg.get("decoder_exog_exclude_prefixes", None))
        if model_cfg else None,
    )

    logger.info("=" * 50)
    logger.info("🌲 BASELINE XGBOOST MULTI-OUTPUT (GPU-OPTIMIZED)")
    logger.info("=" * 50)
    logger.info(f"📋 Run: {run_tag}")
    logger.info(f"📊 Configuração:")
    logger.info(f"   - Horizontes de previsão: {horizon_labels}")
    logger.info(f"   - Estratégia multi-output: {multi_strategy}")
    logger.info(f"   - Janela de entrada: {cfg_full.experiment.in_seq_len}h")
    logger.info(f"   - Target: {cfg_full.data_source.target_col}")
    logger.info(f"   - Stride treino: {train_window_stride}")
    logger.info(f"   - Stride validacao/teste: {eval_window_stride}")
    logger.info(f"   - Target historico no encoder: {include_historical_target}")
    logger.info(f"   - Features de estacao: {include_station_features}")
    logger.info("-" * 50)

    # Garante contexto do pai antes de criar o filho aninhado
    with mlflow.start_run(run_id=mlflow_parent_run_id):
        with mlflow.start_run(nested=True) as run:
            mlflow.set_tag("mlflow.runName", f"XGBoost_Baseline_{run_tag}")
            mlflow.set_tag("model_type", "xgboost_baseline")
            mlflow.set_tag("parent_run_tag", run_tag)
            for tag_key, tag_value in config_contract_tags(cfg_full).items():
                mlflow.set_tag(tag_key, tag_value)

            xgb_device = _resolve_xgb_runtime_device(baseline_cfg)
            xgb_use_gpu = xgb_device == "cuda"
            if xgb_use_gpu:
                logger.info("🚀 XGBoost rodará em CUDA")
            else:
                logger.info("🧠 CUDA indisponível ou desativada: XGBoost rodará em CPU")

            xgb_params = {
                "n_estimators": baseline_cfg.get("n_estimators", 500),
                "learning_rate": baseline_cfg.get("learning_rate", 0.05),
                "max_bin": baseline_cfg.get("max_bin", 256),
                "max_depth": baseline_cfg.get("max_depth", 5),
                "subsample": baseline_cfg.get("subsample", 0.8),
                "colsample_bytree": baseline_cfg.get("colsample_bytree", 0.8),
                "early_stopping_rounds": baseline_cfg.get("early_stopping_rounds", 20),
                "max_cached_hist_node": baseline_cfg.get("max_cached_hist_node", None),
                "multi_strategy": multi_strategy,
                "tree_method": "hist",
                "device": xgb_device,
                "verbosity": 0,  # Reduz overhead de logging
            }

            mlflow.log_params({f"xgb_{k}": v for k, v in xgb_params.items()})
            mlflow.log_param("xgb_use_gpu", xgb_use_gpu)
            mlflow.log_param("xgb_device", xgb_device)
            mlflow.log_param("xgb_horizons", horizon_labels)
            mlflow.log_param("xgb_target_contract", "complete_rows_all_selected_horizons")
            mlflow.log_param("xgb_log_models", log_models)
            mlflow.log_param("xgb_append_known_future_inputs", append_known_future_inputs)
            mlflow.log_param("xgb_known_future_mode", known_future_mode)
            mlflow.log_param("xgb_train_window_stride", train_window_stride)
            mlflow.log_param("xgb_eval_window_stride", eval_window_stride)
            mlflow.log_param("xgb_include_historical_target", include_historical_target)
            mlflow.log_param("xgb_include_station_features", include_station_features)
            mlflow.log_param(
                "xgb_known_future_allowlist_prefixes",
                json.dumps(known_future_allowlist_prefixes, ensure_ascii=False, default=str),
            )
            mlflow.log_param(
                "xgb_known_future_allowlist_exact",
                json.dumps(known_future_allowlist_exact, ensure_ascii=False, default=str),
            )
            mlflow.log_param(
                "xgb_known_future_exclude_prefixes",
                json.dumps(known_future_exclude_prefixes, ensure_ascii=False, default=str),
            )

            df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
            unique_dates = sorted(df_full["Data e Hora"].unique())
            train_dates, val_dates, test_dates = _resolve_holdout_dates(unique_dates, cfg_full)

            df_train = df_full[df_full["Data e Hora"].isin(train_dates)]
            df_val = df_full[df_full["Data e Hora"].isin(val_dates)]
            df_test = df_full[df_full["Data e Hora"].isin(test_dates)]

            target_col = cfg_full.data_source.target_col
            in_seq_len = cfg_full.experiment.in_seq_len

            X_train, y_train, train_metadata = create_xgboost_features(
                df_train,
                target_col,
                in_seq_len,
                out_seq_len,
                return_metadata=True,
                append_known_future_inputs=append_known_future_inputs,
                known_future_mode=known_future_mode,
                known_future_allowlist_prefixes=known_future_allowlist_prefixes,
                known_future_allowlist_exact=known_future_allowlist_exact,
                known_future_exclude_prefixes=known_future_exclude_prefixes,
                window_stride=train_window_stride,
                include_historical_target=include_historical_target,
                include_station_features=include_station_features,
            )
            X_val, y_val, val_metadata = create_xgboost_features(
                df_val,
                target_col,
                in_seq_len,
                out_seq_len,
                return_metadata=True,
                append_known_future_inputs=append_known_future_inputs,
                known_future_mode=known_future_mode,
                known_future_allowlist_prefixes=known_future_allowlist_prefixes,
                known_future_allowlist_exact=known_future_allowlist_exact,
                known_future_exclude_prefixes=known_future_exclude_prefixes,
                window_stride=eval_window_stride,
                include_historical_target=include_historical_target,
                include_station_features=include_station_features,
            )
            X_test, y_test, test_metadata = create_xgboost_features(
                df_test,
                target_col,
                in_seq_len,
                out_seq_len,
                return_metadata=True,
                append_known_future_inputs=append_known_future_inputs,
                known_future_mode=known_future_mode,
                known_future_allowlist_prefixes=known_future_allowlist_prefixes,
                known_future_allowlist_exact=known_future_allowlist_exact,
                known_future_exclude_prefixes=known_future_exclude_prefixes,
                window_stride=eval_window_stride,
                include_historical_target=include_historical_target,
                include_station_features=include_station_features,
            )

            logger.info(f"📊 Dados preparados:")
            logger.info(f"   - X_train: {X_train.shape}")
            logger.info(f"   - X_val: {X_val.shape}")
            logger.info(f"   - X_test: {X_test.shape}")
            logger.info(f"   - Datas de treino: {len(train_dates)}")
            logger.info(f"   - Datas de validação: {len(val_dates)}")
            logger.info(f"   - Datas de teste: {len(test_dates)}")

            if X_train.shape[0] == 0 or X_val.shape[0] == 0 or X_test.shape[0] == 0:
                logger.error("❌ Não foi possível criar janelas de treino/val/teste para o XGBoost.")
                return {}

            logger.info("-" * 50)
            logger.info(
                f"🔄 Treinando 1 modelo XGBoost multi-output para {len(horizon_indices)} horizontes..."
            )

            n_jobs = _resolve_xgb_n_jobs(baseline_cfg)

            native_params = {
                "objective": "reg:squarederror",
                "tree_method": "hist",
                "multi_strategy": multi_strategy,
                "max_bin": xgb_params["max_bin"],
                "max_depth": xgb_params["max_depth"],
                "learning_rate": xgb_params["learning_rate"],
                "subsample": xgb_params["subsample"],
                "colsample_bytree": xgb_params["colsample_bytree"],
                "verbosity": 0,
                "seed": cfg_full.seed,
            }
            if xgb_params["max_cached_hist_node"] is not None:
                native_params["max_cached_hist_node"] = int(xgb_params["max_cached_hist_node"])
            if xgb_use_gpu:
                native_params["device"] = "cuda"
            else:
                native_params["nthread"] = int(n_jobs)

            train_mask = np.asarray(train_metadata["target_observed_mask"], dtype=bool)
            val_mask = np.asarray(val_metadata["target_observed_mask"], dtype=bool)
            test_mask = np.asarray(test_metadata["target_observed_mask"], dtype=bool)

            y_train_subset = y_train[:, horizon_indices]
            y_val_subset = y_val[:, horizon_indices]
            train_selector = _complete_horizon_selector(train_mask, horizon_indices)
            val_selector = _complete_horizon_selector(val_mask, horizon_indices)
            if not np.any(train_selector):
                logger.error(
                    "❌ Nenhuma janela de treino tem todos os horizontes selecionados observados "
                    "para o XGBoost multi-output."
                )
                return {}
            if not np.any(val_selector):
                logger.warning(
                    "⚠️ Nenhuma janela de validação tem todos os horizontes selecionados observados; "
                    "usando treino como conjunto de early stopping."
                )
                X_val_selected = X_train[train_selector]
                y_val_selected = y_train_subset[train_selector]
            else:
                X_val_selected = X_val[val_selector]
                y_val_selected = y_val_subset[val_selector]

            X_train_selected = X_train[train_selector]
            y_train_selected = y_train_subset[train_selector]
            mlflow.log_param("xgb_complete_horizon_train_rows", int(train_selector.sum()))
            mlflow.log_param("xgb_complete_horizon_val_rows", int(val_selector.sum()))
            mlflow.log_param("xgb_selected_horizon_count", len(horizon_indices))
            logger.info(f"   - Linhas treino com alvo completo: {int(train_selector.sum())}")
            logger.info(f"   - Linhas validação com alvo completo: {int(val_selector.sum())}")

            actual_xgb_device = xgb_device
            fallback_to_cpu = False
            dtrain = None
            dval = None
            matrix_type = "QuantileDMatrix" if xgb_use_gpu and hasattr(xgb, "QuantileDMatrix") else "DMatrix"
            mlflow.log_param("xgb_matrix_type_requested", matrix_type)
            if xgb_use_gpu and torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()
                logger.info("   ✓ Cache CUDA liberado antes de construir QuantileDMatrix.")
            try:
                logger.info(f"   - Matriz XGBoost solicitada: {matrix_type}")
                dtrain = _xgb_matrix(
                    X_train_selected,
                    label=y_train_selected,
                    use_gpu=xgb_use_gpu,
                    max_bin=int(xgb_params["max_bin"]),
                )
                dval = _xgb_matrix(
                    X_val_selected,
                    label=y_val_selected,
                    use_gpu=xgb_use_gpu,
                    max_bin=int(xgb_params["max_bin"]),
                    ref=dtrain if xgb_use_gpu else None,
                )
                evals = [(dtrain, "train"), (dval, "eval")]
                bst = xgb.train(
                    native_params,
                    dtrain,
                    num_boost_round=xgb_params["n_estimators"],
                    evals=evals,
                    early_stopping_rounds=xgb_params["early_stopping_rounds"],
                    verbose_eval=False,
                )
            except xgb.core.XGBoostError as exc:
                is_cuda_oom = xgb_use_gpu and _is_xgb_cuda_oom(exc)
                if not is_cuda_oom:
                    raise

                logger.warning(
                    "⚠️ XGBoost multi-output excedeu a memória da GPU; "
                    "retentando o mesmo treino em CPU."
                )
                fallback_to_cpu = True
                actual_xgb_device = "cpu"
                dtrain = None
                dval = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

                cpu_params = dict(native_params)
                cpu_params.pop("device", None)
                cpu_params["nthread"] = int(n_jobs)
                logger.info("   - Recriando matrizes XGBoost em CPU com DMatrix.")
                dtrain = xgb.DMatrix(X_train_selected, label=y_train_selected)
                dval = xgb.DMatrix(X_val_selected, label=y_val_selected)
                evals = [(dtrain, "train"), (dval, "eval")]
                bst = xgb.train(
                    cpu_params,
                    dtrain,
                    num_boost_round=xgb_params["n_estimators"],
                    evals=evals,
                    early_stopping_rounds=xgb_params["early_stopping_rounds"],
                    verbose_eval=False,
                )
            mlflow.log_param("xgb_actual_device", actual_xgb_device)
            mlflow.log_param("xgb_fallback_to_cpu", fallback_to_cpu)
            mlflow.log_param(
                "xgb_matrix_type_actual",
                "QuantileDMatrix" if actual_xgb_device == "cuda" and hasattr(xgb, "QuantileDMatrix") else "DMatrix",
            )

            logger.info("-" * 50)
            logger.info(f"✅ Modelo XGBoost multi-output treinado! (rounds: {bst.best_iteration})")

            eval_use_gpu = actual_xgb_device == "cuda"
            logger.info("🚀 Gerando predições de validação para rastreabilidade...")
            y_pred_val = _predict_xgboost_split(
                bst,
                X_val,
                horizon_count=len(horizon_indices),
                use_gpu=eval_use_gpu,
                max_bin=int(xgb_params["max_bin"]),
                ref=dtrain,
                split_name="val",
            )
            val_eval = _evaluate_xgboost_split_predictions(
                split_name="val",
                y=y_val,
                y_pred=y_pred_val,
                metadata=val_metadata,
                target_mask=val_mask,
                horizon_indices=horizon_indices,
                horizon_labels=horizon_labels,
                logger=logger,
            )

            logger.info("🚀 Gerando predições de teste...")
            y_pred_test = _predict_xgboost_split(
                bst,
                X_test,
                horizon_count=len(horizon_indices),
                use_gpu=eval_use_gpu,
                max_bin=int(xgb_params["max_bin"]),
                ref=dtrain,
                split_name="test",
            )
            test_eval = _evaluate_xgboost_split_predictions(
                split_name="test",
                y=y_test,
                y_pred=y_pred_test,
                metadata=test_metadata,
                target_mask=test_mask,
                horizon_indices=horizon_indices,
                horizon_labels=horizon_labels,
                logger=logger,
            )

            if not test_eval.get("valid", False):
                logger.error("❌ Nenhuma observação válida restou para avaliar o baseline XGBoost.")
                return {}

            metrics = {}
            if val_eval.get("valid", False):
                metrics.update(val_eval["metrics"])
                _log_xgboost_split_metrics(val_eval, metric_prefix="val")
            else:
                logger.warning(
                    "⚠️ Nenhuma observação válida restou para logar métricas de validação do XGBoost."
                )
            metrics.update(test_eval["metrics"])
            _log_xgboost_split_metrics(test_eval, metric_prefix="test", log_legacy_test_aliases=True)

            if log_models:
                logger.info("💾 Salvando modelo multi-output no MLflow...")

                sample_input = X_test[:3, :]
                from mlflow.models.signature import ModelSignature
                from mlflow.types.schema import Schema, TensorSpec

                input_schema = Schema([TensorSpec(np.dtype("float32"), (-1, X_train.shape[1]))])
                output_schema = Schema([TensorSpec(np.dtype("float32"), (-1, len(horizon_indices)))])
                signature = ModelSignature(inputs=input_schema, outputs=output_schema)

                mlflow.xgboost.log_model(
                    bst,
                    "xgboost_multi_output_tree",
                    signature=signature,
                    input_example=sample_input,
                )
                logger.info("   ✓ Modelo salvo: xgboost_multi_output_tree")
            else:
                logger.info("⏭️ Pulando log do modelo XGBoost no MLflow para reduzir overhead de file-store.")

            if val_eval.get("valid", False):
                _save_xgboost_split_artifacts(val_eval, metric_prefix="val")
                _generate_baseline_visualizations(
                    run_id=run.info.run_id,
                    y_true=val_eval["y_true_for_artifacts"],
                    y_pred=val_eval["y_pred"],
                    timeline_df=val_eval["timeline_df"],
                    sample_stations=val_eval["sample_stations"],
                    artifact_context="validation",
                )
            _save_xgboost_split_artifacts(
                test_eval,
                metric_prefix="test",
                log_legacy_baseline_horizon=True,
            )
            _generate_baseline_visualizations(
                run_id=run.info.run_id,
                y_true=test_eval["y_true_for_artifacts"],
                y_pred=test_eval["y_pred"],
                timeline_df=test_eval["timeline_df"],
                sample_stations=test_eval["sample_stations"],
                artifact_context="test",
            )

            horizon_metrics = test_eval["horizon_metrics"]
            overall = test_eval["overall_metrics"]
            timeline = test_eval["timeline_metrics"]
            mae_overall = overall["mae"]
            rmse_overall = overall["rmse"]
            mape_overall = overall["mape"]
            r2_overall = overall["r2"]
            mbe_overall = overall["mbe"]
            timeline_mae = timeline["mae"]
            timeline_mape = timeline["mape"]

            logger.info("=" * 50)
            logger.info("✅ BASELINE XGBOOST CONCLUÍDO")
            logger.info("=" * 50)
            logger.info("📈 Métricas Gerais:")
            logger.info(f"   - MAE: {mae_overall:.4f}")
            logger.info(f"   - RMSE: {rmse_overall:.4f}")
            logger.info(f"   - MAPE: {mape_overall:.2f}%")
            logger.info(f"   - R²: {r2_overall:.4f}")
            logger.info(f"   - MBE: {mbe_overall:.4f}")
            logger.info(f"   - Timeline MAE: {timeline_mae:.4f}")

            # Criar artefato Prefect
            baseline_md = f"""
## 🌲 Resultado do Baseline XGBoost

### Configuração
| Parâmetro | Valor |
|-----------|-------|
| Horizontes | `{horizon_labels}` |
| Estratégia multi-output | `{multi_strategy}` |
| Contrato de alvo no treino | `linhas completas em todos os horizontes selecionados` |
| Linhas treino com alvo completo | `{int(train_selector.sum())}` |
| Linhas validação com alvo completo | `{int(val_selector.sum())}` |
| Janela Entrada | `{in_seq_len}h` |
| n_estimators | `{xgb_params['n_estimators']}` |
| learning_rate | `{xgb_params['learning_rate']}` |
| max_bin | `{xgb_params['max_bin']}` |
| max_depth | `{xgb_params['max_depth']}` |
| max_cached_hist_node | `{xgb_params['max_cached_hist_node']}` |

### Métricas por Horizonte
| Horizonte | MAE | MAPE |
|-----------|-----|------|
"""
            for hm in horizon_metrics:
                baseline_md += f"| t+{hm['horizon']} | `{hm['mae']:.4f}` | `{hm['mape']:.2f}%` |\n"

            baseline_md += f"""
### Métricas Gerais
| Métrica | Valor |
|---------|-------|
| MAE | `{mae_overall:.4f}` |
| RMSE | `{rmse_overall:.4f}` |
| MAPE | `{mape_overall:.2f}%` |
| R² | `{r2_overall:.4f}` |
| MBE | `{mbe_overall:.4f}` |
| Timeline MAE | `{timeline_mae:.4f}` |
| Timeline MAPE | `{timeline_mape:.2f}%` |
"""
            if val_eval.get("valid", False):
                val_overall = val_eval["overall_metrics"]
                val_timeline = val_eval["timeline_metrics"]
                baseline_md += f"""
### Métricas de Validação
| Métrica | Valor |
|---------|-------|
| MAE | `{val_overall['mae']:.4f}` |
| RMSE | `{val_overall['rmse']:.4f}` |
| MAPE | `{val_overall['mape']:.2f}%` |
| R² | `{val_overall['r2']:.4f}` |
| MBE | `{val_overall['mbe']:.4f}` |
| Timeline MAE | `{val_timeline['mae']:.4f}` |
"""

            create_markdown_artifact_on_root_flow(
                key=f"baseline-xgboost-{run_tag.replace('_', '-').lower()}",
                markdown=baseline_md,
                description=f"Resultado do baseline XGBoost: {run_tag}"
            )

            return metrics
