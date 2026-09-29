from __future__ import annotations

import json
import os
import shutil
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
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.legacy.analysis.run_sapo_clean_pm10_hpo_all_models import (  # noqa: E402
    CONFIG_NAME,
    CONFIGS_DIR,
    PM10_DECODER_EXACT,
    SEQ2SEQ_STACK,
    _prepare_clean_pm10_dataset,
)
from scripts.run_quick_experiment import prepare_dataset_simple  # noqa: E402
from src.training.trainer import run_final_model_training  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_amplitude_behavior_ablation_20260509"
EXPERIMENT_NAME = "Seq2Seq_Amplitude_Behavior_Ablation_2026_05_09"
REFERENCE_SUMMARY = (
    PROJECT_ROOT
    / "runtime"
    / "reports"
    / "sapo_clean_pm10_hpo_all_models_20260509"
    / "sapo_clean_pm10_hpo_vs_reference.csv"
)
REFERENCE_SEQ2SEQ_RUN_ID = "166e7cd1d95e4503bbf2cf44182174f2"

FINAL_MAX_EPOCHS = int(os.environ.get("FINAL_MAX_EPOCHS", "36") or 36)

BEST_SEQ2SEQ_PARAMS: dict[str, Any] = {
    "dropout": 0.2,
    "hidden_dim_decoder": 96,
    "hidden_dim_encoder": 96,
    "horizon_embedding_dim": 8,
    "input_attention_hidden_dim": 128,
    "loss_huber_delta": 1.0,
    "lr": 0.005,
    "num_layers": 1,
    "weight_decay": 0.000005,
}

BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "optimization.max_epochs=0",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    f"training.max_epochs_final={FINAL_MAX_EPOCHS}",
    "training.patience_final=8",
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
    "model.compile_model=false",
    "data_source.disable_cache=false",
    "ignore_imputed_target_for_loss=true",
    "ignore_imputed_target_for_metrics=true",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

COMMON_SEQ2SEQ_CONTRACT = [
    *SEQ2SEQ_STACK,
    "model.decoder_exog_allowlist_prefixes=[sin_,cos_]",
    "model.decoder_exog_allowlist_exact=[PM10_proxy_exante,PM10_trend_exante]",
    "model.aux_event.loss_weight=0.0",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "monitor_selection_only",
        "description": "Mesma arquitetura e loss Huber do HPO, mas seleciona checkpoint por val/selection_score.",
        "overrides": [
            "training.monitor_metric_final=val/selection_score",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "weighted_l1_light",
        "description": "Troca Huber por L1 ponderada leve para moderado/alto e subestimacao em pico.",
        "overrides": [
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.moderate_weight=1.20",
            "model.loss_config.high_weight=1.80",
            "model.loss_config.high_underestimate_factor=1.50",
            "training.monitor_metric_final=val/mae",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "weighted_l1_tiny",
        "description": "L1 ponderada bem leve para testar se o ganho de amplitude sobrevive com menor custo em MAE.",
        "overrides": [
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.moderate_weight=1.10",
            "model.loss_config.high_weight=1.40",
            "model.loss_config.high_underestimate_factor=1.25",
            "training.monitor_metric_final=val/mae",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "weighted_l1_medium",
        "description": "L1 ponderada intermediaria entre tiny e light.",
        "overrides": [
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.moderate_weight=1.15",
            "model.loss_config.high_weight=1.60",
            "model.loss_config.high_underestimate_factor=1.35",
            "training.monitor_metric_final=val/mae",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "weighted_l1_light_selection",
        "description": "Mesmo weighted_l1_light, mas selecionando checkpoint por selection_score.",
        "overrides": [
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.moderate_weight=1.20",
            "model.loss_config.high_weight=1.80",
            "model.loss_config.high_underestimate_factor=1.50",
            "training.monitor_metric_final=val/selection_score",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "regime_huber_light",
        "description": "Huber por regime com pesos modestos, buscando reduzir subestimacao sem explodir MAE.",
        "overrides": [
            "model.loss_config.type=regime_asymmetric_huber",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.moderate_weight=1.30",
            "model.loss_config.high_weight=2.25",
            "model.loss_config.high_underestimate_factor=1.80",
            "model.loss_config.huber_delta=1.0",
            "model.loss_config.future_severity_boost=0.30",
            "model.loss_config.future_severity_start=25.0",
            "model.loss_config.future_severity_end=35.0",
            "model.loss_config.future_severity_power=1.0",
            "training.monitor_metric_final=val/selection_score",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "regime_huber_sampler",
        "description": "Regime Huber + sampler balanceado por severidade futura para dar mais updates a janelas de evento.",
        "overrides": [
            "model.loss_config.type=regime_asymmetric_huber",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.moderate_weight=1.35",
            "model.loss_config.high_weight=2.75",
            "model.loss_config.high_underestimate_factor=2.25",
            "model.loss_config.huber_delta=1.0",
            "model.loss_config.future_severity_boost=0.75",
            "model.loss_config.future_severity_start=25.0",
            "model.loss_config.future_severity_end=35.0",
            "model.loss_config.future_severity_power=1.0",
            "training.sampler.mode=station_future_regime_balanced",
            "+training.sampler.severity_thresholds=[12.0,25.0,35.0]",
            "training.monitor_metric_final=val/selection_score",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "quantile60",
        "description": "Pinball loss q=0.60 para testar se prever acima da mediana reduz a suavizacao de picos.",
        "overrides": [
            "model.loss_config.type=quantile",
            "model.loss_config.quantile=0.60",
            "training.monitor_metric_final=val/mae",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "adaptive_focal_light",
        "description": "Loss assimetrica focal leve, pressionando exemplos dificeis e alvos altos.",
        "overrides": [
            "model.loss_config.type=adaptive_asymmetric",
            "+model.loss_config.underestimate_weight=2.0",
            "+model.loss_config.overestimate_weight=1.0",
            "+model.loss_config.gamma=0.75",
            "+model.loss_config.high_pollution_weight=1.50",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.huber_delta=1.0",
            "training.monitor_metric_final=val/selection_score",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "aux_event_light",
        "description": "Mantem Huber, mas adiciona cabeca auxiliar para o encoder detectar eventos futuros >=25/35.",
        "overrides": [
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.loss_weight=0.05",
            "model.aux_event.pos_weights=[2.0,5.0]",
            "model.aux_event.hidden_dim=64",
            "model.aux_event.dropout=0.10",
            "training.monitor_metric_final=val/selection_score",
            "training.monitor_mode_final=min",
        ],
    },
]


def _compose_cfg(run_name: str, overrides: list[str]):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(
            config_name=CONFIG_NAME,
            overrides=[*BASE_OVERRIDES, *COMMON_SEQ2SEQ_CONTRACT, *overrides],
        )

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = run_name
    cfg.model.decoder_exog_allowlist_exact = list(PM10_DECODER_EXACT)
    cfg.model.decoder_exog_allowlist_prefixes = ["sin_", "cos_"]
    OmegaConf.set_struct(cfg, True)
    return cfg


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def _artifact_outputs_dir(client: MlflowClient, run_id: str, artifact_path: str, dst_dir: Path) -> Path:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    return Path(client.download_artifacts(run_id, artifact_path, str(dst_dir)))


def _prediction_file(artifact_dir: Path, suffix: str) -> Path:
    candidates = sorted(artifact_dir.glob(f"*_{suffix}.csv"))
    if not candidates:
        raise FileNotFoundError(f"missing *_{suffix}.csv under {artifact_dir}")
    return candidates[0]


def _load_predictions(artifact_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    window = pd.read_csv(_prediction_file(artifact_dir, "predictions_window_level"))
    window = window.dropna(subset=["y_true", "y_pred"]).copy()
    timeline_files = sorted(artifact_dir.glob("*_predictions_timeline.csv"))
    timeline = None
    if timeline_files:
        timeline = pd.read_csv(timeline_files[0]).dropna(subset=["y_true", "y_pred"]).copy()
    return window, timeline


def _safe_mean(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.mean(values))


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-8)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)


def _metric_block(
    window: pd.DataFrame,
    timeline: pd.DataFrame | None = None,
    *,
    pred_col: str = "y_pred",
) -> dict[str, Any]:
    y_true = window["y_true"].to_numpy(dtype=float)
    y_pred = window[pred_col].to_numpy(dtype=float)
    err = y_pred - y_true
    abs_err = np.abs(err)
    low_mask = y_true <= 15.0
    moderate_mask = (y_true > 15.0) & (y_true <= 35.0)
    peak35_mask = y_true > 35.0
    peak50_mask = y_true > 50.0
    true_std = float(np.std(y_true))
    pred_std = float(np.std(y_pred))
    true_diff_std = float(np.std(np.diff(y_true))) if len(y_true) > 1 else float("nan")
    pred_diff_std = float(np.std(np.diff(y_pred))) if len(y_pred) > 1 else float("nan")

    block: dict[str, Any] = {
        "test/overall_mae": float(abs_err.mean()),
        "test/overall_rmse": float(np.sqrt(np.mean(err * err))),
        "test/overall_mape": _mape(y_true, y_pred),
        "test/overall_r2": float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else None,
        "test/overall_mbe": float(err.mean()),
        "test_wape": float(abs_err.sum() / max(np.abs(y_true).sum(), 1e-8) * 100.0),
        "test_smape": _smape(y_true, y_pred),
        "low_mae": _safe_mean(abs_err[low_mask]),
        "low_mbe": _safe_mean(err[low_mask]),
        "moderate_mae": _safe_mean(abs_err[moderate_mask]),
        "moderate_mbe": _safe_mean(err[moderate_mask]),
        "peak35_count": int(peak35_mask.sum()),
        "peak35_mae_recomputed": _safe_mean(abs_err[peak35_mask]),
        "peak35_mbe_recomputed": _safe_mean(err[peak35_mask]),
        "peak35_true_mean": _safe_mean(y_true[peak35_mask]),
        "peak35_pred_mean": _safe_mean(y_pred[peak35_mask]),
        "peak35_underprediction_rate": _safe_mean((err[peak35_mask] < 0.0).astype(float)),
        "peak50_count": int(peak50_mask.sum()),
        "peak50_mae_recomputed": _safe_mean(abs_err[peak50_mask]),
        "peak50_mbe_recomputed": _safe_mean(err[peak50_mask]),
        "under_rate": float(np.mean(err < 0.0)),
        "pred_std": pred_std,
        "true_std": true_std,
        "std_ratio": pred_std / true_std if true_std > 0 else None,
        "diff_std_ratio": pred_diff_std / true_diff_std if true_diff_std > 0 else None,
        "pred_p95": float(np.percentile(y_pred, 95)),
        "true_p95": float(np.percentile(y_true, 95)),
        "pred_p99": float(np.percentile(y_pred, 99)),
        "true_p99": float(np.percentile(y_true, 99)),
    }

    if "horizon_step" in window.columns:
        for horizon in (1, 6, 12, 24):
            mask = window["horizon_step"].astype(int).to_numpy() == horizon
            block[f"test/horizon_{horizon}_mae"] = _safe_mean(abs_err[mask])

    if timeline is not None and not timeline.empty:
        y_true_t = timeline["y_true"].to_numpy(dtype=float)
        y_pred_t = timeline[pred_col].to_numpy(dtype=float)
        err_t = y_pred_t - y_true_t
        true_std_t = float(np.std(y_true_t))
        pred_std_t = float(np.std(y_pred_t))
        true_diff_std_t = float(np.std(np.diff(y_true_t))) if len(y_true_t) > 1 else float("nan")
        pred_diff_std_t = float(np.std(np.diff(y_pred_t))) if len(y_pred_t) > 1 else float("nan")
        block.update(
            {
                "test/timeline_overall_mae": float(np.abs(err_t).mean()),
                "timeline_std_ratio": pred_std_t / true_std_t if true_std_t > 0 else None,
                "timeline_diff_std_ratio": pred_diff_std_t / true_diff_std_t if true_diff_std_t > 0 else None,
                "timeline_pred_p95": float(np.percentile(y_pred_t, 95)),
                "timeline_true_p95": float(np.percentile(y_true_t, 95)),
                "timeline_pred_p99": float(np.percentile(y_pred_t, 99)),
                "timeline_true_p99": float(np.percentile(y_true_t, 99)),
            }
        )

    peak_mae = block["peak35_mae_recomputed"]
    peak_mbe = block["peak35_mbe_recomputed"]
    if peak_mae is not None and peak_mbe is not None:
        block["test/selection_score_recomputed"] = (
            0.4 * block["test/overall_mae"] + 0.4 * float(peak_mae) + 0.2 * abs(float(peak_mbe))
        )
    else:
        block["test/selection_score_recomputed"] = None
    return block


def _copy_pred_column(df: pd.DataFrame, values: np.ndarray, pred_col: str) -> pd.DataFrame:
    out = df.copy()
    out[pred_col] = np.clip(values.astype(float), 0.0, None)
    return out


def _fit_peak_boost(
    val_window: pd.DataFrame,
    *,
    mae_cap_ratio: float = 1.02,
) -> dict[str, Any]:
    raw = _metric_block(val_window, pred_col="y_pred")
    raw_mae = float(raw["test/overall_mae"])
    preds = val_window["y_pred"].to_numpy(dtype=float)
    best: dict[str, Any] | None = None
    quantiles = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90]
    alphas = np.linspace(0.0, 1.25, 51)
    for quantile in quantiles:
        threshold = float(np.quantile(preds, quantile))
        excess = np.maximum(0.0, preds - threshold)
        for alpha in alphas:
            candidate = _copy_pred_column(val_window, preds + float(alpha) * excess, "calibrated")
            metrics = _metric_block(candidate, pred_col="calibrated")
            if float(metrics["test/overall_mae"]) > raw_mae * mae_cap_ratio:
                continue
            peak_mae = metrics["peak35_mae_recomputed"]
            peak_mbe = metrics["peak35_mbe_recomputed"]
            if peak_mae is None or peak_mbe is None:
                continue
            score = (
                0.45 * float(metrics["test/overall_mae"])
                + 0.35 * float(peak_mae)
                + 0.20 * abs(float(peak_mbe))
            )
            if best is None or score < best["score"]:
                best = {
                    "score": score,
                    "quantile": quantile,
                    "threshold": threshold,
                    "alpha": float(alpha),
                    "val_metrics": metrics,
                }
    if best is None:
        best = {
            "score": float("inf"),
            "quantile": 1.0,
            "threshold": float(np.max(preds)),
            "alpha": 0.0,
            "val_metrics": raw,
        }
    return best


def _apply_peak_boost(df: pd.DataFrame, threshold: float, alpha: float, pred_col: str) -> pd.DataFrame:
    preds = df["y_pred"].to_numpy(dtype=float)
    boosted = preds + float(alpha) * np.maximum(0.0, preds - float(threshold))
    return _copy_pred_column(df, boosted, pred_col)


def _posthoc_rows(
    *,
    base_name: str,
    run_id: str,
    val_dir: Path,
    test_dir: Path,
) -> list[dict[str, Any]]:
    val_window, _ = _load_predictions(val_dir)
    test_window, test_timeline = _load_predictions(test_dir)
    rows: list[dict[str, Any]] = []

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0)
    iso.fit(val_window["y_pred"].to_numpy(dtype=float), val_window["y_true"].to_numpy(dtype=float))
    test_iso = _copy_pred_column(
        test_window,
        iso.predict(test_window["y_pred"].to_numpy(dtype=float)),
        "calibrated",
    )
    timeline_iso = None
    if test_timeline is not None:
        timeline_iso = _copy_pred_column(
            test_timeline,
            iso.predict(test_timeline["y_pred"].to_numpy(dtype=float)),
            "calibrated",
        )
    rows.append(
        {
            "name": f"{base_name}__posthoc_isotonic",
            "base_name": base_name,
            "run_id": run_id,
            "kind": "posthoc",
            "posthoc_method": "isotonic_on_validation",
            **_metric_block(test_iso, timeline_iso, pred_col="calibrated"),
        }
    )

    boost = _fit_peak_boost(val_window, mae_cap_ratio=1.02)
    test_boost = _apply_peak_boost(test_window, boost["threshold"], boost["alpha"], "calibrated")
    timeline_boost = None
    if test_timeline is not None:
        timeline_boost = _apply_peak_boost(test_timeline, boost["threshold"], boost["alpha"], "calibrated")
    rows.append(
        {
            "name": f"{base_name}__posthoc_peak_boost_cap102",
            "base_name": base_name,
            "run_id": run_id,
            "kind": "posthoc",
            "posthoc_method": "validation_tuned_peak_boost_mae_cap_1.02",
            "posthoc_threshold_quantile": boost["quantile"],
            "posthoc_threshold": boost["threshold"],
            "posthoc_alpha": boost["alpha"],
            **_metric_block(test_boost, timeline_boost, pred_col="calibrated"),
        }
    )
    return rows


def _download_run_outputs(client: MlflowClient, run_id: str, run_name: str) -> tuple[Path, Path]:
    cache_dir = OUTPUT_DIR / "artifacts" / run_name
    val_dir = _artifact_outputs_dir(client, run_id, "validation_outputs", cache_dir / "validation")
    test_dir = _artifact_outputs_dir(client, run_id, "test_outputs", cache_dir / "test")
    return val_dir, test_dir


def _best_checkpoint_epoch(run_id: str) -> int | None:
    ckpt_path = PROJECT_ROOT / "runtime" / "training" / EXPERIMENT_NAME / run_id / "checkpoints" / "best_model.ckpt"
    if not ckpt_path.exists():
        return None
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch")
    return int(epoch) if epoch is not None else None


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


def _reference_row(client: MlflowClient) -> dict[str, Any]:
    run_id = REFERENCE_SEQ2SEQ_RUN_ID
    if REFERENCE_SUMMARY.exists():
        ref_df = pd.read_csv(REFERENCE_SUMMARY)
        match = ref_df[ref_df["name"].eq("seq2seq_attention_clean_pm10_hpo")]
        if not match.empty:
            run_id = str(match.iloc[0]["run_id"])
    val_dir, test_dir = _download_run_outputs(client, run_id, "reference_seq2seq_attention_hpo_mae")
    window, timeline = _load_predictions(test_dir)
    row = {
        "name": "reference_seq2seq_attention_hpo_mae",
        "base_name": "reference_seq2seq_attention_hpo_mae",
        "kind": "reference",
        "description": "Run HPO anterior do seq2seq attention, selecionado por val/mae.",
        "run_id": run_id,
        "monitor_metric_final": "val/mae",
        "loss_type": "huber",
        "sampler_mode": "uniform",
        "best_params": BEST_SEQ2SEQ_PARAMS,
        "best_params_json": json.dumps(BEST_SEQ2SEQ_PARAMS, sort_keys=True),
        **_metric_block(window, timeline),
    }
    return row


def _prepare_dataset() -> tuple[str, dict[str, Any]]:
    cfg = _compose_cfg("seq2seq_amplitude_dataset_base", [])
    base_dataset_path = str(prepare_dataset_simple(cfg))
    return _prepare_clean_pm10_dataset(base_dataset_path)


def _run_variant(
    *,
    client: MlflowClient,
    spec: dict[str, Any],
    dataset_path: str,
    dataset_summary: dict[str, Any],
) -> dict[str, Any]:
    run_name = spec["name"]
    cfg = _compose_cfg(run_name, list(spec.get("overrides", [])))
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        mlflow.set_tag("feature_contract", "clean_pm10_decoder_proxy")
        mlflow.set_tag("ablation_goal", "seq2seq_amplitude_behavior")
        mlflow.set_tag("base_hpo_run_id", REFERENCE_SEQ2SEQ_RUN_ID)
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=BEST_SEQ2SEQ_PARAMS,
            parent_run_id=run_id,
        )
    val_dir, test_dir = _download_run_outputs(client, run_id, run_name)
    window, timeline = _load_predictions(test_dir)
    sampler_cfg = cfg.training.get("sampler", {}) or {}
    loss_cfg = cfg.model.get("loss_config", {}) or {}
    row = {
        "name": run_name,
        "base_name": run_name,
        "kind": "trained_variant",
        "description": spec["description"],
        "run_id": run_id,
        "dataset_path": dataset_path,
        "monitor_metric_final": str(cfg.training.monitor_metric_final),
        "loss_type": str(loss_cfg.get("type", "default")),
        "sampler_mode": str(sampler_cfg.get("mode", "uniform")),
        "best_checkpoint_epoch": _best_checkpoint_epoch(run_id),
        "best_params": BEST_SEQ2SEQ_PARAMS,
        "best_params_json": json.dumps(BEST_SEQ2SEQ_PARAMS, sort_keys=True),
        **dataset_summary,
        **metrics,
        **_metric_block(window, timeline),
    }
    return row


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_names = {
        item.strip()
        for item in os.environ.get("ABLATION_NAMES", "").split(",")
        if item.strip()
    }
    force = os.environ.get("FORCE_SEQ2SEQ_AMPLITUDE", "0") == "1"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    dataset_path, dataset_summary = _prepare_dataset()
    _write_json(OUTPUT_DIR / "dataset_summary.json", dataset_summary)
    print(json.dumps(dataset_summary, indent=2, default=float), flush=True)

    rows_by_name = _load_existing_rows()
    reference = _reference_row(client)
    rows_by_name[reference["name"]] = reference
    _write_json(OUTPUT_DIR / reference["name"] / "summary.json", reference)

    reference_posthoc_rows = _posthoc_rows(
        base_name=reference["name"],
        run_id=reference["run_id"],
        val_dir=OUTPUT_DIR / "artifacts" / reference["name"] / "validation" / "validation_outputs",
        test_dir=OUTPUT_DIR / "artifacts" / reference["name"] / "test" / "test_outputs",
    )
    for row in reference_posthoc_rows:
        rows_by_name[row["name"]] = row
        _write_json(OUTPUT_DIR / row["name"] / "summary.json", row)

    for spec in VARIANTS:
        run_name = spec["name"]
        if selected_names and run_name not in selected_names:
            continue
        if not force and run_name in rows_by_name:
            print(f"Skipping existing {run_name}", flush=True)
            continue
        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        row = _run_variant(
            client=client,
            spec=spec,
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
        )
        rows_by_name[run_name] = row
        _write_json(OUTPUT_DIR / run_name / "summary.json", row)

        val_dir = OUTPUT_DIR / "artifacts" / run_name / "validation" / "validation_outputs"
        test_dir = OUTPUT_DIR / "artifacts" / run_name / "test" / "test_outputs"
        for posthoc_row in _posthoc_rows(base_name=run_name, run_id=row["run_id"], val_dir=val_dir, test_dir=test_dir):
            rows_by_name[posthoc_row["name"]] = posthoc_row
            _write_json(OUTPUT_DIR / posthoc_row["name"] / "summary.json", posthoc_row)

        print(
            json.dumps(
                {
                    "name": row["name"],
                    "run_id": row["run_id"],
                    "mae": row.get("test/overall_mae"),
                    "rmse": row.get("test/overall_rmse"),
                    "r2": row.get("test/overall_r2"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                    "peak35_mbe": row.get("peak35_mbe_recomputed"),
                    "std_ratio": row.get("std_ratio"),
                    "timeline_diff_std_ratio": row.get("timeline_diff_std_ratio"),
                    "pred_p99": row.get("pred_p99"),
                    "true_p99": row.get("true_p99"),
                },
                indent=2,
                default=float,
            ),
            flush=True,
        )

    rows = list(rows_by_name.values())
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "seq2seq_amplitude_behavior_ablation_summary.csv", index=False)
    _write_json(OUTPUT_DIR / "seq2seq_amplitude_behavior_ablation_summary.json", rows)

    sort_cols = ["test/overall_mae", "peak35_mae_recomputed", "test/selection_score_recomputed"]
    print("\nSaved summary:", OUTPUT_DIR / "seq2seq_amplitude_behavior_ablation_summary.csv", flush=True)
    print(
        df[
            [
                "name",
                "kind",
                "test/overall_mae",
                "test/overall_rmse",
                "test/overall_r2",
                "peak35_mae_recomputed",
                "peak35_mbe_recomputed",
                "std_ratio",
                "timeline_diff_std_ratio",
                "pred_p99",
                "true_p99",
            ]
        ]
        .sort_values(sort_cols[0])
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
