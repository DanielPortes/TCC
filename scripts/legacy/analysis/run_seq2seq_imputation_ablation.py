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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_imputation_ablation_20260508"
EXPERIMENT_NAME = "Seq2Seq_Imputation_Ablation_2026_05_08"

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
    "training.monitor_metric_final=val/selection_score",
    "training.monitor_mode_final=min",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=2",
    "dataset.train_window_stride=4",
    "dataset.eval_window_stride=1",
    "model.compile_model=false",
    "data_source.disable_cache=false",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

MODEL_STACK = [
    "model.residual_learning=true",
    "model.residual_baseline_mode=lag_ensemble",
    "model.residual_baseline_lags=[24,48]",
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
    "model.aux_event.loss_weight=0.0",
    "model.loss_config.type=huber",
    "model.loss_config.huber_delta=1.0",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "control_masked_huber",
        "family": "control",
        "description": "Controle atual recomendado: loss Huber, alvo imputado ignorado em loss e metricas.",
        "overrides": [
            *MODEL_STACK,
            "ignore_imputed_target_for_loss=true",
            "ignore_imputed_target_for_metrics=true",
        ],
    },
    {
        "name": "metric_probe_include_imputed",
        "family": "metric_probe",
        "description": "Mesmo treino, mas metricas/selection incluem alvos imputados para medir contaminacao.",
        "overrides": [
            *MODEL_STACK,
            "ignore_imputed_target_for_loss=true",
            "ignore_imputed_target_for_metrics=false",
        ],
    },
    {
        "name": "loss_metrics_include_imputed",
        "family": "negative_control",
        "description": "Controle negativo: loss e metricas tratam alvo imputado como verdade.",
        "overrides": [
            *MODEL_STACK,
            "ignore_imputed_target_for_loss=false",
            "ignore_imputed_target_for_metrics=false",
        ],
    },
    {
        "name": "no_missingness_features",
        "family": "negative_control",
        "description": "Remove flags __miss; o modelo e as metricas deixam de saber o que foi imputado.",
        "overrides": [
            *MODEL_STACK,
            "feature_set.use_missingness_features=false",
            "ignore_imputed_target_for_loss=true",
            "ignore_imputed_target_for_metrics=true",
        ],
    },
    {
        "name": "drop_constant_features",
        "family": "data_quality",
        "description": "Remove features constantes, mantendo PM2.5__miss para mascaramento.",
        "overrides": [
            *MODEL_STACK,
            "+feature_set.drop_constant_features=true",
            "ignore_imputed_target_for_loss=true",
            "ignore_imputed_target_for_metrics=true",
        ],
    },
    {
        "name": "observed_only_normalization",
        "family": "data_quality",
        "description": "Normalizacao por estacao calculada ignorando valores imputados quando ha mascara.",
        "overrides": [
            *MODEL_STACK,
            "normalization.ignore_imputed_values=true",
            "ignore_imputed_target_for_loss=true",
            "ignore_imputed_target_for_metrics=true",
        ],
    },
    {
        "name": "mask_aware_lag_ensemble",
        "family": "data_quality",
        "description": "Baseline residual lag24/lag48 ignora candidatos historicos imputados.",
        "overrides": [
            *MODEL_STACK,
            "model.residual_baseline_use_observed_mask=true",
            "ignore_imputed_target_for_loss=true",
            "ignore_imputed_target_for_metrics=true",
        ],
    },
    {
        "name": "quality_stack",
        "family": "combined",
        "description": "Combina remocao de constantes, normalizacao observada e lag ensemble mask-aware.",
        "overrides": [
            *MODEL_STACK,
            "+feature_set.drop_constant_features=true",
            "normalization.ignore_imputed_values=true",
            "model.residual_baseline_use_observed_mask=true",
            "ignore_imputed_target_for_loss=true",
            "ignore_imputed_target_for_metrics=true",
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


def _metric_block(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> dict[str, float]:
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(finite):
        return {
            f"{prefix}_count": 0.0,
            f"{prefix}_mae": float("nan"),
            f"{prefix}_rmse": float("nan"),
            f"{prefix}_mbe": float("nan"),
            f"{prefix}_r2": float("nan"),
        }
    y_true = y_true[finite]
    y_pred = y_pred[finite]
    return {
        f"{prefix}_count": float(y_true.size),
        f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}_mbe": float(np.mean(y_pred - y_true)),
        f"{prefix}_r2": float(r2_score(y_true, y_pred)) if y_true.size > 1 else float("nan"),
    }


def _target_truth_analysis(dataset_path: str, test_outputs_dir: Path) -> dict[str, Any]:
    prediction_path = test_outputs_dir / "test_predictions_window_level.csv"
    if not prediction_path.exists():
        return {}

    pred = pd.read_csv(prediction_path)
    if pred.empty:
        return {}
    pred["datetime"] = pd.to_datetime(pred["datetime"], errors="coerce")

    dataset = pd.read_parquet(dataset_path)
    if "PM2.5__miss" not in dataset.columns:
        y_true = pred["y_true"].to_numpy(dtype=float)
        y_pred = pred["y_pred"].to_numpy(dtype=float)
        return {
            "truth_mask_available": False,
            **_metric_block(y_true, y_pred, "artifact_all"),
        }

    target_mask = dataset[["Data e Hora", "Estacao", "PM2.5__miss"]].copy()
    target_mask = target_mask.rename(
        columns={
            "Data e Hora": "datetime",
            "Estacao": "station",
        }
    )
    target_mask["datetime"] = pd.to_datetime(target_mask["datetime"], errors="coerce")
    merged = pred.merge(target_mask, on=["datetime", "station"], how="left")
    observed = merged["PM2.5__miss"].fillna(0.0).astype(float) < 0.5
    y_true = merged["y_true"].to_numpy(dtype=float)
    y_pred = merged["y_pred"].to_numpy(dtype=float)

    out = {
        "truth_mask_available": True,
        "artifact_rows": int(len(merged)),
        "artifact_observed_rate": float(observed.mean()) if len(observed) else float("nan"),
        **_metric_block(y_true, y_pred, "artifact_all"),
        **_metric_block(y_true[observed.to_numpy()], y_pred[observed.to_numpy()], "artifact_observed"),
        **_metric_block(y_true[~observed.to_numpy()], y_pred[~observed.to_numpy()], "artifact_imputed"),
    }
    return out


def _dataset_quality_summary(dataset_path: str) -> dict[str, Any]:
    df = pd.read_parquet(dataset_path)
    numeric_cols = [
        c
        for c in df.columns
        if c not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(df[c])
    ]
    miss_cols = [c for c in numeric_cols if c.endswith("__miss")]
    constant_cols = [c for c in numeric_cols if df[c].nunique(dropna=True) <= 1]
    out: dict[str, Any] = {
        "dataset_rows": int(len(df)),
        "dataset_numeric_cols": int(len(numeric_cols)),
        "dataset_missingness_cols": int(len(miss_cols)),
        "dataset_constant_numeric_cols": int(len(constant_cols)),
        "dataset_constant_missingness_cols": int(len([c for c in constant_cols if c.endswith("__miss")])),
        "dataset_has_target_missing_mask": bool("PM2.5__miss" in df.columns),
    }
    if "PM2.5__miss" in df.columns:
        out["dataset_pm25_missing_rate"] = float(df["PM2.5__miss"].mean())
    return out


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
    ran_any = False
    for spec in VARIANTS:
        if selected_names and spec["name"] not in selected_names:
            continue
        ran_any = True
        run_name = spec["name"]
        cfg = _compose_cfg([*spec["overrides"], *extra_overrides], run_name)
        dataset_path = str(prepare_dataset_simple(cfg))

        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        print(f"dataset={dataset_path}", flush=True)
        if extra_overrides:
            print(f"extra_overrides={extra_overrides}", flush=True)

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
            truth_analysis = _target_truth_analysis(dataset_path, artifact_dir)
            dataset_summary = _dataset_quality_summary(dataset_path)

            row = {
                "name": run_name,
                "family": spec["family"],
                "description": spec["description"],
                "run_id": run_id,
                "dataset_path": dataset_path,
                "seed": int(cfg.seed),
                "ignore_imputed_target_for_loss": bool(cfg.get("ignore_imputed_target_for_loss", True)),
                "ignore_imputed_target_for_metrics": bool(cfg.get("ignore_imputed_target_for_metrics", True)),
                "use_missingness_features": bool(cfg.feature_set.get("use_missingness_features", False)),
                "drop_constant_features": bool(cfg.feature_set.get("drop_constant_features", False)),
                "normalization_ignore_imputed_values": bool(
                    cfg.get("normalization", {}).get("ignore_imputed_values", False)
                ),
                "residual_baseline_use_observed_mask": bool(
                    cfg.model.get("residual_baseline_use_observed_mask", False)
                ),
                "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
                **metrics,
                **analysis,
                **amplitude,
                **truth_analysis,
                **dataset_summary,
            }
            rows_by_name[run_name] = row

            per_run_dir = OUTPUT_DIR / run_name
            per_run_dir.mkdir(parents=True, exist_ok=True)
            _write_json(per_run_dir / "summary.json", row)
            print(
                json.dumps(
                    {
                        "name": run_name,
                        "mae": row.get("test/overall_mae"),
                        "rmse": row.get("test/overall_rmse"),
                        "artifact_observed_mae": row.get("artifact_observed_mae"),
                        "artifact_imputed_mae": row.get("artifact_imputed_mae"),
                        "peak35_mae": row.get("peak35_mae_recomputed"),
                        "h1_mae": row.get("horizon_1_mae"),
                        "h24_mae": row.get("horizon_24_mae"),
                        "numeric_cols": row.get("dataset_numeric_cols"),
                        "constant_numeric_cols": row.get("dataset_constant_numeric_cols"),
                    },
                    indent=2,
                    default=float,
                ),
                flush=True,
            )

        rows = list(rows_by_name.values())
        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT_DIR / "seq2seq_imputation_ablation_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_imputation_ablation_summary.json", rows)

    if not ran_any:
        raise SystemExit("No variants selected for execution.")
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_imputation_ablation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
