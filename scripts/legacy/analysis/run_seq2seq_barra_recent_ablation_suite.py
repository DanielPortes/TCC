from __future__ import annotations

import json
import logging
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

from pipelines.tasks import model_tasks  # noqa: E402
from scripts.legacy.analysis.run_seq2seq_barra_feature_ablation import (  # noqa: E402
    COMMON_TRIM_STEPS,
    MODEL_STACK,
    PM10_DECODER_EXACT,
    _add_proxy,
    _time_columns,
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
CONFIG_NAME = "thesis_pm25_barra_longa_centro_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_barra_recent_ablation_suite_20260509"
EXPERIMENT_NAME = "Seq2Seq_Barra_Recent_Ablation_Suite_2026_05_09"

BEST_TRANSFER_PARAMS = {
    "lr": 0.0035,
    "weight_decay": 1e-6,
    "dropout": 0.10,
    "hidden_dim_encoder": 64,
    "hidden_dim_decoder": 192,
    "num_layers": 2,
    "input_attention_hidden_dim": 64,
    "horizon_embedding_dim": 8,
    "loss_huber_delta": 0.5,
}

HPO_SEARCH_SPACE = {
    "model.lr": "choice(0.0004,0.0008,0.0012,0.0018,0.0025,0.0035,0.0050)",
    "model.weight_decay": "choice(0,0.000001,0.000005,0.00001,0.00005,0.0001)",
    "model.dropout": "choice(0.05,0.10,0.15,0.20,0.25)",
    "model.hidden_dim_encoder": "choice(64,96,128,160)",
    "model.hidden_dim_decoder": "choice(64,96,128,160,192)",
    "model.num_layers": "choice(1,2,3)",
    "model.input_attention_hidden_dim": "choice(64,96,128)",
    "model.horizon_embedding_dim": "choice(8,16,24,32)",
    "model.loss_config.huber_delta": "choice(0.5,1.0,1.5,2.0)",
}

COMMON_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "period.name=barra_longa_centro_2021_2024_ratio_70_15_15",
    "period.start_date='2021-01-01 00:00:00'",
    "period.end_date='2024-12-31 23:59:59'",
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
    "training.monitor_metric_hpo=val/mae",
    "training.monitor_mode_hpo=min",
    "training.monitor_metric_final=val/mae",
    "training.monitor_mode_final=min",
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

RATIO_SPLIT_OVERRIDES = [
    "training.split_strategy=ratio",
    "training.val_ratio=0.15",
    "training.test_ratio=0.15",
]

CALENDAR_SPLIT_OVERRIDES = [
    "training.split_strategy=calendar_year",
    "training.train_years=[2021,2022]",
    "training.val_years=[2023]",
    "training.test_years=[2024]",
]

XGBOOST_OVERRIDES = [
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
    "baseline.max_bin=64",
    "baseline.max_depth=4",
    "baseline.max_cached_hist_node=2048",
    "baseline.n_estimators=240",
    "baseline.learning_rate=0.05",
    "baseline.subsample=0.8",
    "baseline.colsample_bytree=0.8",
    "baseline.early_stopping_rounds=15",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "ratio_pm10_proxy_transfer",
        "kind": "seq2seq",
        "family": "control",
        "feature_mode": "pm10_proxy",
        "split": "ratio",
        "params": BEST_TRANSFER_PARAMS,
        "description": "Controle: recorte 2021-2024, 70/15/15, PM10 proxy, params transferidos do HPO anterior.",
    },
    {
        "name": "ratio_pm_time_no_decoder_proxy",
        "kind": "seq2seq",
        "family": "pm10_proxy_ablation",
        "feature_mode": "pm_time",
        "split": "ratio",
        "params": BEST_TRANSFER_PARAMS,
        "description": "Remove PM10_proxy_exante/PM10_trend_exante do decoder.",
    },
    {
        "name": "ratio_pm10_proxy_ignore_imputed_norm",
        "kind": "seq2seq",
        "family": "normalization",
        "feature_mode": "pm10_proxy",
        "split": "ratio",
        "extra_overrides": ["normalization.ignore_imputed_values=true"],
        "params": BEST_TRANSFER_PARAMS,
        "description": "Calcula normalizacao ignorando pontos imputados.",
    },
    {
        "name": "ratio_pm10_proxy_observed_only_windows",
        "kind": "seq2seq",
        "family": "missingness_filter",
        "feature_mode": "pm10_proxy",
        "split": "ratio",
        "filter_mode": "observed_pm25_pm10_proxy_source",
        "params": BEST_TRANSFER_PARAMS,
        "description": "Remove linhas onde PM2.5, PM10 ou fonte causal do proxy PM10 eram imputados.",
    },
    {
        "name": "calendar_pm10_proxy_transfer",
        "kind": "seq2seq",
        "family": "split",
        "feature_mode": "pm10_proxy",
        "split": "calendar",
        "params": BEST_TRANSFER_PARAMS,
        "description": "Split calendario: treino 2021-2022, validacao 2023, teste 2024.",
    },
    {
        "name": "ratio_pm10_proxy_hpo_val_mae",
        "kind": "seq2seq_hpo",
        "family": "hpo",
        "feature_mode": "pm10_proxy",
        "split": "ratio",
        "n_trials": 8,
        "hpo_epochs": 14,
        "min_completed_trials": 5,
        "description": "HPO pequeno no proprio recorte 2021-2024 otimizando val/mae.",
    },
    {
        "name": "xgboost_ratio_pm10_proxy",
        "kind": "xgboost",
        "family": "xgboost",
        "feature_mode": "pm10_proxy",
        "split": "ratio",
        "description": "XGBoost multi-output no mesmo recorte e contrato causal.",
    },
    {
        "name": "xgboost_calendar_pm10_proxy",
        "kind": "xgboost",
        "family": "xgboost",
        "feature_mode": "pm10_proxy",
        "split": "calendar",
        "description": "XGBoost multi-output com split calendario 2021-2022/2023/2024.",
    },
]


def _split_overrides(split: str) -> list[str]:
    if split == "calendar":
        return list(CALENDAR_SPLIT_OVERRIDES)
    if split == "ratio":
        return list(RATIO_SPLIT_OVERRIDES)
    raise ValueError(f"Unknown split={split!r}")


def _compose_cfg(run_name: str, spec: dict[str, Any], *, for_xgboost: bool = False):
    overrides = [
        *COMMON_OVERRIDES,
        *_split_overrides(str(spec.get("split", "ratio"))),
        *MODEL_STACK,
        *(spec.get("extra_overrides", []) or []),
    ]
    if for_xgboost:
        overrides.extend(XGBOOST_OVERRIDES)
    else:
        overrides.extend(
            [
                f"optimization.n_trials={int(spec.get('n_trials', 0))}",
                f"optimization.max_epochs={int(spec.get('hpo_epochs', 0))}",
                f"+optimization.min_completed_trials={int(spec.get('min_completed_trials', 0))}",
                f"+optimization.study_name_suffix={run_name}",
            ]
        )

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=overrides)

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = run_name
    if spec.get("feature_mode") == "pm10_proxy":
        cfg.model.decoder_exog_allowlist_exact = list(PM10_DECODER_EXACT)
    else:
        cfg.model.decoder_exog_allowlist_exact = []
    if not for_xgboost:
        cfg.hydra = {"sweeper": {"params": HPO_SEARCH_SPACE}}
    OmegaConf.set_struct(cfg, True)
    return cfg


def _base_cfg(split: str):
    return _compose_cfg(
        f"dataset_base_{split}",
        {"name": f"dataset_base_{split}", "split": split, "feature_mode": "pm10_proxy"},
    )


def _build_feature_dataset(
    base_dataset_path: str,
    *,
    name: str,
    feature_mode: str,
    filter_mode: str | None = None,
) -> tuple[str, dict[str, Any]]:
    df = pd.read_parquet(base_dataset_path).sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    _add_proxy(df, "PM10", "PM10")
    df["PM10_proxy_source_miss"] = df.groupby("Estacao", group_keys=False)["PM10__miss"].shift(24)

    group_pos = df.groupby("Estacao").cumcount()
    df = df[group_pos >= COMMON_TRIM_STEPS].copy()

    rows_before_filter = int(len(df))
    if filter_mode == "observed_pm25_pm10_proxy_source":
        good = (
            df["PM2.5__miss"].fillna(1.0).astype(float).lt(0.5)
            & df["PM10__miss"].fillna(1.0).astype(float).lt(0.5)
            & df["PM10_proxy_source_miss"].fillna(1.0).astype(float).lt(0.5)
        )
        df = df[good].copy()
    elif filter_mode not in {None, "none"}:
        raise ValueError(f"Unknown filter_mode={filter_mode!r}")

    keep_cols = [
        "Data e Hora",
        "Estacao",
        "PM2.5",
        "PM10",
        "PM2.5__miss",
        "PM10__miss",
        *_time_columns(df),
    ]
    if feature_mode == "pm10_proxy":
        keep_cols.extend(PM10_DECODER_EXACT)
    elif feature_mode != "pm_time":
        raise ValueError(f"Unknown feature_mode={feature_mode!r}")

    keep_cols = [c for c in dict.fromkeys(keep_cols) if c in df.columns]
    out = df[keep_cols].dropna().reset_index(drop=True)

    output_path = OUTPUT_DIR / "datasets" / f"{name}.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)

    numeric_cols = [
        c for c in out.columns if c not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(out[c])
    ]
    constant_cols = [c for c in numeric_cols if out[c].nunique(dropna=True) <= 1]
    return str(output_path), {
        "feature_dataset_path": str(output_path),
        "feature_rows": int(len(out)),
        "feature_rows_before_filter": rows_before_filter,
        "feature_rows_removed_by_filter": int(rows_before_filter - len(out)),
        "feature_min_date": str(out["Data e Hora"].min()),
        "feature_max_date": str(out["Data e Hora"].max()),
        "feature_numeric_count": int(len(numeric_cols)),
        "feature_constant_count": int(len(constant_cols)),
        "feature_constant_cols": constant_cols,
        "feature_columns": keep_cols,
        "pm25_miss_pct": float(out["PM2.5__miss"].mean() * 100) if "PM2.5__miss" in out else None,
        "pm10_miss_pct": float(out["PM10__miss"].mean() * 100) if "PM10__miss" in out else None,
    }


def _split_summary(dataset_path: str, cfg) -> dict[str, Any]:
    df = pd.read_parquet(dataset_path).sort_values("Data e Hora")
    dates = sorted(df["Data e Hora"].drop_duplicates())
    train_dates, val_dates, test_dates = processing.resolve_holdout_split_dates(
        dates,
        split_cfg=cfg.training,
        default_val_ratio=float(cfg.training.get("val_ratio", 0.15)),
        default_test_ratio=float(cfg.training.get("test_ratio", 0.15)),
    )
    splits = {
        "train": df[df["Data e Hora"].isin(train_dates)],
        "val": df[df["Data e Hora"].isin(val_dates)],
        "test": df[df["Data e Hora"].isin(test_dates)],
    }
    out = {
        "split_train_min_date": str(min(train_dates)),
        "split_train_max_date": str(max(train_dates)),
        "split_val_min_date": str(min(val_dates)),
        "split_val_max_date": str(max(val_dates)),
        "split_test_min_date": str(min(test_dates)),
        "split_test_max_date": str(max(test_dates)),
    }
    for split_name, part in splits.items():
        out[f"{split_name}_rows"] = int(len(part))
        out[f"{split_name}_pm25_miss_pct"] = (
            float(part["PM2.5__miss"].mean() * 100) if "PM2.5__miss" in part else None
        )
        out[f"{split_name}_pm10_miss_pct"] = (
            float(part["PM10__miss"].mean() * 100) if "PM10__miss" in part else None
        )
    return out


def _prediction_metric_block(test_outputs_dir: Path, prefix: str = "test") -> dict[str, Any]:
    path = test_outputs_dir / f"{prefix}_predictions_window_level.csv"
    if not path.exists():
        path = test_outputs_dir / f"{prefix}_predictions.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if df.empty:
        return {}
    y_true = df["y_true"].to_numpy(dtype=float)
    y_pred = df["y_pred"].to_numpy(dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if y_true.size == 0:
        return {}
    abs_err = np.abs(y_true - y_pred)
    denom_wape = np.abs(y_true).sum()
    denom_smape = np.abs(y_true) + np.abs(y_pred)
    smape_terms = np.divide(
        2.0 * abs_err,
        denom_smape,
        out=np.zeros_like(abs_err, dtype=float),
        where=denom_smape > 1e-8,
    )
    return {
        f"{prefix}_wape": float(abs_err.sum() / denom_wape * 100.0) if denom_wape > 1e-8 else float("nan"),
        f"{prefix}_smape": float(np.mean(smape_terms) * 100.0),
        f"{prefix}_mae_recomputed": float(abs_err.mean()),
        f"{prefix}_median_abs_error": float(np.median(abs_err)),
    }


def _attention_analysis(test_outputs_dir: Path) -> dict[str, Any]:
    path = test_outputs_dir / "attention_diagnostics.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {f"diag_{key}": value for key, value in payload.items()}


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
    logger = logging.getLogger("xgboost-recent-ablation")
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


def _run_seq2seq_variant(
    *,
    client: MlflowClient,
    cfg,
    spec: dict[str, Any],
    dataset_path: str,
    dataset_summary: dict[str, Any],
) -> dict[str, Any]:
    run_name = spec["name"]
    with mlflow.start_run(run_name=run_name) as run:
        if spec["kind"] == "seq2seq_hpo":
            best_params = run_optuna_study(cfg, dataset_path, run.info.run_id)
        else:
            best_params = dict(spec.get("params", {}) or {})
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
            "kind": spec["kind"],
            "family": spec["family"],
            "description": spec["description"],
            "run_id": run.info.run_id,
            "split": spec["split"],
            "feature_mode": spec["feature_mode"],
            "filter_mode": spec.get("filter_mode", "none"),
            "best_params": best_params,
            "best_checkpoint_epoch": _best_checkpoint_epoch(run.info.run_id, experiment_name=EXPERIMENT_NAME),
            **dataset_summary,
            **metrics,
            **_analyze_test_outputs(artifact_dir),
            **_amplitude_analysis(artifact_dir),
            **_target_truth_analysis(dataset_path, artifact_dir),
            **_dataset_quality_summary(dataset_path),
            **_prediction_metric_block(artifact_dir, "test"),
            **_attention_analysis(artifact_dir),
        }
    return row


def _metric(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    return float(value) if value is not None else None


def _run_xgboost_variant(
    *,
    client: MlflowClient,
    experiment_id: str,
    cfg,
    spec: dict[str, Any],
    dataset_path: str,
    dataset_summary: dict[str, Any],
) -> dict[str, Any]:
    run_name = spec["name"]
    parent_run = mlflow.start_run(run_name=run_name)
    parent_run_id = parent_run.info.run_id
    mlflow.end_run()
    metrics = _run_xgboost_without_prefect(dataset_path, cfg, parent_run_id)
    run_id = _xgb_child_run_id(client, experiment_id, parent_run_id)
    artifact_dir = _artifact_test_outputs_dir(
        client=client,
        run_id=run_id,
        dst_dir=_artifact_cache_dir(OUTPUT_DIR, run_name),
    )
    return {
        "name": run_name,
        "kind": spec["kind"],
        "family": spec["family"],
        "description": spec["description"],
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "split": spec["split"],
        "feature_mode": spec["feature_mode"],
        "filter_mode": spec.get("filter_mode", "none"),
        **dataset_summary,
        **metrics,
        **_prediction_metric_block(artifact_dir, "test"),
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


def _load_existing_rows() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for summary_path in OUTPUT_DIR.glob("*/summary.json"):
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        name = str(payload.get("name", "")).strip()
        if name:
            rows[name] = payload
    return rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_names = {
        name.strip()
        for name in os.environ.get("RECENT_ABLATIONS", "").split(",")
        if name.strip()
    }
    force = os.environ.get("FORCE_RECENT_ABLATIONS", "0") == "1"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {EXPERIMENT_NAME}")

    base_paths: dict[str, str] = {}
    for split in sorted({str(spec.get("split", "ratio")) for spec in VARIANTS}):
        cfg = _base_cfg(split)
        base_paths[split] = str(prepare_dataset_simple(cfg))

    rows_by_name = _load_existing_rows()
    for spec in VARIANTS:
        run_name = spec["name"]
        if selected_names and run_name not in selected_names:
            continue
        if not force and run_name in rows_by_name:
            print(f"Skipping existing {run_name}", flush=True)
            continue

        cfg = _compose_cfg(run_name, spec, for_xgboost=spec["kind"] == "xgboost")
        dataset_path, dataset_summary = _build_feature_dataset(
            base_paths[str(spec.get("split", "ratio"))],
            name=run_name,
            feature_mode=str(spec.get("feature_mode", "pm10_proxy")),
            filter_mode=spec.get("filter_mode"),
        )
        dataset_summary.update(_split_summary(dataset_path, cfg))

        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        print(f"dataset={dataset_path}", flush=True)
        print(
            json.dumps(
                {
                    "feature_rows": dataset_summary["feature_rows"],
                    "feature_min_date": dataset_summary["feature_min_date"],
                    "feature_max_date": dataset_summary["feature_max_date"],
                    "pm25_miss_pct": dataset_summary.get("pm25_miss_pct"),
                    "pm10_miss_pct": dataset_summary.get("pm10_miss_pct"),
                    "test_pm25_miss_pct": dataset_summary.get("test_pm25_miss_pct"),
                    "split_test_min_date": dataset_summary.get("split_test_min_date"),
                    "split_test_max_date": dataset_summary.get("split_test_max_date"),
                },
                indent=2,
            ),
            flush=True,
        )

        if spec["kind"] == "xgboost":
            row = _run_xgboost_variant(
                client=client,
                experiment_id=experiment.experiment_id,
                cfg=cfg,
                spec=spec,
                dataset_path=dataset_path,
                dataset_summary=dataset_summary,
            )
        else:
            row = _run_seq2seq_variant(
                client=client,
                cfg=cfg,
                spec=spec,
                dataset_path=dataset_path,
                dataset_summary=dataset_summary,
            )

        per_run_dir = OUTPUT_DIR / run_name
        per_run_dir.mkdir(parents=True, exist_ok=True)
        _write_json(per_run_dir / "summary.json", row)
        rows_by_name[run_name] = row
        print(
            json.dumps(
                {
                    "name": run_name,
                    "run_id": row.get("run_id"),
                    "mae": row.get("test/overall_mae"),
                    "rmse": row.get("test/overall_rmse"),
                    "mape": row.get("test/overall_mape"),
                    "wape": row.get("test_wape"),
                    "smape": row.get("test_smape"),
                    "r2": row.get("test/overall_r2"),
                    "mbe": row.get("test/overall_mbe"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                    "h1_mae": row.get("horizon_1_mae", row.get("test/horizon_1_mae")),
                    "h24_mae": row.get("horizon_24_mae", row.get("test/horizon_24_mae")),
                },
                indent=2,
                default=float,
            ),
            flush=True,
        )

        rows = list(rows_by_name.values())
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / "seq2seq_barra_recent_ablation_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_barra_recent_ablation_summary.json", rows)

    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_barra_recent_ablation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
