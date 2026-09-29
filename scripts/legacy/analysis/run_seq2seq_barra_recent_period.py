from __future__ import annotations

import json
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
from scripts.legacy.analysis.run_seq2seq_root_cause_ablation import _amplitude_analysis  # noqa: E402
from scripts.run_quick_experiment import prepare_dataset_simple  # noqa: E402
from src.training.trainer import run_final_model_training  # noqa: E402


CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_pm25_barra_longa_centro_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_barra_recent_2021_2024_20260509"
EXPERIMENT_NAME = "Seq2Seq_Barra_Recent_2021_2024_2026_05_09"
RUN_NAME = "clean_pm10_decoder_proxy_2021_2024_best_hpo_params"

BEST_HPO_VAL_MAE_PARAMS = {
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

COMMON_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "optimization.max_epochs=0",
    "period.name=barra_longa_centro_2021_2024_ratio_70_15_15",
    "period.start_date='2021-01-01 00:00:00'",
    "period.end_date='2024-12-31 23:59:59'",
    "training.split_strategy=ratio",
    "training.val_ratio=0.15",
    "training.test_ratio=0.15",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    "training.max_epochs_final=36",
    "training.patience_final=8",
    "training.accumulate_grad_batches=1",
    "training.dataset_device=auto",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_learning_curves=true",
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
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]


def _compose_cfg():
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=[*COMMON_OVERRIDES, *MODEL_STACK])
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = RUN_NAME
    cfg.model.decoder_exog_allowlist_exact = list(PM10_DECODER_EXACT)
    OmegaConf.set_struct(cfg, True)
    return cfg


def _build_clean_pm10_dataset(base_dataset_path: str) -> tuple[str, dict[str, Any]]:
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
    keep_cols = [c for c in dict.fromkeys(keep_cols) if c in df.columns]
    out = df[keep_cols].dropna().reset_index(drop=True)

    output_path = OUTPUT_DIR / "datasets" / "clean_pm10_decoder_proxy_2021_2024.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)

    numeric_cols = [
        c for c in out.columns if c not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(out[c])
    ]
    constant_cols = [c for c in numeric_cols if out[c].nunique(dropna=True) <= 1]
    return str(output_path), {
        "feature_dataset_path": str(output_path),
        "feature_rows": int(len(out)),
        "feature_min_date": str(out["Data e Hora"].min()),
        "feature_max_date": str(out["Data e Hora"].max()),
        "feature_numeric_count": int(len(numeric_cols)),
        "feature_constant_count": int(len(constant_cols)),
        "feature_constant_cols": constant_cols,
        "feature_columns": keep_cols,
        "pm25_miss_pct": float(out["PM2.5__miss"].mean() * 100),
        "pm10_miss_pct": float(out["PM10__miss"].mean() * 100),
    }


def _split_missing_summary(dataset_path: str) -> dict[str, Any]:
    df = pd.read_parquet(dataset_path).sort_values("Data e Hora")
    dates = df["Data e Hora"].drop_duplicates().sort_values().reset_index(drop=True)
    train_end = dates.iloc[int(len(dates) * 0.70) - 1]
    val_end = dates.iloc[int(len(dates) * 0.85) - 1]
    splits = {
        "train": df[df["Data e Hora"] <= train_end],
        "val": df[(df["Data e Hora"] > train_end) & (df["Data e Hora"] <= val_end)],
        "test": df[df["Data e Hora"] > val_end],
    }
    summary: dict[str, Any] = {
        "split_train_end_approx": str(train_end),
        "split_val_end_approx": str(val_end),
    }
    for name, part in splits.items():
        summary[f"{name}_rows"] = int(len(part))
        summary[f"{name}_min_date"] = str(part["Data e Hora"].min())
        summary[f"{name}_max_date"] = str(part["Data e Hora"].max())
        summary[f"{name}_pm25_miss_pct"] = float(part["PM2.5__miss"].mean() * 100)
        summary[f"{name}_pm10_miss_pct"] = float(part["PM10__miss"].mean() * 100)
    return summary


def _attention_analysis(test_outputs_dir: Path) -> dict[str, Any]:
    path = test_outputs_dir / "attention_diagnostics.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {f"diag_{key}": value for key, value in payload.items()}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    cfg = _compose_cfg()
    base_dataset_path = str(prepare_dataset_simple(cfg))
    dataset_path, dataset_summary = _build_clean_pm10_dataset(base_dataset_path)
    dataset_summary.update(_split_missing_summary(dataset_path))

    print(f"dataset={dataset_path}", flush=True)
    print(
        json.dumps(
            {
                "feature_rows": dataset_summary["feature_rows"],
                "feature_min_date": dataset_summary["feature_min_date"],
                "feature_max_date": dataset_summary["feature_max_date"],
                "pm25_miss_pct": dataset_summary["pm25_miss_pct"],
                "pm10_miss_pct": dataset_summary["pm10_miss_pct"],
                "split_train_end_approx": dataset_summary["split_train_end_approx"],
                "split_val_end_approx": dataset_summary["split_val_end_approx"],
            },
            indent=2,
        ),
        flush=True,
    )

    with mlflow.start_run(run_name=RUN_NAME) as run:
        run_id = run.info.run_id
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=BEST_HPO_VAL_MAE_PARAMS,
            parent_run_id=run_id,
        )
        artifact_dir = _artifact_test_outputs_dir(
            client=client,
            run_id=run_id,
            dst_dir=_artifact_cache_dir(OUTPUT_DIR, RUN_NAME),
        )
        row = {
            "name": RUN_NAME,
            "run_id": run_id,
            "seed": int(cfg.seed),
            "period_start": str(cfg.period.start_date),
            "period_end": str(cfg.period.end_date),
            "split_strategy": str(cfg.training.split_strategy),
            "val_ratio": float(cfg.training.val_ratio),
            "test_ratio": float(cfg.training.test_ratio),
            "decoder_exog_allowlist_exact": list(cfg.model.get("decoder_exog_allowlist_exact", []) or []),
            "best_params": BEST_HPO_VAL_MAE_PARAMS,
            "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
            **dataset_summary,
            **metrics,
            **_analyze_test_outputs(artifact_dir),
            **_amplitude_analysis(artifact_dir),
            **_attention_analysis(artifact_dir),
        }

    per_run_dir = OUTPUT_DIR / RUN_NAME
    per_run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(per_run_dir / "summary.json", row)
    pd.DataFrame([row]).to_csv(OUTPUT_DIR / "seq2seq_barra_recent_2021_2024_summary.csv", index=False)

    print(
        json.dumps(
            {
                "name": row["name"],
                "run_id": row["run_id"],
                "mae": row.get("test/overall_mae"),
                "rmse": row.get("test/overall_rmse"),
                "r2": row.get("test/overall_r2"),
                "mbe": row.get("test/overall_mbe"),
                "peak35_mae": row.get("peak35_mae_recomputed"),
                "h1_mae": row.get("horizon_1_mae"),
                "h12_mae": row.get("horizon_12_mae"),
                "h24_mae": row.get("horizon_24_mae"),
                "pm25_miss_pct": row.get("pm25_miss_pct"),
                "test_pm25_miss_pct": row.get("test_pm25_miss_pct"),
            },
            indent=2,
            default=float,
        ),
        flush=True,
    )
    print(f"Saved summary to {OUTPUT_DIR / 'seq2seq_barra_recent_2021_2024_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
