from __future__ import annotations

import json
import os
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
CONFIG_NAME = "thesis_pm25_barra_longa_centro_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_barra_feature_ablation_20260509"
EXPERIMENT_NAME = "Seq2Seq_Barra_Feature_Ablation_2026_05_09"
COMMON_TRIM_STEPS = 48

PM10_DECODER_EXACT = ["PM10_proxy_exante", "PM10_trend_exante"]
TOP_METEO_DECODER_EXACT = [
    "Umidade Relativa_proxy_exante",
    "Umidade Relativa_trend_exante",
    "Velocidade do Vento_trend_exante",
    "Temperatura_trend_exante",
    "Direção do Vento_proxy_exante",
]
TOP_METEO_BASE_COLS = [
    "Umidade Relativa",
    "Temperatura",
    "Velocidade do Vento",
    "Direção do Vento",
]
TOP_DERIVED_COLS = [
    "temp_change_3h",
    "wind_u",
    "wind_v",
    "ventilation_index",
]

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
    "model.attention_guidance_weight=0.0",
    "model.aux_event.loss_weight=0.0",
    "model.loss_config.type=huber",
    "model.loss_config.huber_delta=1.0",
    "ignore_imputed_target_for_loss=true",
    "ignore_imputed_target_for_metrics=true",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "current_all_features_trim",
        "family": "reference",
        "description": "Dataset atual Barra Longa/Centro com todas as features geradas e trim comum.",
        "feature_mode": "current",
    },
    {
        "name": "current_no_decoder_meteo_proxies",
        "family": "decoder_proxy_ablation",
        "description": "Dataset atual, mas decoder recebe so Fourier/tempo; remove proxies meteo do decoder.",
        "feature_mode": "current",
        "decoder_exact": [],
    },
    {
        "name": "current_top_decoder_meteo_proxies",
        "family": "decoder_proxy_ablation",
        "description": "Dataset atual com decoder limitado aos proxies meteo mais correlacionados.",
        "feature_mode": "current",
        "decoder_exact": TOP_METEO_DECODER_EXACT,
    },
    {
        "name": "current_top_meteo_pm10_decoder_proxy",
        "family": "pm10_proxy",
        "description": "Dataset atual com proxies meteo top + PM10 proxy/trend causal no decoder.",
        "feature_mode": "current",
        "pm10_proxy": True,
        "decoder_exact": [*TOP_METEO_DECODER_EXACT, *PM10_DECODER_EXACT],
    },
    {
        "name": "clean_pm_time",
        "family": "clean",
        "description": "Dataset limpo minimo: PM2.5, PM10, missingness real e tempo/Fourier.",
        "feature_mode": "clean_pm_time",
        "decoder_exact": [],
    },
    {
        "name": "clean_pm10_decoder_proxy",
        "family": "pm10_proxy",
        "description": "Dataset minimo + PM10 proxy/trend causal no decoder.",
        "feature_mode": "clean_pm_time",
        "pm10_proxy": True,
        "decoder_exact": PM10_DECODER_EXACT,
    },
    {
        "name": "clean_top_corr_encoder",
        "family": "top_corr",
        "description": "Dataset limpo com variaveis meteo/derivadas mais correlacionadas e proxies meteo top.",
        "feature_mode": "clean_top_corr",
        "decoder_exact": TOP_METEO_DECODER_EXACT,
    },
    {
        "name": "clean_top_corr_pm10_decoder_proxy",
        "family": "top_corr_pm10_proxy",
        "description": "Dataset top-corr + PM10 proxy/trend causal no decoder.",
        "feature_mode": "clean_top_corr",
        "pm10_proxy": True,
        "decoder_exact": [*TOP_METEO_DECODER_EXACT, *PM10_DECODER_EXACT],
    },
]


def _compose_cfg(overrides: list[str], variant_name: str, spec: dict[str, Any]):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=[*BASE_OVERRIDES, *overrides])
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = variant_name
    if "decoder_exact" in spec:
        cfg.model.decoder_exog_allowlist_exact = list(spec["decoder_exact"])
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


def _add_proxy(df: pd.DataFrame, source_col: str, prefix: str) -> None:
    lag24 = df.groupby("Estacao", group_keys=False)[source_col].shift(24)
    lag27 = df.groupby("Estacao", group_keys=False)[source_col].shift(27)
    df[f"{prefix}_proxy_exante"] = lag24
    df[f"{prefix}_trend_exante"] = lag24 - lag27


def _time_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c in {"hour", "day_of_week", "month"} or c.startswith("sin_") or c.startswith("cos_")
    ]


def _existing(cols: list[str], df: pd.DataFrame) -> list[str]:
    return [c for c in cols if c in df.columns]


def _build_feature_dataset(base_dataset_path: str, spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    base_path = Path(base_dataset_path)
    df = pd.read_parquet(base_path).sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    original_cols = list(df.columns)

    _add_proxy(df, "PM10", "PM10")

    group_pos = df.groupby("Estacao").cumcount()
    df = df[group_pos >= COMMON_TRIM_STEPS].copy()

    if spec.get("feature_mode") == "current":
        keep_cols = list(original_cols)
        if spec.get("pm10_proxy"):
            keep_cols.extend(PM10_DECODER_EXACT)
    elif spec.get("feature_mode") == "clean_pm_time":
        keep_cols = [
            "Data e Hora",
            "Estacao",
            "PM2.5",
            "PM10",
            "PM2.5__miss",
            "PM10__miss",
            *_time_columns(df),
        ]
        if spec.get("pm10_proxy"):
            keep_cols.extend(PM10_DECODER_EXACT)
    elif spec.get("feature_mode") == "clean_top_corr":
        keep_cols = [
            "Data e Hora",
            "Estacao",
            "PM2.5",
            "PM10",
            "PM2.5__miss",
            "PM10__miss",
            "PM2.5_lag_24",
            *_existing(TOP_METEO_BASE_COLS, df),
            *_existing([f"{col}__miss" for col in TOP_METEO_BASE_COLS], df),
            *_existing(TOP_DERIVED_COLS, df),
            *_time_columns(df),
            *_existing(TOP_METEO_DECODER_EXACT, df),
        ]
        if spec.get("pm10_proxy"):
            keep_cols.extend(PM10_DECODER_EXACT)
    else:
        raise ValueError(f"Unknown feature_mode={spec.get('feature_mode')}")

    keep_cols = [c for c in dict.fromkeys(keep_cols) if c in df.columns]
    out = df[keep_cols].dropna().reset_index(drop=True)

    output_path = OUTPUT_DIR / "datasets" / f"{spec['name']}.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)

    numeric_cols = [
        c for c in out.columns if c not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(out[c])
    ]
    constant_cols = [
        c for c in numeric_cols
        if out[c].nunique(dropna=True) <= 1
    ]
    return str(output_path), {
        "feature_dataset_path": str(output_path),
        "feature_rows": int(len(out)),
        "feature_min_date": str(out["Data e Hora"].min()),
        "feature_max_date": str(out["Data e Hora"].max()),
        "feature_numeric_count": int(len(numeric_cols)),
        "feature_constant_count": int(len(constant_cols)),
        "feature_constant_cols": constant_cols,
        "feature_columns": keep_cols,
    }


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

    base_cfg = _compose_cfg(MODEL_STACK, "barra_feature_dataset_base", {})
    base_dataset_path = str(prepare_dataset_simple(base_cfg))

    rows_by_name = _load_existing_rows()
    ran_any = False
    for spec in VARIANTS:
        if selected_names and spec["name"] not in selected_names:
            continue
        ran_any = True
        run_name = spec["name"]
        dataset_path, dataset_summary = _build_feature_dataset(base_dataset_path, spec)
        cfg = _compose_cfg([*MODEL_STACK, *extra_overrides], run_name, spec)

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

            row = {
                "name": run_name,
                "family": spec["family"],
                "description": spec["description"],
                "run_id": run_id,
                "seed": int(cfg.seed),
                "decoder_exog_mode": str(cfg.model.decoder_exog_mode),
                "decoder_exog_allowlist_exact": list(cfg.model.get("decoder_exog_allowlist_exact", []) or []),
                "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
                **dataset_summary,
                **metrics,
                **analysis,
                **amplitude,
                **attention,
            }
            rows_by_name[run_name] = row

            per_run_dir = OUTPUT_DIR / run_name
            per_run_dir.mkdir(parents=True, exist_ok=True)
            _write_json(per_run_dir / "summary.json", row)
            print(
                json.dumps(
                    {
                        "name": run_name,
                        "run_id": run_id,
                        "features": row.get("feature_numeric_count"),
                        "constants": row.get("feature_constant_count"),
                        "mae": row.get("test/overall_mae"),
                        "rmse": row.get("test/overall_rmse"),
                        "r2": row.get("test/overall_r2"),
                        "mbe": row.get("test/overall_mbe"),
                        "peak35_mae": row.get("peak35_mae_recomputed"),
                        "h1_mae": row.get("horizon_1_mae"),
                        "h12_mae": row.get("horizon_12_mae"),
                        "h24_mae": row.get("horizon_24_mae"),
                    },
                    indent=2,
                    default=float,
                ),
                flush=True,
            )

        rows = list(rows_by_name.values())
        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT_DIR / "seq2seq_barra_feature_ablation_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_barra_feature_ablation_summary.json", rows)

    if not ran_any:
        raise SystemExit("No variants selected for execution.")
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_barra_feature_ablation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
