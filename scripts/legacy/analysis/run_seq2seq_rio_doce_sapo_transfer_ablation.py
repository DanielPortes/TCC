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

from scripts.legacy.analysis.run_seq2seq_barra_feature_ablation import (  # noqa: E402
    COMMON_TRIM_STEPS,
    MODEL_STACK,
    PM10_DECODER_EXACT,
    _add_proxy,
    _time_columns,
)
from scripts.legacy.analysis.run_seq2seq_barra_recent_ablation_suite import (  # noqa: E402
    _attention_analysis,
    _prediction_metric_block,
    _split_summary,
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
from src.training.trainer import run_final_model_training  # noqa: E402


CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_pm25_rio_doce_estacao_principal_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_rio_doce_sapo_transfer_ablation_20260509"
EXPERIMENT_NAME = "Seq2Seq_Rio_Doce_Sapo_Transfer_Ablation_2026_05_09"
RAW_PATH = PROJECT_ROOT / "data" / "OUTRAS_USINAS" / "consolidado-rio-doce-estacao-principal.csv"

SAPO_BEST_REFERENCE = {
    "name": "sapo_best_clean_pm10_decoder_proxy",
    "dataset": "CMD Sapo",
    "run_id": "97d06e26e0e8432698a1619f17bcdab0",
    "experiment_name": "Seq2Seq_Feature_Set_Ablation_2026_05_08",
    "description": "Melhor seq2seq horario 48x24 comparavel no Sapo: clean PM2.5/PM10 + PM10 proxy/trend no decoder.",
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

USEFUL_RIO_ENCODER_COLS = [
    "Velocidade do Vento",
    "Direção do Vento",
    "Precipitação",
]
USEFUL_RIO_DECODER_EXACT = [
    "Velocidade do Vento_proxy_exante",
    "Velocidade do Vento_trend_exante",
    "Direção do Vento_proxy_exante",
    "Direção do Vento_trend_exante",
    "Precipitação_proxy_exante",
    "Precipitação_trend_exante",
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

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "sapo_best_pm10_proxy",
        "family": "sapo_transfer",
        "feature_mode": "pm10_proxy",
        "decoder_exact": PM10_DECODER_EXACT,
        "description": "Transfere o melhor contrato horario do Sapo: PM2.5/PM10, tempo/Fourier e PM10 proxy/trend no decoder.",
    },
    {
        "name": "rio_top4_encoder_pm10_proxy",
        "family": "rio_variables",
        "feature_mode": "top4_encoder_pm10_proxy",
        "decoder_exact": PM10_DECODER_EXACT,
        "description": "Adiciona as variaveis observadas do Rio Doce no encoder: vento, direcao e precipitacao; mantem PM10 proxy.",
    },
    {
        "name": "rio_top4_decoder_proxies",
        "family": "rio_variables",
        "feature_mode": "top4_decoder_proxies",
        "decoder_exact": [*PM10_DECODER_EXACT, *USEFUL_RIO_DECODER_EXACT],
        "description": "Adiciona proxies causais lag24/trend das variaveis locais tambem no decoder.",
    },
    {
        "name": "rio_top4_no_pm10_proxy",
        "family": "pm10_proxy_ablation",
        "feature_mode": "top4_no_pm10_proxy",
        "decoder_exact": [],
        "description": "Mantem as variaveis locais no encoder, mas remove PM10 proxy/trend do decoder.",
    },
]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Direcao do Vento": "Direção do Vento",
        "Precipitacao": "Precipitação",
        "Radiacao Solar": "Radiação Solar",
        "Pressao Atmosferica": "Pressão Atmosférica",
    }
    for src, dst in rename_map.items():
        if src in df.columns and dst not in df.columns:
            df = df.rename(columns={src: dst})
    return df


def _raw_profile() -> dict[str, Any]:
    df = pd.read_csv(RAW_PATH)
    df = _normalize_columns(df)
    df["Data e Hora"] = pd.to_datetime(df["Data e Hora"], errors="coerce")
    df = df.sort_values("Data e Hora")
    period = df[(df["Data e Hora"] >= "2020-01-01") & (df["Data e Hora"] <= "2024-12-31 23:59:59")].copy()
    value_cols = [c for c in period.columns if c != "Data e Hora"]
    for col in value_cols:
        period[col] = pd.to_numeric(period[col], errors="coerce")

    availability_rows = []
    for col in value_cols:
        availability_rows.append(
            {
                "column": col,
                "observed_count": int(period[col].notna().sum()),
                "observed_pct": float(period[col].notna().mean() * 100.0),
                "nunique": int(period[col].nunique(dropna=True)),
            }
        )
    availability = pd.DataFrame(availability_rows).sort_values(
        ["observed_pct", "column"], ascending=[False, True]
    )

    corr_rows = []
    for col in value_cols:
        if col == "PM2.5":
            continue
        valid = period[["PM2.5", col]].dropna()
        if len(valid) < 200:
            continue
        corr_rows.append(
            {
                "column": col,
                "pair_count": int(len(valid)),
                "pearson_pm25": float(valid["PM2.5"].corr(valid[col], method="pearson")),
                "spearman_pm25": float(valid["PM2.5"].corr(valid[col], method="spearman")),
            }
        )
    correlations = pd.DataFrame(corr_rows)
    if not correlations.empty:
        correlations = correlations.assign(abs_pearson=correlations["pearson_pm25"].abs()).sort_values(
            "abs_pearson", ascending=False
        )

    yearly_rows = []
    period["year"] = period["Data e Hora"].dt.year
    for year, group in period.groupby("year"):
        row = {"year": int(year), "rows": int(len(group))}
        for col in ["PM2.5", "PM10", *USEFUL_RIO_ENCODER_COLS]:
            if col in group.columns:
                row[f"{col}_observed_pct"] = float(group[col].notna().mean() * 100.0)
        yearly_rows.append(row)
    yearly = pd.DataFrame(yearly_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    availability.to_csv(OUTPUT_DIR / "rio_doce_raw_availability_2020_2024_requested.csv", index=False)
    correlations.to_csv(OUTPUT_DIR / "rio_doce_raw_correlations_2020_2024_requested.csv", index=False)
    yearly.to_csv(OUTPUT_DIR / "rio_doce_raw_yearly_availability.csv", index=False)

    useful_availability = availability[availability["observed_pct"] > 0.0].to_dict(orient="records")
    return {
        "raw_path": str(RAW_PATH),
        "raw_rows": int(len(df)),
        "raw_min_date": str(df["Data e Hora"].min()),
        "raw_max_date": str(df["Data e Hora"].max()),
        "requested_period_rows": int(len(period)),
        "requested_period_min_date": str(period["Data e Hora"].min()),
        "requested_period_max_date": str(period["Data e Hora"].max()),
        "useful_availability": useful_availability,
        "correlations": correlations.to_dict(orient="records"),
        "yearly_availability": yearly.to_dict(orient="records"),
    }


def _compose_cfg(variant_name: str, spec: dict[str, Any]):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=[*BASE_OVERRIDES, *MODEL_STACK])
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = variant_name
    cfg.model.decoder_exog_allowlist_exact = list(spec.get("decoder_exact", []) or [])
    OmegaConf.set_struct(cfg, True)
    return cfg


def _existing(cols: list[str], df: pd.DataFrame) -> list[str]:
    return [col for col in cols if col in df.columns]


def _build_feature_dataset(base_dataset_path: str, spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    df = pd.read_parquet(base_dataset_path).sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    _add_proxy(df, "PM10", "PM10")
    if "PM10__miss" in df.columns:
        df["PM10_proxy_source_miss"] = df.groupby("Estacao", group_keys=False)["PM10__miss"].shift(24)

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
    ]

    mode = str(spec["feature_mode"])
    if mode in {"top4_encoder_pm10_proxy", "top4_decoder_proxies", "top4_no_pm10_proxy"}:
        keep_cols.extend(_existing(USEFUL_RIO_ENCODER_COLS, df))
        keep_cols.extend(_existing([f"{col}__miss" for col in USEFUL_RIO_ENCODER_COLS], df))
    if mode in {"pm10_proxy", "top4_encoder_pm10_proxy", "top4_decoder_proxies"}:
        keep_cols.extend(PM10_DECODER_EXACT)
    if mode == "top4_decoder_proxies":
        keep_cols.extend(_existing(USEFUL_RIO_DECODER_EXACT, df))
    if mode not in {"pm10_proxy", "top4_encoder_pm10_proxy", "top4_decoder_proxies", "top4_no_pm10_proxy"}:
        raise ValueError(f"Unknown feature_mode={mode!r}")

    keep_cols = [col for col in dict.fromkeys(keep_cols) if col in df.columns]
    out = df[keep_cols].dropna().reset_index(drop=True)
    output_path = OUTPUT_DIR / "datasets" / f"{spec['name']}.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)

    numeric_cols = [
        col for col in out.columns if col not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(out[col])
    ]
    constant_cols = [col for col in numeric_cols if out[col].nunique(dropna=True) <= 1]
    summary: dict[str, Any] = {
        "dataset": "Rio Doce / Estacao Principal",
        "feature_dataset_path": str(output_path),
        "feature_rows": int(len(out)),
        "feature_min_date": str(out["Data e Hora"].min()) if len(out) else None,
        "feature_max_date": str(out["Data e Hora"].max()) if len(out) else None,
        "feature_numeric_count": int(len(numeric_cols)),
        "feature_constant_count": int(len(constant_cols)),
        "feature_constant_cols": constant_cols,
        "feature_columns": keep_cols,
    }
    for col in ["PM2.5", "PM10", *USEFUL_RIO_ENCODER_COLS]:
        miss_col = f"{col}__miss"
        if miss_col in out.columns:
            summary[f"{col}_missing_pct"] = float(out[miss_col].mean() * 100.0)
    return str(output_path), summary


def _run_variant(
    *,
    client: MlflowClient,
    cfg,
    spec: dict[str, Any],
    dataset_path: str,
    dataset_summary: dict[str, Any],
) -> dict[str, Any]:
    run_name = spec["name"]
    with mlflow.start_run(run_name=run_name) as run:
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params={},
            parent_run_id=run.info.run_id,
        )
        artifact_dir = _artifact_test_outputs_dir(
            client=client,
            run_id=run.info.run_id,
            dst_dir=_artifact_cache_dir(OUTPUT_DIR, run_name),
        )
        row = {
            "name": run_name,
            "family": spec["family"],
            "description": spec["description"],
            "run_id": run.info.run_id,
            "seed": int(cfg.seed),
            "decoder_exog_allowlist_exact": list(cfg.model.get("decoder_exog_allowlist_exact", []) or []),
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


def _comparison_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [{**SAPO_BEST_REFERENCE, "family": "reference", "feature_mode": "sapo_best"}]
    sorted_rows = sorted(
        rows,
        key=lambda row: float(row.get("test/overall_mae", float("inf")) or float("inf")),
    )
    for row in sorted_rows:
        copied = dict(row)
        for key, value in SAPO_BEST_REFERENCE.items():
            if key.startswith("test/") and isinstance(value, (int, float)):
                rio_value = copied.get(key)
                if isinstance(rio_value, (int, float)) and np.isfinite(rio_value):
                    copied[f"delta_vs_sapo_{key.replace('/', '_')}"] = float(rio_value - value)
        out.append(copied)
    return out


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


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    profile = _raw_profile()
    _write_json(OUTPUT_DIR / "rio_doce_raw_profile.json", profile)
    print(json.dumps({
        "raw_min_date": profile["raw_min_date"],
        "raw_max_date": profile["raw_max_date"],
        "useful_availability": profile["useful_availability"][:6],
        "top_correlations": profile["correlations"][:6],
    }, indent=2, ensure_ascii=False), flush=True)

    selected_names = {
        name.strip()
        for name in os.environ.get("RIO_ABLATIONS", "").split(",")
        if name.strip()
    }
    force = os.environ.get("FORCE_RIO_ABLATIONS", "0") == "1"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    base_cfg = _compose_cfg("rio_doce_dataset_base", VARIANTS[0])
    base_dataset_path = str(prepare_dataset_simple(base_cfg))

    rows_by_name = _load_existing_rows()
    for spec in VARIANTS:
        run_name = spec["name"]
        if selected_names and run_name not in selected_names:
            continue
        if not force and run_name in rows_by_name:
            print(f"Skipping existing {run_name}", flush=True)
            continue

        cfg = _compose_cfg(run_name, spec)
        dataset_path, dataset_summary = _build_feature_dataset(base_dataset_path, spec)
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
                    "feature_numeric_count": dataset_summary["feature_numeric_count"],
                    "pm25_missing_pct": dataset_summary.get("PM2.5_missing_pct"),
                    "pm10_missing_pct": dataset_summary.get("PM10_missing_pct"),
                    "test_pm25_miss_pct": dataset_summary.get("test_pm25_miss_pct"),
                    "split_test_min_date": dataset_summary.get("split_test_min_date"),
                    "split_test_max_date": dataset_summary.get("split_test_max_date"),
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )

        row = _run_variant(
            client=client,
            cfg=cfg,
            spec=spec,
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
        )
        rows_by_name[run_name] = row

        per_run_dir = OUTPUT_DIR / run_name
        per_run_dir.mkdir(parents=True, exist_ok=True)
        _write_json(per_run_dir / "summary.json", row)
        print(
            json.dumps(
                {
                    "name": run_name,
                    "run_id": row.get("run_id"),
                    "mae": row.get("test/overall_mae"),
                    "rmse": row.get("test/overall_rmse"),
                    "mape": row.get("test/overall_mape"),
                    "wape": row.get("test_wape"),
                    "r2": row.get("test/overall_r2"),
                    "h1_mae": row.get("test/horizon_1_mae"),
                    "h12_mae": row.get("test/horizon_12_mae"),
                    "h24_mae": row.get("test/horizon_24_mae"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                },
                indent=2,
                default=float,
                ensure_ascii=False,
            ),
            flush=True,
        )

        rows = list(rows_by_name.values())
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / "seq2seq_rio_doce_sapo_transfer_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_rio_doce_sapo_transfer_summary.json", rows)
        comparison = _comparison_rows(rows)
        pd.DataFrame(comparison).to_csv(
            OUTPUT_DIR / "seq2seq_rio_doce_vs_sapo_best_comparison.csv", index=False
        )
        _write_json(OUTPUT_DIR / "seq2seq_rio_doce_vs_sapo_best_comparison.json", comparison)

    rows = list(rows_by_name.values())
    comparison = _comparison_rows(rows)
    pd.DataFrame(comparison).to_csv(OUTPUT_DIR / "seq2seq_rio_doce_vs_sapo_best_comparison.csv", index=False)
    _write_json(OUTPUT_DIR / "seq2seq_rio_doce_vs_sapo_best_comparison.json", comparison)
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_rio_doce_sapo_transfer_summary.csv'}", flush=True)
    print(f"Saved comparison to {OUTPUT_DIR / 'seq2seq_rio_doce_vs_sapo_best_comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
