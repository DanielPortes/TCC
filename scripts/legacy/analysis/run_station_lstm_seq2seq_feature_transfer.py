from __future__ import annotations

import argparse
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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.legacy.analysis.run_seq2seq_barra_feature_ablation import _add_proxy, _time_columns  # noqa: E402
from scripts.legacy.analysis.run_seq2seq_barra_recent_ablation_suite import _prediction_metric_block  # noqa: E402
from scripts.legacy.analysis.run_seq2seq_improvement_suite import (  # noqa: E402
    _analyze_test_outputs,
    _best_checkpoint_epoch,
)
from scripts.legacy.analysis.run_seq2seq_imputation_ablation import (  # noqa: E402
    _dataset_quality_summary,
    _target_truth_analysis,
)
from scripts.legacy.analysis.run_seq2seq_root_cause_ablation import _amplitude_analysis  # noqa: E402
from src.data import processing  # noqa: E402
from src.data.imputation import impute_wide_fit_train_transform_all  # noqa: E402
from src.training.trainer import run_final_model_training  # noqa: E402


CONFIGS_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "station_lstm_seq2seq_feature_transfer_20260510"
EXPERIMENT_NAME = "Station_LSTM_Seq2Seq_Feature_Transfer_2026_05_10"
PM10_DECODER_EXACT = ["PM10_proxy_exante", "PM10_trend_exante"]
CONTEXT_FEATURE_COLUMNS = [
    "PM10",
    "PTS",
    "Monóxido de Carbono",
    "Temperatura",
    "Umidade Relativa",
    "Velocidade do Vento",
    "Direção do Vento",
    "Precipitação",
    "Radiação Solar",
    "Ozônio",
    "Dióxido de Enxofre",
    "Dióxido de Nitrogênio",
]

RAW_META_COLS = {
    "Municipio",
    "Estacao",
    "Ano",
    "Arquivo Origem",
    "Data.1",
    "Hora.1",
    "Média Horária",
}

STATIONS: dict[str, dict[str, Any]] = {
    "belo_horizonte_puc_sao_gabriel": {
        "label": "Belo Horizonte / Puc Sao Gabriel",
        "station_key": "Puc_Sao_Gabriel",
        "raw_path": PROJECT_ROOT / "data" / "OUTRAS_USINAS" / "consolidado-belo-horizonte-puc-sao-gabriel.csv",
        "start_date": "2019-01-01 00:00:00",
        "end_date": "2024-12-31 23:59:59",
    },
    "cmd_sapo": {
        "label": "Conceicao do Mato Dentro / Sapo",
        "station_key": "Sapo",
        "raw_path": PROJECT_ROOT / "data" / "OUTRAS_USINAS" / "consolidado-conceicao-do-mato-dentro-sapo.csv",
        "start_date": "2017-01-01 00:00:00",
        "end_date": "2020-12-31 23:59:59",
    },
    "congonhas_matriz": {
        "label": "Congonhas / Matriz",
        "station_key": "Matriz",
        "raw_path": PROJECT_ROOT / "data" / "OUTRAS_USINAS" / "consolidado-congonhas-matriz.csv",
        "start_date": "2017-06-28 00:00:00",
        "end_date": "2023-12-31 23:59:59",
    },
    "ibirite_cascata": {
        "label": "Ibirite / Cascata",
        "station_key": "Cascata",
        "raw_path": PROJECT_ROOT / "data" / "OUTRAS_USINAS" / "consolidado-ibirite-cascata.csv",
        "start_date": "2015-11-10 00:00:00",
        "end_date": "2023-12-31 23:59:59",
    },
    "ipatinga_cariru": {
        "label": "Ipatinga / Cariru",
        "station_key": "Cariru",
        "raw_path": PROJECT_ROOT / "data" / "OUTRAS_USINAS" / "consolidado-ipatinga-cariru.csv",
        "start_date": "2013-01-01 00:00:00",
        "end_date": "2024-12-31 23:59:59",
    },
    "rio_doce_estacao_principal": {
        "label": "Rio Doce / Estacao Principal",
        "station_key": "Estacao_Principal",
        "raw_path": PROJECT_ROOT / "data" / "OUTRAS_USINAS" / "consolidado-rio-doce-estacao-principal.csv",
        "start_date": "2020-01-01 00:00:00",
        "end_date": "2023-12-31 23:59:59",
    },
}

LSTM_DIRECT_CONFIG: dict[str, Any] = {
    "lr": 0.0025,
    "weight_decay": 1e-5,
    "dropout": 0.2,
    "hidden_dim": 256,
    "num_layers": 1,
    "pooling": "attention",
    "loss_config": {"type": "huber", "huber_delta": 1.0},
}

SEQ2SEQ_WINNER_CONFIG: dict[str, Any] = {
    "lr": 0.005,
    "weight_decay": 1e-6,
    "dropout": 0.25,
    "hidden_dim_encoder": 96,
    "hidden_dim_decoder": 96,
    "num_layers": 1,
    "input_attention_hidden_dim": 96,
    "horizon_embedding_dim": 24,
    "reset_decoder_state_each_step": True,
    "use_input_feeding": False,
    "attention_query_use_horizon": True,
    "attention_query_use_decoder_exog": True,
    "attention_group_mode": "lag_buckets",
    "attention_group_window": 2,
    "loss_config": {
        "type": "weighted_l1",
        "moderate_pollution_threshold": 15.0,
        "high_pollution_threshold": 35.0,
        "moderate_weight": 1.20,
        "high_weight": 1.10,
        "high_underestimate_factor": 1.50,
    },
    "aux_event": {
        "loss_weight": 0.04,
        "thresholds": [25.0, 35.0],
        "pos_weights": [2.0, 4.0],
        "hidden_dim": 64,
        "dropout": 0.10,
    },
}

SEQ2SEQ_HUBER_R2_CONFIG: dict[str, Any] = {
    **{k: v for k, v in SEQ2SEQ_WINNER_CONFIG.items() if k not in {"loss_config", "aux_event"}},
    "dropout": 0.20,
    "loss_config": {
        "type": "huber",
        "huber_delta": 1.0,
    },
    "aux_event": {
        "loss_weight": 0.0,
        "thresholds": [25.0, 35.0],
        "pos_weights": [2.0, 4.0],
        "hidden_dim": 64,
        "dropout": 0.10,
    },
}

SEQ2SEQ_MULTITARGET_AUX_CONFIG: dict[str, Any] = {
    **SEQ2SEQ_WINNER_CONFIG,
    "multi_target_aux": {
        "enabled": True,
        "target_exact": ["PM10", "PTS"],
        "loss_weight": 0.08,
        "loss_type": "huber",
        "huber_delta": 1.0,
        "head_hidden_dim": 96,
        "dropout": 0.10,
        "activation": "gelu",
        "log_per_target_metrics": True,
    },
}

SEQ2SEQ_MULTITARGET_AUX03_CONFIG: dict[str, Any] = {
    **SEQ2SEQ_WINNER_CONFIG,
    "multi_target_aux": {
        "enabled": True,
        "target_exact": ["PM10", "PTS"],
        "loss_weight": 0.03,
        "loss_type": "huber",
        "huber_delta": 1.0,
        "head_hidden_dim": 96,
        "dropout": 0.10,
        "activation": "gelu",
        "log_per_target_metrics": True,
    },
}

SEQ2SEQ_MULTITARGET_AUX128_CONFIG: dict[str, Any] = {
    **SEQ2SEQ_WINNER_CONFIG,
    "hidden_dim_encoder": 128,
    "hidden_dim_decoder": 128,
    "input_attention_hidden_dim": 128,
    "dropout": 0.20,
    "multi_target_aux": {
        "enabled": True,
        "target_exact": ["PM10", "PTS"],
        "loss_weight": 0.12,
        "loss_type": "huber",
        "huber_delta": 1.0,
        "head_hidden_dim": 128,
        "dropout": 0.10,
        "activation": "gelu",
        "log_per_target_metrics": True,
    },
}

SEQ2SEQ_PREV_STATE_FULL_EXOG_CONFIG: dict[str, Any] = {
    "lr": 0.0008,
    "weight_decay": 0.0001,
    "dropout": 0.15,
    "hidden_dim_encoder": 128,
    "hidden_dim_decoder": 128,
    "num_layers": 2,
    "attention_conditioning": "previous_state",
    "decoder_strategy": "autoregressive",
    "reset_decoder_state_each_step": False,
    "use_input_feeding": True,
    "horizon_embedding_dim": 0,
    "use_decoder_exog_gate": False,
    "attention_bias_mode": "none",
    "attention_group_mode": "none",
    "attention_query_use_horizon": False,
    "attention_query_use_decoder_exog": False,
    "loss_config": {
        "type": "default",
        "huber_delta": 1.0,
    },
    "aux_event": {
        "loss_weight": 0.0,
        "thresholds": [25.0, 35.0],
        "pos_weights": [2.0, 4.0],
        "hidden_dim": 64,
        "dropout": 0.10,
    },
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Direcao do Vento": "Direção do Vento",
        "Precipitacao": "Precipitação",
        "Radiacao Solar": "Radiação Solar",
        "Pressao Atmosferica": "Pressão Atmosférica",
    }
    out = df.copy()
    for src, dst in rename_map.items():
        if src in out.columns and dst not in out.columns:
            out = out.rename(columns={src: dst})
        elif src in out.columns and dst in out.columns:
            out = out.drop(columns=[src])
    return out


def _numeric_raw_frame(station: dict[str, Any]) -> pd.DataFrame:
    df = pd.read_csv(station["raw_path"])
    df = _normalize_columns(df)
    df["Data e Hora"] = pd.to_datetime(df["Data e Hora"], errors="coerce", format="mixed")
    df = df.dropna(subset=["Data e Hora"]).sort_values("Data e Hora")
    df = df[
        (df["Data e Hora"] >= pd.to_datetime(station["start_date"]))
        & (df["Data e Hora"] <= pd.to_datetime(station["end_date"]))
    ].copy()
    for col in df.columns:
        if col in {"Data e Hora", "Municipio", "Estacao", "Arquivo Origem", "Data.1", "Hora.1"}:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _split_dates_for_raw(df: pd.DataFrame) -> tuple[list[pd.Timestamp], list[pd.Timestamp], list[pd.Timestamp]]:
    unique_dates = sorted(pd.to_datetime(df["Data e Hora"].dropna().unique()))
    split_cfg = {
        "split_strategy": "ratio",
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "train_years": None,
        "val_years": None,
        "test_years": None,
    }
    return processing.resolve_holdout_split_dates(unique_dates, split_cfg=split_cfg, default_val_ratio=0.15, default_test_ratio=0.15)


def _select_top_correlated_columns(df: pd.DataFrame, top_k: int) -> tuple[list[str], pd.DataFrame]:
    train_dates, _, _ = _split_dates_for_raw(df)
    train = df[df["Data e Hora"].isin(train_dates)].copy()
    rows = []
    n_train = max(len(train), 1)
    for col in train.columns:
        if col in RAW_META_COLS or col in {"Data e Hora", "PM2.5", "PM10"}:
            continue
        if not pd.api.types.is_numeric_dtype(train[col]):
            continue
        valid = train[["PM2.5", col]].dropna()
        observed_pct = float(train[col].notna().mean() * 100.0)
        pair_pct = float(len(valid) / n_train * 100.0)
        if len(valid) < 500 or pair_pct < 10.0:
            continue
        pearson = float(valid["PM2.5"].corr(valid[col], method="pearson"))
        spearman = float(valid["PM2.5"].corr(valid[col], method="spearman"))
        if not np.isfinite(pearson):
            continue
        rows.append(
            {
                "column": col,
                "pair_count_train": int(len(valid)),
                "pair_pct_train": pair_pct,
                "observed_pct_train": observed_pct,
                "pearson_pm25_train": pearson,
                "spearman_pm25_train": spearman,
                "abs_pearson_pm25_train": abs(pearson),
            }
        )
    corr = pd.DataFrame(rows).sort_values(
        ["abs_pearson_pm25_train", "pair_pct_train"],
        ascending=[False, False],
    )
    selected = corr.head(top_k)["column"].tolist() if not corr.empty else []
    return selected, corr


def _base_training_cfg(
    model_name: str,
    station: dict[str, Any],
    model_key: str,
    decoder_exact: list[str],
    max_epochs: int,
    *,
    granularity: str,
    in_seq_len: int,
    out_seq_len: int,
    monitor: str,
):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name="base_config", overrides=[f"model={model_name}"])

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = "station_transfer"
    cfg.data_source = {
        "name": station["station_key"],
        "data_root": str(PROJECT_ROOT / "data"),
        "raw_files": {},
        "consolidated_raw_name": "",
        "imputed_csv_name": "",
        "use_cols": ["Data e Hora", "PM2.5", "PM10"],
        "target_col": "PM2.5",
        "estacoes": [station["station_key"]],
        "start_date": station["start_date"],
        "end_date": station["end_date"],
        "exclude_covid_period": False,
        "disable_cache": True,
    }
    cfg.experiment.name = f"seq_len_{in_seq_len}x{out_seq_len}_{granularity}_station_transfer"
    cfg.experiment.in_seq_len = int(in_seq_len)
    cfg.experiment.out_seq_len = int(out_seq_len)
    cfg.training.split_strategy = "ratio"
    cfg.training.train_years = None
    cfg.training.val_years = None
    cfg.training.test_years = None
    cfg.training.val_ratio = 0.15
    cfg.training.test_ratio = 0.15
    if granularity == "daily":
        cfg.training.batch_size_train = 256
        cfg.training.batch_size_val = 512
        cfg.training.batch_size_test = 512
    else:
        cfg.training.batch_size_train = 1024
        cfg.training.batch_size_val = 2048
        cfg.training.batch_size_test = 2048
    cfg.training.max_epochs_final = int(max_epochs)
    cfg.training.patience_final = 8 if max_epochs >= 30 else 4
    cfg.training.n_splits_validation = 1
    cfg.training.accumulate_grad_batches = 1
    cfg.training.dataset_device = "auto"
    cfg.training.enable_rich_progress = False
    cfg.training.enable_lr_monitor = False
    cfg.training.log_attention = False
    cfg.training.log_learning_curves = False
    cfg.training.log_test_artifacts = True
    cfg.training.log_test_artifacts_max_rows = 2_000_000
    if monitor == "rmse":
        cfg.training.monitor_metric_final = "val/rmse"
        cfg.training.monitor_mode_final = "min"
    else:
        cfg.training.monitor_metric_final = "val/mae"
        cfg.training.monitor_mode_final = "min"
    cfg.training.scheduler.enabled = True
    cfg.training.scheduler.warmup_epochs = 3
    if granularity == "daily":
        cfg.dataset.train_window_stride = 1
    elif model_key == "seq2seq_prev_state_full_exog":
        cfg.dataset.train_window_stride = 4
        cfg.training.accumulate_grad_batches = 2
        cfg.training.scheduler.warmup_epochs = 5
    else:
        cfg.dataset.train_window_stride = 2 if model_key.startswith("seq2seq") else 4
    cfg.dataset.eval_window_stride = 1
    cfg.dataset.freq = "D" if granularity == "daily" else "h"
    cfg.optimization.n_trials = 0
    cfg.optimization.max_epochs = 0
    cfg.baseline.enabled = False
    cfg.mlflow.experiment_name = EXPERIMENT_NAME
    cfg.ignore_imputed_target_for_loss = True
    cfg.ignore_imputed_target_for_metrics = True
    cfg.normalization.strategy = "station_train_only"

    if model_key == "lstm_direct":
        for key, value in LSTM_DIRECT_CONFIG.items():
            cfg.model[key] = value
        cfg.model.compile_model = False
        cfg.model.use_known_future_inputs = True
        cfg.model.known_future_mode = "strict_causal"
        cfg.model.known_future_allowlist_prefixes = ["sin_", "cos_"]
        cfg.model.known_future_allowlist_exact = list(decoder_exact)
    else:
        if model_key == "seq2seq_huber_r2":
            seq2seq_config = SEQ2SEQ_HUBER_R2_CONFIG
        elif model_key == "seq2seq_winner_multitarget_aux03":
            seq2seq_config = SEQ2SEQ_MULTITARGET_AUX03_CONFIG
        elif model_key == "seq2seq_winner_multitarget_aux":
            seq2seq_config = SEQ2SEQ_MULTITARGET_AUX_CONFIG
        elif model_key == "seq2seq_winner_multitarget_aux128":
            seq2seq_config = SEQ2SEQ_MULTITARGET_AUX128_CONFIG
        elif model_key == "seq2seq_prev_state_full_exog":
            seq2seq_config = SEQ2SEQ_PREV_STATE_FULL_EXOG_CONFIG
        else:
            seq2seq_config = SEQ2SEQ_WINNER_CONFIG
        for key, value in seq2seq_config.items():
            cfg.model[key] = value
        cfg.model.compile_model = False
        cfg.model.decoder_exog_mode = "known_future"
        if model_key == "seq2seq_winner_oracle_future":
            cfg.model.known_future_mode = "oracle_future"
            cfg.model.decoder_exog_allowlist_prefixes = None
            cfg.model.decoder_exog_allowlist_exact = None
        elif model_key == "seq2seq_prev_state_full_exog":
            cfg.model.decoder_exog_allowlist_prefixes = None
            cfg.model.decoder_exog_allowlist_exact = None
        else:
            cfg.model.decoder_exog_allowlist_prefixes = ["sin_", "cos_"]
            cfg.model.decoder_exog_allowlist_exact = list(decoder_exact)

    OmegaConf.set_struct(cfg, True)
    return cfg


def _aggregate_daily(
    df: pd.DataFrame,
    *,
    min_observed_fraction: float = 0.75,
) -> pd.DataFrame:
    out = df.copy()
    out["Data e Hora"] = pd.to_datetime(out["Data e Hora"]).dt.floor("D")
    numeric_cols = [
        col
        for col in out.columns
        if col not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(out[col])
    ]
    grouped = out.groupby(["Data e Hora", "Estacao"], as_index=False)
    daily = grouped[numeric_cols].mean()
    counts = grouped.size().rename(columns={"size": "hourly_rows"})
    daily = daily.merge(counts, on=["Data e Hora", "Estacao"], how="left")
    daily = daily[daily["hourly_rows"] >= int(24 * min_observed_fraction)].copy()
    for miss_col in [col for col in daily.columns if col.endswith("__miss")]:
        if miss_col == "PM2.5__miss":
            daily[miss_col] = (daily[miss_col].fillna(1.0) > (1.0 - min_observed_fraction)).astype(float)
        else:
            daily[miss_col] = daily[miss_col].fillna(1.0)
    return daily.drop(columns=["hourly_rows"]).sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)


def _add_proxy_with_lags(df: pd.DataFrame, source_col: str, prefix: str, *, lag_steps: int, trend_steps: int) -> None:
    grouped = df.groupby("Estacao", group_keys=False)[source_col]
    lagged = grouped.shift(lag_steps)
    trend_ref = grouped.shift(lag_steps + trend_steps)
    df[f"{prefix}_proxy_exante"] = lagged
    df[f"{prefix}_trend_exante"] = lagged - trend_ref


def _prepare_feature_dataset(
    *,
    station_name: str,
    station: dict[str, Any],
    feature_set: str,
    top_cols: list[str],
    granularity: str,
    proxy_lag_steps: int,
) -> tuple[Path, dict[str, Any]]:
    df_raw = _numeric_raw_frame(station)
    min_observed = 24 * 14 if granularity == "hourly" else 14
    available_context = [
        col
        for col in CONTEXT_FEATURE_COLUMNS
        if col in df_raw.columns and pd.to_numeric(df_raw[col], errors="coerce").notna().sum() >= min_observed
    ]
    selected_features = ["PM10"]
    if feature_set == "top_corr":
        selected_features.extend(top_cols)
    elif feature_set == "all_context":
        selected_features = available_context
    elif feature_set != "pm10":
        raise ValueError(f"Unknown feature_set={feature_set!r}")

    use_cols = ["Data e Hora", "PM2.5", *selected_features]
    use_cols = [col for col in dict.fromkeys(use_cols) if col in df_raw.columns]
    df = df_raw[use_cols].copy().drop_duplicates("Data e Hora", keep="last").sort_values("Data e Hora")
    df_wide = df.set_index("Data e Hora")
    train_dates, _, _ = _split_dates_for_raw(df)
    train_end = pd.Timestamp(train_dates[-1])
    imputed = impute_wide_fit_train_transform_all(
        df_wide=df_wide,
        method_name="linear",
        end_training_date=train_end,
        params={},
    ).df_imputed
    df_long = imputed.reset_index().rename(columns={"index": "Data e Hora"})
    df_long["Estacao"] = station["station_key"]
    df_long = processing.filter_dataframe_by_period(
        df_long,
        start_date=station["start_date"],
        end_date=station["end_date"],
        exclude_covid=False,
    )
    if granularity == "daily":
        df_long = _aggregate_daily(df_long)

    feature_cols = [col for col in selected_features if col in df_long.columns]
    df_features = processing.prepare_features(
        df=df_long,
        target_col="PM2.5",
        feature_cols=feature_cols,
        use_time_features=True,
        fourier_order=2,
        use_lag_24=False,
        use_physics_features=False,
        use_missingness_features=True,
        drop_constant_features=True,
    )
    proxy_source_cols = ["PM10"]
    if feature_set == "top_corr":
        proxy_source_cols.extend(top_cols)
    elif feature_set == "all_context":
        proxy_source_cols = selected_features
    for col in dict.fromkeys(proxy_source_cols):
        if col in df_features.columns:
            safe_prefix = col
            if granularity == "daily":
                _add_proxy_with_lags(
                    df_features,
                    col,
                    safe_prefix,
                    lag_steps=int(proxy_lag_steps),
                    trend_steps=3,
                )
            else:
                _add_proxy(df_features, col, safe_prefix)

    group_pos = df_features.groupby("Estacao").cumcount()
    warmup_rows = int(proxy_lag_steps) + 3 if granularity == "daily" else 48
    df_features = df_features[group_pos >= warmup_rows].copy()
    keep_cols = [
        "Data e Hora",
        "Estacao",
        "PM2.5",
        "PM2.5__miss",
        *_time_columns(df_features),
    ]
    kept_features = ["PM10"]
    if feature_set == "top_corr":
        kept_features.extend(top_cols)
    elif feature_set == "all_context":
        kept_features = selected_features
    for col in dict.fromkeys(kept_features):
        keep_cols.extend([col, f"{col}__miss", f"{col}_proxy_exante", f"{col}_trend_exante"])
    keep_cols = [col for col in dict.fromkeys(keep_cols) if col in df_features.columns]
    out = df_features[keep_cols].dropna().reset_index(drop=True)

    dataset_dir = OUTPUT_DIR / "datasets" / station_name / granularity
    dataset_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = (dataset_dir / f"{feature_set}.parquet").resolve()
    out.to_parquet(dataset_path, index=False)

    numeric_cols = [
        col for col in out.columns if col not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(out[col])
    ]
    summary = {
        "station_name": station_name,
        "station_label": station["label"],
        "feature_set": feature_set,
        "granularity": granularity,
        "proxy_lag_steps": int(proxy_lag_steps),
        "feature_dataset_path": str(dataset_path),
        "feature_rows": int(len(out)),
        "feature_min_date": str(out["Data e Hora"].min()) if len(out) else None,
        "feature_max_date": str(out["Data e Hora"].max()) if len(out) else None,
        "feature_numeric_count": int(len(numeric_cols)),
        "feature_columns": list(out.columns),
        "selected_context_columns": list(selected_features) if feature_set == "all_context" else [],
        "top_corr_columns": list(top_cols) if feature_set == "top_corr" else [],
        "decoder_exact": [col for col in keep_cols if col.endswith("_proxy_exante") or col.endswith("_trend_exante")],
        "pm25_missing_pct": float(out["PM2.5__miss"].mean() * 100.0) if "PM2.5__miss" in out else None,
        "pm10_missing_pct": float(out["PM10__miss"].mean() * 100.0) if "PM10__miss" in out else None,
    }
    return dataset_path, summary


def _split_summary(dataset_path: Path, cfg) -> dict[str, Any]:
    df = pd.read_parquet(dataset_path)
    train_dates, val_dates, test_dates = processing.resolve_holdout_split_dates(
        sorted(df["Data e Hora"].unique()),
        split_cfg=cfg.training,
        default_val_ratio=0.15,
        default_test_ratio=0.15,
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
        out[f"{split_name}_pm25_miss_pct"] = float(part["PM2.5__miss"].mean() * 100.0) if "PM2.5__miss" in part else None
        out[f"{split_name}_pm10_miss_pct"] = float(part["PM10__miss"].mean() * 100.0) if "PM10__miss" in part else None
    return out


def _download_outputs(client: MlflowClient, run_id: str, run_name: str) -> Path:
    dst_parent = OUTPUT_DIR / "artifacts" / run_name
    if dst_parent.exists():
        shutil.rmtree(dst_parent)
    dst_parent.mkdir(parents=True, exist_ok=True)
    return Path(client.download_artifacts(run_id, "test_outputs", str(dst_parent)))


def _attention_analysis(test_outputs_dir: Path) -> dict[str, Any]:
    path = test_outputs_dir / "attention_diagnostics.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {f"attention_{key}": value for key, value in payload.items()}


def _run_one(args: argparse.Namespace) -> dict[str, Any]:
    station = STATIONS[args.station]
    df_raw = _numeric_raw_frame(station)
    top_cols, corr = _select_top_correlated_columns(df_raw, top_k=args.top_k)
    station_dir = OUTPUT_DIR / args.station
    station_dir.mkdir(parents=True, exist_ok=True)
    corr.to_csv(station_dir / "train_correlations_pm25.csv", index=False)
    _write_json(
        station_dir / "selected_top_corr_columns.json",
        {"station": args.station, "top_k": args.top_k, "columns": top_cols},
    )

    dataset_path, dataset_summary = _prepare_feature_dataset(
        station_name=args.station,
        station=station,
        feature_set=args.feature_set,
        top_cols=top_cols,
        granularity=args.granularity,
        proxy_lag_steps=args.daily_out_seq_len if args.granularity == "daily" else 24,
    )
    decoder_exact = list(dataset_summary["decoder_exact"])
    model_name = "lstm_direct" if args.model == "lstm_direct" else "seq2seq_attention"
    max_epochs = args.max_epochs_direct if args.model == "lstm_direct" else args.max_epochs_seq2seq
    cfg = _base_training_cfg(
        model_name,
        station,
        args.model,
        decoder_exact,
        max_epochs=max_epochs,
        granularity=args.granularity,
        in_seq_len=args.daily_in_seq_len if args.granularity == "daily" else 48,
        out_seq_len=args.daily_out_seq_len if args.granularity == "daily" else 24,
        monitor=args.monitor,
    )
    dataset_summary.update(_split_summary(dataset_path, cfg))

    run_name = (
        f"{args.station}_{args.granularity}_{args.feature_set}_{args.model}"
        f"_mon_{args.monitor}_{cfg.experiment.in_seq_len}x{cfg.experiment.out_seq_len}"
    )
    run_summary_path = OUTPUT_DIR / run_name / "summary.json"
    if run_summary_path.exists() and not args.force:
        return json.loads(run_summary_path.read_text(encoding="utf-8"))

    db_dir = OUTPUT_DIR / "mlflow_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{(db_dir / f'{run_name}.db').resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=tracking_uri)

    work_dir = OUTPUT_DIR / "workdirs" / run_name
    work_dir.mkdir(parents=True, exist_ok=True)
    old_cwd = Path.cwd()
    os.chdir(work_dir)
    try:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(
                {
                    "suite": "station_lstm_seq2seq_feature_transfer",
                    "station": args.station,
                    "feature_set": args.feature_set,
                    "granularity": args.granularity,
                    "model_family": args.model,
                    "monitor": args.monitor,
                }
            )
            metrics = run_final_model_training(
                cfg=cfg,
                dataset_path=str(dataset_path),
                best_params={},
                parent_run_id=run.info.run_id,
            )
            artifact_dir = _download_outputs(client, run.info.run_id, run_name)
            row = {
                "name": run_name,
                "run_id": run.info.run_id,
                "tracking_uri": tracking_uri,
                "experiment_name": EXPERIMENT_NAME,
                "model": args.model,
                "model_name": model_name,
                "granularity": args.granularity,
                "monitor": args.monitor,
                "decoder_exog_mode": str(cfg.model.get("decoder_exog_mode", "")),
                "known_future_mode": str(cfg.model.get("known_future_mode", "")),
                "multi_target_aux_enabled": bool(cfg.model.get("multi_target_aux", {}).get("enabled", False)),
                "multi_target_aux_loss_weight": float(
                    cfg.model.get("multi_target_aux", {}).get("loss_weight", 0.0) or 0.0
                ),
                "decoder_exog_allowlist_prefixes": OmegaConf.to_container(
                    cfg.model.get("decoder_exog_allowlist_prefixes", None), resolve=True
                )
                if cfg.model.get("decoder_exog_allowlist_prefixes", None) is not None
                else None,
                "decoder_exog_allowlist_exact": OmegaConf.to_container(
                    cfg.model.get("decoder_exog_allowlist_exact", None), resolve=True
                )
                if cfg.model.get("decoder_exog_allowlist_exact", None) is not None
                else None,
                "in_seq_len": int(cfg.experiment.in_seq_len),
                "out_seq_len": int(cfg.experiment.out_seq_len),
                "max_epochs": int(max_epochs),
                "seed": int(cfg.seed),
                "best_checkpoint_epoch": _best_checkpoint_epoch(run.info.run_id, experiment_name=EXPERIMENT_NAME),
                "decoder_exact": decoder_exact,
                **dataset_summary,
                **metrics,
                **_analyze_test_outputs(artifact_dir),
                **_amplitude_analysis(artifact_dir),
                **_target_truth_analysis(str(dataset_path), artifact_dir),
                **_dataset_quality_summary(str(dataset_path)),
                **_prediction_metric_block(artifact_dir, "test"),
                **_attention_analysis(artifact_dir),
            }
    finally:
        os.chdir(old_cwd)

    run_summary_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(run_summary_path, row)
    _write_json(OUTPUT_DIR / f"{run_name}.json", row)
    return row


def _consolidate() -> pd.DataFrame:
    rows = []
    for path in OUTPUT_DIR.glob("*_*.json"):
        if path.name in {"seq2seq_reset_parallel_ablation_summary.json"}:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict) and payload.get("name") and payload.get("model"):
            rows.append(payload)
    for path in OUTPUT_DIR.glob("*/*/summary.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict) and payload.get("name") and payload.get("model"):
            rows.append(payload)
    dedup = {row["name"]: row for row in rows}
    df = pd.DataFrame(list(dedup.values()))
    if not df.empty:
        df.to_csv(OUTPUT_DIR / "station_lstm_seq2seq_feature_transfer_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "station_lstm_seq2seq_feature_transfer_summary.json", df.to_dict("records"))
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--station", choices=sorted(STATIONS), required=True)
    parser.add_argument("--feature-set", choices=["pm10", "top_corr", "all_context"], required=True)
    parser.add_argument(
        "--model",
        choices=[
            "lstm_direct",
            "seq2seq_winner",
            "seq2seq_winner_oracle_future",
            "seq2seq_winner_multitarget_aux03",
            "seq2seq_winner_multitarget_aux",
            "seq2seq_winner_multitarget_aux128",
            "seq2seq_huber_r2",
            "seq2seq_prev_state_full_exog",
        ],
        required=True,
    )
    parser.add_argument("--granularity", choices=["hourly", "daily"], default="hourly")
    parser.add_argument("--monitor", choices=["mae", "rmse"], default="rmse")
    parser.add_argument("--daily-in-seq-len", type=int, default=14)
    parser.add_argument("--daily-out-seq-len", type=int, default=7)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-epochs-direct", type=int, default=36)
    parser.add_argument("--max-epochs-seq2seq", type=int, default=48)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--consolidate-only", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TCC_SKIP_PLOT_PNG_EXPORT", "1")

    if args.consolidate_only:
        df = _consolidate()
        print(df.to_string(index=False) if not df.empty else "No rows found")
        return

    row = _run_one(args)
    df = _consolidate()
    cols = [
        "name",
        "station_label",
        "feature_set",
        "granularity",
        "model",
        "monitor",
        "in_seq_len",
        "out_seq_len",
        "test/overall_mae",
        "test/overall_rmse",
        "test/overall_r2",
        "peak35_mae_recomputed",
        "peak35_mbe_recomputed",
        "test/horizon_1_mae",
        "test/horizon_24_mae",
        "feature_numeric_count",
        "run_id",
    ]
    print(json.dumps({k: row.get(k) for k in cols if k in row}, indent=2, ensure_ascii=False, default=float))
    if not df.empty:
        print("\nSaved summary:", OUTPUT_DIR / "station_lstm_seq2seq_feature_transfer_summary.csv")


if __name__ == "__main__":
    main()
