#!/usr/bin/env python3
"""
EDA aligned with the current TCC training split.

This script intentionally complements the older EDA artifacts. It uses the
current config period and holdout strategy, then checks what changes for model
training when train/validation/test are full calendar cycles.

Outputs:
- docs/generated/current_split_eda/*.csv
- docs/generated/current_split_eda/plots/*.png
- docs/generated/current_split_eda/CURRENT_SPLIT_EDA_SUMMARY.md
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.imputation import filter_wide_by_period, impute_wide_fit_train_transform_all
from src.data.processing import prepare_features, resolve_holdout_split_dates


OUTPUT_DIR = PROJECT_ROOT / "docs" / "generated" / "current_split_eda"
PLOTS_DIR = OUTPUT_DIR / "plots"

FOURIER_PERIODS = [6, 12, 24, 168, 8760]
FOURIER_ORDERS = list(range(0, 9))
EVENT_THRESHOLDS = [15.0, 25.0, 35.0, 50.0]
AUTOCORR_LAGS = [1, 3, 6, 12, 24, 48, 72, 168, 336]
NAIVE_HORIZONS = [1, 6, 12, 24]
METEO_LAGS = [0, 1, 3, 6, 12, 24]


def _cfg_get(cfg, key: str, default=None):
    if cfg is None:
        return default
    try:
        return cfg.get(key, default)
    except AttributeError:
        return getattr(cfg, key, default)


def _load_yaml(rel_path: str) -> DictConfig:
    return OmegaConf.load(PROJECT_ROOT / rel_path)


def load_effective_configs() -> tuple[DictConfig, DictConfig, DictConfig, DictConfig]:
    base = _load_yaml("configs/base_config.yaml")
    data_source = _load_yaml("configs/data_source/default_source.yaml")
    period = _load_yaml("configs/period/consolidated.yaml")
    feature_set = _load_yaml("configs/feature_set/fs_lag.yaml")

    period_overrides = {}
    for key in ("start_date", "end_date", "exclude_covid_period"):
        if period.get(key, None) is not None:
            period_overrides[key] = period.get(key)
    if period_overrides:
        data_source = OmegaConf.merge(data_source, OmegaConf.create(period_overrides))
    return base, data_source, period, feature_set


def parse_wide_column(col: str, stations: Iterable[str]) -> tuple[str, str] | None:
    base_col = str(col)
    is_miss = False
    if base_col.endswith("__miss"):
        base_col = base_col[:-6]
        is_miss = True
    for station in sorted(stations, key=len, reverse=True):
        suffix = f"_{station}"
        if base_col.endswith(suffix):
            variable = base_col[: -len(suffix)]
            if not variable:
                return None
            if is_miss:
                variable = f"{variable}__miss"
            return variable, station
    return None


def wide_to_long(df_wide: pd.DataFrame, stations: Iterable[str]) -> pd.DataFrame:
    df_reset = df_wide.reset_index()
    if "Data e Hora" not in df_reset.columns:
        df_reset = df_reset.rename(columns={df_reset.columns[0]: "Data e Hora"})
    df_reset["Data e Hora"] = pd.to_datetime(df_reset["Data e Hora"])

    parsed_cols: list[tuple[str, str]] = []
    usable_cols: list[str] = []
    for col in df_reset.columns:
        if col == "Data e Hora":
            continue
        parsed = parse_wide_column(col, stations)
        if parsed is None:
            continue
        usable_cols.append(col)
        parsed_cols.append(parsed)

    if not usable_cols:
        raise ValueError("No station-suffixed columns found in wide dataframe.")

    values = df_reset[usable_cols].copy()
    values.columns = pd.MultiIndex.from_tuples(parsed_cols, names=["Variavel", "Estacao"])
    values.index = df_reset["Data e Hora"]
    out = values.stack(level="Estacao", future_stack=True).reset_index()
    out = out.sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    return out


def assign_split(df: pd.DataFrame, train_end: pd.Timestamp, val_end: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["Data e Hora"])
    out["split"] = np.where(ts <= train_end, "train", np.where(ts <= val_end, "val", "test"))
    return out


def split_date_frame(
    dates_by_split: dict[str, list[pd.Timestamp]],
    in_seq_len: int,
    out_seq_len: int,
) -> pd.DataFrame:
    rows = []
    for split_name, dates in dates_by_split.items():
        idx = pd.DatetimeIndex(dates)
        rows.append(
            {
                "split": split_name,
                "start": idx.min(),
                "end": idx.max(),
                "timestamps": len(idx),
                "months_present": ",".join(str(m) for m in sorted(idx.month.unique())),
                "n_months": int(idx.month.nunique()),
                "expected_windows_per_station": max(0, len(idx) - in_seq_len - out_seq_len + 1),
                "in_seq_len": int(in_seq_len),
                "out_seq_len": int(out_seq_len),
            }
        )
    return pd.DataFrame(rows)


def nan_run_table(df_long_split: pd.DataFrame, value_cols: list[str], target_only: bool = False) -> pd.DataFrame:
    rows = []
    cols = ["PM2.5"] if target_only else value_cols
    for (station, split_name), g in df_long_split.groupby(["Estacao", "split"], sort=False):
        g = g.sort_values("Data e Hora")
        for col in cols:
            if col not in g.columns:
                continue
            s = g[col]
            mask = s.isna()
            groups = mask.ne(mask.shift()).cumsum()
            sizes = mask.groupby(groups).sum()
            is_nan = mask.groupby(groups).first()
            lengths = sizes[(is_nan) & (sizes > 0)].astype(int)
            max_start = pd.NaT
            max_end = pd.NaT
            if not lengths.empty:
                max_group = lengths.idxmax()
                gap_dates = g.loc[groups == max_group, "Data e Hora"]
                max_start = gap_dates.min()
                max_end = gap_dates.max()
            rows.append(
                {
                    "Estacao": station,
                    "split": split_name,
                    "feature": col,
                    "rows": int(len(s)),
                    "missing_hours": int(mask.sum()),
                    "missing_pct": float(mask.mean() * 100.0),
                    "gap_count": int(len(lengths)),
                    "gap_max_h": int(lengths.max()) if not lengths.empty else 0,
                    "gap_max_start": max_start,
                    "gap_max_end": max_end,
                    "gap_mean_h": float(lengths.mean()) if not lengths.empty else 0.0,
                    "gap_median_h": float(lengths.median()) if not lengths.empty else 0.0,
                }
            )
    return pd.DataFrame(rows)


def distribution_by_split(df_long_split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (station, split_name), g in df_long_split.groupby(["Estacao", "split"], sort=False):
        s = g["PM2.5"].dropna()
        rows.append(
            {
                "Estacao": station,
                "split": split_name,
                "observed_hours": int(len(s)),
                "observed_pct": float(len(s) * 100.0 / max(1, len(g))),
                "mean": float(s.mean()) if len(s) else np.nan,
                "std": float(s.std()) if len(s) else np.nan,
                "median": float(s.median()) if len(s) else np.nan,
                "p75": float(s.quantile(0.75)) if len(s) else np.nan,
                "p90": float(s.quantile(0.90)) if len(s) else np.nan,
                "p95": float(s.quantile(0.95)) if len(s) else np.nan,
                "p99": float(s.quantile(0.99)) if len(s) else np.nan,
                "max": float(s.max()) if len(s) else np.nan,
                "skew": float(s.skew()) if len(s) > 2 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def distribution_shift(df_long_split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for station, g_station in df_long_split.groupby("Estacao", sort=False):
        train = g_station[g_station["split"] == "train"]["PM2.5"].dropna()
        if len(train) < 10:
            continue
        train_mean = float(train.mean())
        train_std = float(train.std())
        train_p95 = float(train.quantile(0.95))
        train_p99 = float(train.quantile(0.99))
        for split_name in ("val", "test"):
            s = g_station[g_station["split"] == split_name]["PM2.5"].dropna()
            if len(s) < 10:
                continue
            ks = ks_2samp(train.to_numpy(), s.to_numpy())
            rows.append(
                {
                    "Estacao": station,
                    "split": split_name,
                    "train_observed_hours": int(len(train)),
                    "split_observed_hours": int(len(s)),
                    "mean_delta_vs_train": float(s.mean() - train_mean),
                    "std_ratio_vs_train": float(s.std() / train_std) if train_std > 0 else np.nan,
                    "p95_delta_vs_train": float(s.quantile(0.95) - train_p95),
                    "p99_delta_vs_train": float(s.quantile(0.99) - train_p99),
                    "ks_stat_vs_train": float(ks.statistic),
                    "ks_pvalue_vs_train": float(ks.pvalue),
                }
            )
    return pd.DataFrame(rows)


def event_prevalence(df_long_split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (station, split_name), g in df_long_split.groupby(["Estacao", "split"], sort=False):
        s = g["PM2.5"].dropna()
        for threshold in EVENT_THRESHOLDS:
            rows.append(
                {
                    "Estacao": station,
                    "split": split_name,
                    "threshold": threshold,
                    "observed_hours": int(len(s)),
                    "event_hours": int((s >= threshold).sum()),
                    "event_pct_observed": float((s >= threshold).mean() * 100.0) if len(s) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def peak_profiles(df_long_split: pd.DataFrame, threshold: float = 35.0) -> pd.DataFrame:
    df = df_long_split.copy()
    df = df[df["PM2.5"].notna()].copy()
    df["hour"] = df["Data e Hora"].dt.hour
    df["month"] = df["Data e Hora"].dt.month
    rows = []
    for group_cols in (["hour"], ["month"]):
        profile_name = group_cols[0]
        for keys, g in df.groupby(["Estacao", "split"] + group_cols, sort=False):
            station, split_name, bucket = keys
            s = g["PM2.5"]
            rows.append(
                {
                    "profile": profile_name,
                    "Estacao": station,
                    "split": split_name,
                    profile_name: int(bucket),
                    "observed_hours": int(len(s)),
                    "mean_pm25": float(s.mean()),
                    "p95_pm25": float(s.quantile(0.95)),
                    "event_pct_ge_35": float((s >= threshold).mean() * 100.0),
                }
            )
    return pd.DataFrame(rows)


def autocorrelation_table(df_long_split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (station, split_name), g in df_long_split.groupby(["Estacao", "split"], sort=False):
        s = g.sort_values("Data e Hora").set_index("Data e Hora")["PM2.5"]
        for lag in AUTOCORR_LAGS:
            pair = pd.concat([s, s.shift(lag)], axis=1).dropna()
            rows.append(
                {
                    "Estacao": station,
                    "split": split_name,
                    "lag_h": int(lag),
                    "pairs": int(len(pair)),
                    "autocorr": float(pair.iloc[:, 0].corr(pair.iloc[:, 1])) if len(pair) > 10 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def naive_baselines(
    df_wide_raw: pd.DataFrame,
    df_wide_imputed: pd.DataFrame,
    stations: list[str],
    train_end: pd.Timestamp,
    val_end: pd.Timestamp,
) -> pd.DataFrame:
    rows = []
    for station in stations:
        col = f"PM2.5_{station}"
        if col not in df_wide_raw.columns or col not in df_wide_imputed.columns:
            continue
        observed = df_wide_raw[col]
        imputed = df_wide_imputed[col]
        split_by_ts = pd.Series(index=df_wide_raw.index, dtype=object)
        split_by_ts.loc[df_wide_raw.index <= train_end] = "train"
        split_by_ts.loc[(df_wide_raw.index > train_end) & (df_wide_raw.index <= val_end)] = "val"
        split_by_ts.loc[df_wide_raw.index > val_end] = "test"

        for split_name in ("val", "test"):
            split_mask = split_by_ts == split_name
            for horizon in NAIVE_HORIZONS:
                candidate_dates = df_wide_raw.index[split_mask]
                y_true = observed.loc[candidate_dates]
                valid_target = y_true.notna()
                for baseline_name, lag in (
                    ("last_available_at_issue", horizon),
                    ("same_hour_previous_day", 24),
                    ("same_hour_previous_week", 168),
                ):
                    y_pred = imputed.shift(lag).loc[candidate_dates]
                    valid = valid_target & y_pred.notna()
                    if valid.any():
                        err = y_pred[valid] - y_true[valid]
                        mae = float(np.abs(err).mean())
                        rmse = float(np.sqrt(np.square(err).mean()))
                        mbe = float(err.mean())
                    else:
                        mae = rmse = mbe = np.nan
                    rows.append(
                        {
                            "Estacao": station,
                            "split": split_name,
                            "horizon_h": int(horizon),
                            "baseline": baseline_name,
                            "n_eval": int(valid.sum()),
                            "mae": mae,
                            "rmse": rmse,
                            "mbe": mbe,
                        }
                    )
    return pd.DataFrame(rows)


def cross_station_lag_corr(df_wide_raw: pd.DataFrame, stations: list[str]) -> pd.DataFrame:
    rows = []
    for target_station in stations:
        target_col = f"PM2.5_{target_station}"
        if target_col not in df_wide_raw.columns:
            continue
        y = df_wide_raw[target_col]
        for peer_station in stations:
            if peer_station == target_station:
                continue
            peer_col = f"PM2.5_{peer_station}"
            if peer_col not in df_wide_raw.columns:
                continue
            x = df_wide_raw[peer_col]
            for lag in range(-24, 25):
                # Positive lag means peer value at t-lag is tested as a causal lead.
                pair = pd.concat([y, x.shift(lag)], axis=1).dropna()
                rows.append(
                    {
                        "target_station": target_station,
                        "peer_station": peer_station,
                        "peer_lag_h": int(lag),
                        "pairs": int(len(pair)),
                        "corr": float(pair.iloc[:, 0].corr(pair.iloc[:, 1])) if len(pair) > 100 else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def meteo_lag_correlations(df_wide_raw: pd.DataFrame, stations: list[str], train_end: pd.Timestamp) -> pd.DataFrame:
    candidate_features = [
        "PM10",
        "Monóxido de Carbono",
        "Ozônio",
        "Dióxido de Enxofre",
        "Dióxido de Nitrogênio",
        "Temperatura",
        "Umidade Relativa",
        "Velocidade do Vento",
        "Direção do Vento",
        "Precipitação",
        "Radiação Solar",
        "Pressão Atmosférica",
    ]
    rows = []
    train = df_wide_raw[df_wide_raw.index <= train_end]
    for station in stations:
        y_col = f"PM2.5_{station}"
        if y_col not in train.columns:
            continue
        y = train[y_col]
        for feature in candidate_features:
            x_col = f"{feature}_{station}"
            if x_col not in train.columns:
                continue
            x = train[x_col]
            for lag in METEO_LAGS:
                pair = pd.concat([y, x.shift(lag)], axis=1).dropna()
                rows.append(
                    {
                        "Estacao": station,
                        "feature": feature,
                        "feature_lag_h": int(lag),
                        "pairs": int(len(pair)),
                        "corr": float(pair.iloc[:, 0].corr(pair.iloc[:, 1])) if len(pair) > 100 else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def _fourier_design_matrix(timestamps: pd.Series, order: int) -> np.ndarray:
    ts = pd.to_datetime(timestamps)
    t_hours = (ts - pd.Timestamp("2015-01-01")).dt.total_seconds().to_numpy() / 3600.0
    cols = [np.ones_like(t_hours)]
    for period in FOURIER_PERIODS:
        n_harmonics = min(order, period // 2)
        for harm in range(1, n_harmonics + 1):
            omega = 2.0 * np.pi * harm * t_hours / float(period)
            cols.append(np.sin(omega))
            cols.append(np.cos(omega))
    return np.column_stack(cols)


def fourier_order_eval(df_long_split: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eval_rows = []
    rec_rows = []
    for station, g_station in df_long_split.groupby("Estacao", sort=False):
        g_station = g_station[g_station["PM2.5"].notna()].sort_values("Data e Hora")
        data_by_split = {split: g_station[g_station["split"] == split] for split in ("train", "val", "test")}
        if any(g.empty for g in data_by_split.values()):
            continue
        for order in FOURIER_ORDERS:
            x_train = _fourier_design_matrix(data_by_split["train"]["Data e Hora"], order)
            y_train = data_by_split["train"]["PM2.5"].to_numpy(dtype=float)
            beta, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)
            for split_name in ("train", "val", "test"):
                x = _fourier_design_matrix(data_by_split[split_name]["Data e Hora"], order)
                y = data_by_split[split_name]["PM2.5"].to_numpy(dtype=float)
                pred = x @ beta
                mae = float(np.mean(np.abs(pred - y)))
                rmse = float(np.sqrt(np.mean(np.square(pred - y))))
                eval_rows.append(
                    {
                        "Estacao": station,
                        "order": int(order),
                        "split": split_name,
                        "n_eval": int(len(y)),
                        "mae": mae,
                        "rmse": rmse,
                    }
                )

        station_eval = pd.DataFrame([r for r in eval_rows if r["Estacao"] == station])
        val_curve = station_eval[station_eval["split"] == "val"].sort_values("order")
        best_idx = val_curve["rmse"].idxmin()
        best_order = int(val_curve.loc[best_idx, "order"])
        best_rmse = float(val_curve.loc[best_idx, "rmse"])
        within = val_curve[val_curve["rmse"] <= best_rmse * 1.02]
        rec_rows.append(
            {
                "Estacao": station,
                "best_order_val_rmse": best_order,
                "best_val_rmse": best_rmse,
                "min_order_within_2pct_val_rmse": int(within["order"].min()),
            }
        )
    return pd.DataFrame(eval_rows), pd.DataFrame(rec_rows)


def window_observation_coverage(
    df_processed_split: pd.DataFrame,
    in_seq_len: int,
    out_seq_len: int,
    target_col: str = "PM2.5",
) -> pd.DataFrame:
    rows = []
    miss_col = f"{target_col}__miss"
    total_window = in_seq_len + out_seq_len
    for (station, split_name), g in df_processed_split.groupby(["Estacao", "split"], sort=False):
        g = g.sort_values("Data e Hora").reset_index(drop=True)
        if len(g) < total_window or miss_col not in g.columns:
            rows.append(
                {
                    "Estacao": station,
                    "split": split_name,
                    "windows": 0,
                    "all_future_observed_pct": np.nan,
                    "any_future_imputed_pct": np.nan,
                    "zero_future_observed_pct": np.nan,
                    "mean_future_observed_pct": np.nan,
                    "peak_future_window_pct_ge_35": np.nan,
                }
            )
            continue
        dates = pd.to_datetime(g["Data e Hora"]).to_numpy(dtype="datetime64[ns]")
        target_missing = g[miss_col].to_numpy(dtype=float) >= 0.5
        target = g[target_col].to_numpy(dtype=float)
        expected_delta = np.timedelta64(total_window - 1, "h")
        observed_counts = []
        peak_windows = []
        for start in range(0, len(g) - total_window + 1):
            if dates[start + total_window - 1] - dates[start] != expected_delta:
                continue
            future_slice = slice(start + in_seq_len, start + in_seq_len + out_seq_len)
            observed_mask = ~target_missing[future_slice]
            observed_counts.append(int(observed_mask.sum()))
            peak_windows.append(bool(np.any(observed_mask & (target[future_slice] >= 35.0))))
        counts = np.asarray(observed_counts, dtype=float)
        rows.append(
            {
                "Estacao": station,
                "split": split_name,
                "windows": int(len(counts)),
                "all_future_observed_pct": float((counts == out_seq_len).mean() * 100.0) if len(counts) else np.nan,
                "any_future_imputed_pct": float((counts < out_seq_len).mean() * 100.0) if len(counts) else np.nan,
                "zero_future_observed_pct": float((counts == 0).mean() * 100.0) if len(counts) else np.nan,
                "mean_future_observed_pct": float(counts.mean() * 100.0 / out_seq_len) if len(counts) else np.nan,
                "peak_future_window_pct_ge_35": float(np.mean(peak_windows) * 100.0) if peak_windows else np.nan,
            }
        )
    return pd.DataFrame(rows)


def processed_feature_audit(df_processed: pd.DataFrame, target_col: str) -> pd.DataFrame:
    numeric_cols = [
        c for c in df_processed.columns
        if c not in ("Data e Hora", "Estacao") and pd.api.types.is_numeric_dtype(df_processed[c])
    ]
    rows = []
    groups = {
        "target": [c for c in numeric_cols if c == target_col],
        "missing_flags": [c for c in numeric_cols if c.endswith("__miss")],
        "time_raw": [c for c in numeric_cols if c in ("hour", "day_of_week", "month")],
        "fourier": [c for c in numeric_cols if c.startswith(("sin_", "cos_"))],
        "target_lag_roll": [c for c in numeric_cols if c.startswith(f"{target_col}_") and not c.endswith("__miss")],
        "physics": [
            c for c in numeric_cols
            if c in {"wind_u", "wind_v", "ventilation_index", "is_raining", "rain_accum_3h", "temp_change_3h"}
        ],
        "causal_proxies": [c for c in numeric_cols if c.endswith(("_proxy_exante", "_trend_exante"))],
    }
    used = set().union(*[set(v) for v in groups.values()])
    groups["raw_numeric_or_other"] = [c for c in numeric_cols if c not in used]
    for group_name, cols in groups.items():
        rows.append(
            {
                "feature_group": group_name,
                "n_features": int(len(cols)),
                "examples": ", ".join(cols[:12]),
            }
        )
    rows.append(
        {
            "feature_group": "total_numeric",
            "n_features": int(len(numeric_cols)),
            "examples": "",
        }
    )
    return pd.DataFrame(rows)


def plot_distribution(df_long_split: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, station in zip(axes, sorted(df_long_split["Estacao"].unique())):
        d = df_long_split[df_long_split["Estacao"] == station]
        bins = np.linspace(0, max(60, min(150, d["PM2.5"].quantile(0.995))), 45)
        for split_name in ("train", "val", "test"):
            s = d[d["split"] == split_name]["PM2.5"].dropna()
            ax.hist(s, bins=bins, density=True, histtype="step", linewidth=1.8, label=split_name)
        ax.set_title(f"{station}: distribuicao PM2.5 observada")
        ax.set_xlabel("PM2.5")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("densidade")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "pm25_distribution_by_split.png", dpi=180)
    plt.close(fig)


def plot_profiles(df_long_split: pd.DataFrame) -> None:
    df = df_long_split[df_long_split["PM2.5"].notna()].copy()
    df["hour"] = df["Data e Hora"].dt.hour
    df["month"] = df["Data e Hora"].dt.month
    for bucket, x_values, file_name in (
        ("hour", range(24), "pm25_hourly_profile_by_split.png"),
        ("month", range(1, 13), "pm25_monthly_profile_by_split.png"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        for ax, station in zip(axes, sorted(df["Estacao"].unique())):
            d = df[df["Estacao"] == station]
            for split_name in ("train", "val", "test"):
                profile = d[d["split"] == split_name].groupby(bucket)["PM2.5"].mean().reindex(x_values)
                ax.plot(profile.index, profile.values, marker="o", label=split_name)
            ax.set_title(f"{station}: media por {bucket}")
            ax.set_xlabel(bucket)
            ax.grid(True, alpha=0.25)
        axes[0].set_ylabel("PM2.5 medio")
        axes[1].legend()
        plt.tight_layout()
        fig.savefig(PLOTS_DIR / file_name, dpi=180)
        plt.close(fig)


def plot_event_monthly(df_long_split: pd.DataFrame) -> None:
    df = df_long_split[df_long_split["PM2.5"].notna()].copy()
    df["month"] = df["Data e Hora"].dt.month
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, station in zip(axes, sorted(df["Estacao"].unique())):
        d = df[df["Estacao"] == station]
        for split_name in ("train", "val", "test"):
            profile = (
                d[d["split"] == split_name]
                .groupby("month")["PM2.5"]
                .apply(lambda s: float((s >= 35.0).mean() * 100.0))
                .reindex(range(1, 13))
            )
            ax.plot(profile.index, profile.values, marker="o", label=split_name)
        ax.set_title(f"{station}: eventos PM2.5 >= 35 por mes")
        ax.set_xlabel("mes")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("% de horas observadas")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "event_rate_ge35_by_month_split.png", dpi=180)
    plt.close(fig)


def plot_naive_baselines(naive_df: pd.DataFrame) -> None:
    if naive_df.empty:
        return
    selected = naive_df[(naive_df["split"] == "val") & (naive_df["baseline"] == "last_available_at_issue")]
    fig, ax = plt.subplots(figsize=(9, 5))
    for station, d in selected.groupby("Estacao"):
        ax.plot(d["horizon_h"], d["mae"], marker="o", label=station)
    ax.set_title("Baseline persistencia: MAE em validacao")
    ax.set_xlabel("horizonte (h)")
    ax.set_ylabel("MAE")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "naive_persistence_val_mae.png", dpi=180)
    plt.close(fig)


def plot_cross_station_lag(corr_df: pd.DataFrame) -> None:
    if corr_df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    for key, d in corr_df.groupby(["target_station", "peer_station"]):
        label = f"{key[1]} -> {key[0]}"
        d = d.sort_values("peer_lag_h")
        ax.plot(d["peer_lag_h"], d["corr"], label=label)
    ax.axvline(0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Correlacao cruzada PM2.5 entre estacoes")
    ax.set_xlabel("lag do par (h); positivo = par no passado")
    ax.set_ylabel("correlacao")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "cross_station_lag_correlation.png", dpi=180)
    plt.close(fig)


def plot_window_coverage(window_df: pd.DataFrame) -> None:
    if window_df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"{r.Estacao}-{r.split}" for r in window_df.itertuples()]
    values = window_df["mean_future_observed_pct"].to_numpy(dtype=float)
    ax.bar(labels, values)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% medio de alvos futuros observados por janela")
    ax.set_title("Cobertura observada nas janelas 48x24")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "window_observation_coverage.png", dpi=180)
    plt.close(fig)


def save_summary(
    split_meta: pd.DataFrame,
    gap_target: pd.DataFrame,
    dist: pd.DataFrame,
    shift: pd.DataFrame,
    events: pd.DataFrame,
    autocorr: pd.DataFrame,
    naive: pd.DataFrame,
    cross_corr: pd.DataFrame,
    meteo_corr: pd.DataFrame,
    fourier_rec: pd.DataFrame,
    window_cov: pd.DataFrame,
    feature_audit: pd.DataFrame,
    config_info: dict,
) -> None:
    lines: list[str] = []
    lines.append("# EDA do Split Atual\n")
    lines.append("## Configuracao")
    lines.append(f"- Periodo: `{config_info['start_date']}` ate `{config_info['end_date']}`")
    lines.append(
        "- Split: "
        f"train `{config_info['train_start']}` -> `{config_info['train_end']}`, "
        f"val `{config_info['val_start']}` -> `{config_info['val_end']}`, "
        f"test `{config_info['test_start']}` -> `{config_info['test_end']}`"
    )
    lines.append(f"- Imputacao para features: `{config_info['imputation_method']}` fitada ate `{config_info['train_end']}`")
    lines.append(f"- Janela do modelo: `{config_info['in_seq_len']} -> {config_info['out_seq_len']}` horas")

    lines.append("\n## Ciclo completo")
    for row in split_meta.itertuples(index=False):
        ok = "sim" if row.n_months == 12 else "nao"
        lines.append(f"- {row.split}: {row.timestamps} timestamps, 12 meses completos: {ok}.")

    lines.append("\n## Principais achados")
    if not gap_target.empty:
        worst_gap = gap_target.sort_values("gap_max_h", ascending=False).iloc[0]
        lines.append(
            "- Maior lacuna bruta de PM2.5: "
            f"{int(worst_gap['gap_max_h'])}h em {worst_gap['Estacao']} ({worst_gap['split']}), "
            f"de `{worst_gap['gap_max_start']}` a `{worst_gap['gap_max_end']}`."
        )
    if not events.empty:
        ge35 = events[events["threshold"] == 35.0].sort_values("event_pct_observed", ascending=False)
        if not ge35.empty:
            row = ge35.iloc[0]
            lines.append(
                "- Maior prevalencia de eventos PM2.5 >= 35: "
                f"{row['event_pct_observed']:.2f}% em {row['Estacao']} ({row['split']})."
            )
    if not shift.empty:
        row = shift.sort_values("ks_stat_vs_train", ascending=False).iloc[0]
        lines.append(
            "- Maior drift de distribuicao vs treino por KS: "
            f"{row['Estacao']} ({row['split']}), KS={row['ks_stat_vs_train']:.3f}, "
            f"delta p95={row['p95_delta_vs_train']:.2f}."
        )
    if not window_cov.empty:
        row = window_cov.sort_values("mean_future_observed_pct").iloc[0]
        lines.append(
            "- Pior cobertura de alvo observado nas janelas: "
            f"{row['Estacao']} ({row['split']}), media={row['mean_future_observed_pct']:.1f}%."
        )
    if not autocorr.empty:
        ac24 = autocorr[(autocorr["split"] == "train") & (autocorr["lag_h"] == 24)]
        if not ac24.empty:
            desc = ", ".join(f"{r.Estacao}={r.autocorr:.3f}" for r in ac24.itertuples())
            lines.append(f"- Autocorrelacao de 24h no treino: {desc}.")
    if not cross_corr.empty:
        causal = cross_corr[(cross_corr["peer_lag_h"] > 0) & cross_corr["corr"].notna()].copy()
        if not causal.empty:
            row = causal.loc[causal["corr"].abs().idxmax()]
            lines.append(
                "- Melhor correlacao causal entre estacoes: "
                f"{row['peer_station']} -> {row['target_station']} com lag {int(row['peer_lag_h'])}h, "
                f"corr={row['corr']:.3f}."
            )
    if not naive.empty:
        val_last = naive[(naive["split"] == "val") & (naive["baseline"] == "last_available_at_issue")]
        if not val_last.empty:
            best = val_last.sort_values("mae").iloc[0]
            worst = val_last.sort_values("mae", ascending=False).iloc[0]
            lines.append(
                "- Baseline de persistencia em validacao fica entre "
                f"MAE={best['mae']:.2f} ({best['Estacao']}, h={int(best['horizon_h'])}) e "
                f"MAE={worst['mae']:.2f} ({worst['Estacao']}, h={int(worst['horizon_h'])})."
            )
    if not fourier_rec.empty:
        recs = ", ".join(
            f"{r.Estacao}: ordem {int(r.min_order_within_2pct_val_rmse)}"
            for r in fourier_rec.itertuples()
        )
        lines.append(f"- Fourier isolado sugere ordem parcimoniosa dentro de 2% do melhor: {recs}.")

    lines.append("\n## Implicacoes para treinamento")
    lines.append(
        "- Mantenha `calendar_year` para a avaliacao final, mas faca HPO com folds que tambem respeitem blocos anuais "
        "ou avalie explicitamente a estabilidade por ano; walk-forward fracionado dentro de 2016-2019 ainda pode "
        "misturar ciclos incompletos."
    )
    lines.append(
        "- Como `ignore_imputed_target_for_loss/metrics` esta ativo, a cobertura observada por janela deve entrar no "
        "relatorio e na interpretacao das metricas, principalmente quando houver lacunas longas em validacao/teste."
    )
    lines.append(
        "- Use as tabelas de baselines ingenuos como piso obrigatorio por horizonte; modelo neural que nao ganha de "
        "`last_available_at_issue` ou `same_hour_previous_day` no mesmo horizonte precisa ser revisado."
    )
    lines.append(
        "- Correlacoes causais de meteorologia e entre estacoes devem virar features com lag/proxy. Evite usar variaveis "
        "do mesmo timestamp futuro no decoder, exceto harmonicos temporais e proxies ex-ante."
    )
    lines.append(
        "- Se eventos >=35 forem raros em algum split, prefira selecao por metricas estratificadas e sampler "
        "`station_future_regime_balanced`/`station_peak_balanced` em vez de otimizar apenas MAE medio."
    )

    lines.append("\n## Artefatos")
    lines.append("- CSVs: `docs/generated/current_split_eda/*.csv`")
    lines.append("- Graficos: `docs/generated/current_split_eda/plots/*.png`")
    lines.append("- Auditoria de features: `processed_feature_audit.csv`")

    (OUTPUT_DIR / "CURRENT_SPLIT_EDA_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    base_cfg, data_cfg, _period_cfg, feature_cfg = load_effective_configs()
    stations = list(data_cfg.estacoes)
    target_col = str(data_cfg.target_col)
    in_seq_len = int(_cfg_get(base_cfg.get("experiment", {}), "in_seq_len", 48))
    out_seq_len = int(_cfg_get(base_cfg.get("experiment", {}), "out_seq_len", 24))
    # base_config uses a defaults entry for experiment; load the concrete config.
    exp_cfg = _load_yaml("configs/experiment/seq_len_24h.yaml")
    in_seq_len = int(exp_cfg.in_seq_len)
    out_seq_len = int(exp_cfg.out_seq_len)

    data_path = PROJECT_ROOT / data_cfg.data_root / data_cfg.consolidated_raw_name
    df_wide_raw = pd.read_csv(data_path, index_col=0, parse_dates=True).sort_index()
    df_wide_raw = filter_wide_by_period(
        df_wide_raw,
        start_date=data_cfg.start_date,
        end_date=data_cfg.end_date,
        exclude_covid=bool(data_cfg.exclude_covid_period),
    )

    unique_dates = sorted(pd.to_datetime(df_wide_raw.index.unique()))
    train_dates, val_dates, test_dates = resolve_holdout_split_dates(unique_dates, split_cfg=base_cfg.training)
    train_end = pd.to_datetime(train_dates[-1])
    val_end = pd.to_datetime(val_dates[-1])

    imputation_method = "linear"
    imputation_result = impute_wide_fit_train_transform_all(
        df_wide=df_wide_raw,
        method_name=imputation_method,
        end_training_date=train_end,
        params={},
    )
    df_wide_imputed = imputation_result.df_imputed

    df_long_raw = wide_to_long(df_wide_raw, stations)
    df_long_imputed = wide_to_long(df_wide_imputed, stations)
    df_long_raw_split = assign_split(df_long_raw, train_end=train_end, val_end=val_end)
    df_long_imputed_split = assign_split(df_long_imputed, train_end=train_end, val_end=val_end)

    feature_cols = list(data_cfg.use_cols)
    df_processed = prepare_features(
        df=df_long_imputed,
        target_col=target_col,
        feature_cols=feature_cols,
        use_time_features=bool(feature_cfg.get("use_time_features", False)),
        fourier_order=int(feature_cfg.get("fourier_order", 0)),
        use_lag_24=bool(feature_cfg.get("use_lag_24", False)),
        use_physics_features=bool(feature_cfg.get("use_physics_features", False)),
        use_multistation_context=bool(feature_cfg.get("use_multistation_context", False)),
        use_missingness_features=bool(feature_cfg.get("use_missingness_features", False)),
        use_causal_meteo_proxies=bool(feature_cfg.get("use_causal_meteo_proxies", False)),
        causal_proxy_lag_hours=int(feature_cfg.get("causal_proxy_lag_hours", 24)),
        causal_proxy_short_lag_hours=int(feature_cfg.get("causal_proxy_short_lag_hours", 1)),
        causal_proxy_trend_lag_hours=int(feature_cfg.get("causal_proxy_trend_lag_hours", 3)),
        causal_proxy_columns=feature_cfg.get("causal_proxy_columns", None),
        use_history_compaction=bool(feature_cfg.get("use_history_compaction", False)),
        history_compaction_window=int(feature_cfg.get("history_compaction_window", 168)),
        history_compaction_block=int(feature_cfg.get("history_compaction_block", 6)),
        history_compaction_columns=feature_cfg.get("history_compaction_columns", None),
        leakage_check=False,
    )
    df_processed["Data e Hora"] = pd.to_datetime(df_processed["Data e Hora"])
    df_processed_split = assign_split(df_processed, train_end=train_end, val_end=val_end)

    value_cols = [c for c in data_cfg.use_cols if c not in ("Data e Hora", "Estacao")]
    split_meta = split_date_frame(
        {"train": train_dates, "val": val_dates, "test": test_dates},
        in_seq_len=in_seq_len,
        out_seq_len=out_seq_len,
    )
    gap_target = nan_run_table(df_long_raw_split, value_cols=value_cols, target_only=True)
    gap_features = nan_run_table(df_long_raw_split, value_cols=value_cols, target_only=False)
    dist = distribution_by_split(df_long_raw_split)
    shift = distribution_shift(df_long_raw_split)
    events = event_prevalence(df_long_raw_split)
    profiles = peak_profiles(df_long_raw_split)
    autocorr = autocorrelation_table(df_long_raw_split)
    naive = naive_baselines(df_wide_raw, df_wide_imputed, stations, train_end=train_end, val_end=val_end)
    cross_corr = cross_station_lag_corr(
        df_wide_raw[df_wide_raw.index <= train_end],
        stations=stations,
    )
    meteo_corr = meteo_lag_correlations(df_wide_raw, stations=stations, train_end=train_end)
    fourier_eval, fourier_rec = fourier_order_eval(df_long_raw_split)
    window_cov = window_observation_coverage(df_processed_split, in_seq_len, out_seq_len, target_col)
    feature_audit = processed_feature_audit(df_processed, target_col)

    split_meta.to_csv(OUTPUT_DIR / "split_metadata.csv", index=False)
    gap_target.to_csv(OUTPUT_DIR / "raw_pm25_gap_stats_by_split.csv", index=False)
    gap_features.to_csv(OUTPUT_DIR / "raw_feature_gap_stats_by_split.csv", index=False)
    dist.to_csv(OUTPUT_DIR / "pm25_distribution_by_split_observed.csv", index=False)
    shift.to_csv(OUTPUT_DIR / "distribution_shift_vs_train.csv", index=False)
    events.to_csv(OUTPUT_DIR / "event_prevalence_by_split.csv", index=False)
    profiles.to_csv(OUTPUT_DIR / "peak_event_profiles.csv", index=False)
    autocorr.to_csv(OUTPUT_DIR / "autocorrelation_by_split.csv", index=False)
    naive.to_csv(OUTPUT_DIR / "naive_baseline_by_split_horizon.csv", index=False)
    cross_corr.to_csv(OUTPUT_DIR / "cross_station_lag_correlation.csv", index=False)
    meteo_corr.to_csv(OUTPUT_DIR / "meteo_lag_correlations_train.csv", index=False)
    fourier_eval.to_csv(OUTPUT_DIR / "fourier_terms_eval_current_split.csv", index=False)
    fourier_rec.to_csv(OUTPUT_DIR / "fourier_recommendation_current_split.csv", index=False)
    window_cov.to_csv(OUTPUT_DIR / "window_observation_coverage.csv", index=False)
    feature_audit.to_csv(OUTPUT_DIR / "processed_feature_audit.csv", index=False)

    config_info = {
        "start_date": str(data_cfg.start_date),
        "end_date": str(data_cfg.end_date),
        "train_start": str(pd.to_datetime(train_dates[0])),
        "train_end": str(train_end),
        "val_start": str(pd.to_datetime(val_dates[0])),
        "val_end": str(val_end),
        "test_start": str(pd.to_datetime(test_dates[0])),
        "test_end": str(pd.to_datetime(test_dates[-1])),
        "imputation_method": imputation_method,
        "in_seq_len": in_seq_len,
        "out_seq_len": out_seq_len,
        "stations": stations,
        "feature_set": OmegaConf.to_container(feature_cfg, resolve=True),
    }
    (OUTPUT_DIR / "eda_config_snapshot.json").write_text(
        json.dumps(config_info, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    plot_distribution(df_long_raw_split)
    plot_profiles(df_long_raw_split)
    plot_event_monthly(df_long_raw_split)
    plot_naive_baselines(naive)
    plot_cross_station_lag(cross_corr)
    plot_window_coverage(window_cov)

    save_summary(
        split_meta=split_meta,
        gap_target=gap_target,
        dist=dist,
        shift=shift,
        events=events,
        autocorr=autocorr,
        naive=naive,
        cross_corr=cross_corr,
        meteo_corr=meteo_corr,
        fourier_rec=fourier_rec,
        window_cov=window_cov,
        feature_audit=feature_audit,
        config_info=config_info,
    )

    print(f"EDA atual concluida: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
