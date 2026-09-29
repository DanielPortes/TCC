#!/usr/bin/env python3
"""
Etapa 2 do estudo de TCC:
- EDA por split temporal (train/val/test) para Ibirité (Cascata + Piratininga)
- análise de gaps/missing/spikes
- sazonalidade diária/semanal/mensal/anual/sazonal
- estudo de sensibilidade de termos de Fourier

Saídas:
- docs/generated/stage2_eda/*.csv
- docs/generated/stage2_eda/*.png
- docs/generated/stage2_eda/STAGE2_EDA_SUMMARY.md
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.imputation import filter_wide_by_period, impute_wide_fit_train_transform_all
from src.data.processing import prepare_features


DATA_ROOT = Path("data/ibirite")
RAW_FILES = {
    "Cascata": "estacoes/cascata_consolidado.csv",
    "Piratininga": "estacoes/piratininga_consolidado.csv",
}
USE_COLS = [
    "Data e Hora",
    "PM2.5",
    "PM10",
    "Monóxido de Carbono",
    "Temperatura",
    "Umidade Relativa",
    "Velocidade do Vento",
    "Direção do Vento",
    "Precipitação",
    "Pressão Atmosférica",
    "Radiação Solar",
    "Ozônio",
    "Dióxido de Enxofre",
    "Dióxido de Nitrogênio",
]
TARGET_COL = "PM2.5"
START_DATE = "2015-11-10 09:00:00"
END_DATE = "2020-12-31 23:00:00"
IMPUTATION_METHOD = "linear"

# Alinhado ao fs_lag atual do projeto.
FEATURE_CONFIG = {
    "use_time_features": True,
    "fourier_order": 2,
    "use_lag_24": True,
    "use_missingness_features": True,
}

FOURIER_PERIODS = [6, 12, 24, 168, 8760]
FOURIER_ORDERS_TO_TEST = list(range(0, 9))  # 0..8

OUTPUT_DIR = Path("docs/generated/stage2_eda")
PLOTS_DIR = OUTPUT_DIR / "plots"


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


def load_station_long() -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for station, rel_path in RAW_FILES.items():
        path = DATA_ROOT / rel_path
        df = pd.read_csv(path, low_memory=False)
        df = _normalize_columns(df)
        for col in USE_COLS:
            if col not in df.columns and col != "Data e Hora":
                df[col] = np.nan
        keep_cols = [c for c in USE_COLS if c in df.columns]
        df = df[keep_cols].copy()
        df["Data e Hora"] = pd.to_datetime(df["Data e Hora"], errors="coerce", format="mixed")
        df = df[df["Data e Hora"].notna()].copy()
        df["Estacao"] = station
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    return out


def long_to_wide(df_long: pd.DataFrame) -> pd.DataFrame:
    value_cols = [c for c in USE_COLS if c != "Data e Hora" and c in df_long.columns]
    df_wide = (
        df_long
        .pivot(index="Data e Hora", columns="Estacao", values=value_cols)
        .sort_index()
    )
    df_wide.columns = ["{}_{}".format(var, st) for var, st in df_wide.columns]
    df_wide = df_wide.reindex(sorted(df_wide.columns), axis=1)
    return df_wide


def wide_to_long(df_wide: pd.DataFrame, stations: Iterable[str]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for station in stations:
        suffix = f"_{station}"
        station_cols = [c for c in df_wide.columns if c.endswith(suffix)]
        if not station_cols:
            continue
        df_station = df_wide[station_cols].copy()
        renamed = {c: c[: -len(suffix)] for c in station_cols}
        df_station = df_station.rename(columns=renamed)
        df_station["Data e Hora"] = df_wide.index
        df_station["Estacao"] = station
        frames.append(df_station)
    out = pd.concat(frames, ignore_index=True)
    out["Data e Hora"] = pd.to_datetime(out["Data e Hora"])
    out = out.sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    return out


def infer_end_training_date(df_wide_filtered: pd.DataFrame) -> pd.Timestamp:
    unique_dates = sorted(df_wide_filtered.index.unique())
    n_test_dates = int(len(unique_dates) * 0.15)
    if n_test_dates <= 0 or len(unique_dates) <= n_test_dates:
        raise ValueError("Dataset muito pequeno para inferir end_training_date.")
    return pd.to_datetime(unique_dates[-(n_test_dates + 1)])


@dataclass
class SplitDates:
    train_dates: np.ndarray
    val_dates: np.ndarray
    test_dates: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def compute_train_val_test_dates(df_processed: pd.DataFrame) -> SplitDates:
    unique_dates = sorted(df_processed["Data e Hora"].unique())
    n_test = int(len(unique_dates) * 0.15)
    n_val = int(len(unique_dates) * 0.15)
    if n_test <= 0 or n_val <= 0 or len(unique_dates) <= (n_test + n_val):
        raise ValueError("Split train/val/test inválido para o tamanho de dados disponível.")

    train_dates = np.array(unique_dates[: -(n_test + n_val)])
    val_dates = np.array(unique_dates[-(n_test + n_val): -n_test])
    test_dates = np.array(unique_dates[-n_test:])

    return SplitDates(
        train_dates=train_dates,
        val_dates=val_dates,
        test_dates=test_dates,
        train_start=pd.to_datetime(train_dates.min()),
        train_end=pd.to_datetime(train_dates.max()),
        val_start=pd.to_datetime(val_dates.min()),
        val_end=pd.to_datetime(val_dates.max()),
        test_start=pd.to_datetime(test_dates.min()),
        test_end=pd.to_datetime(test_dates.max()),
    )


def assign_split_by_dates(df: pd.DataFrame, split: SplitDates) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["Data e Hora"])
    out["split"] = np.where(
        ts <= split.train_end,
        "train",
        np.where(ts <= split.val_end, "val", "test"),
    )
    return out


def nan_run_lengths(series: pd.Series) -> np.ndarray:
    mask = series.isna()
    if not mask.any():
        return np.array([], dtype=int)
    groups = mask.ne(mask.shift()).cumsum()
    run_sizes = mask.groupby(groups).sum()
    run_is_nan = mask.groupby(groups).first()
    lengths = run_sizes[(run_is_nan) & (run_sizes > 0)]
    return lengths.to_numpy(dtype=int)


def split_missing_gap_stats(df_raw_long_split: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    target_rows: List[Dict[str, float]] = []
    feature_rows: List[Dict[str, float]] = []
    feature_cols = [c for c in USE_COLS if c != "Data e Hora"]

    for (station, split_name), g in df_raw_long_split.groupby(["Estacao", "split"], sort=False):
        g = g.sort_values("Data e Hora")
        if g.empty:
            continue
        split_start = g["Data e Hora"].min()
        split_end = g["Data e Hora"].max()
        full_index = pd.date_range(split_start, split_end, freq="h")
        missing_timestamps = int(len(full_index.difference(pd.DatetimeIndex(g["Data e Hora"]))))

        s = g[TARGET_COL]
        lengths = nan_run_lengths(s)
        target_rows.append(
            {
                "Estacao": station,
                "split": split_name,
                "rows": int(len(g)),
                "missing_timestamps": missing_timestamps,
                "pm25_missing_hours": int(s.isna().sum()),
                "pm25_missing_pct": float(s.isna().mean() * 100.0),
                "pm25_gap_count": int(len(lengths)),
                "pm25_gap_max_h": int(lengths.max()) if len(lengths) else 0,
                "pm25_gap_mean_h": float(lengths.mean()) if len(lengths) else 0.0,
                "pm25_gap_median_h": float(np.median(lengths)) if len(lengths) else 0.0,
            }
        )

        for col in feature_cols:
            if col not in g.columns:
                continue
            c = g[col]
            c_lengths = nan_run_lengths(c)
            feature_rows.append(
                {
                    "Estacao": station,
                    "split": split_name,
                    "feature": col,
                    "missing_hours": int(c.isna().sum()),
                    "missing_pct": float(c.isna().mean() * 100.0),
                    "gap_count": int(len(c_lengths)),
                    "gap_max_h": int(c_lengths.max()) if len(c_lengths) else 0,
                    "gap_mean_h": float(c_lengths.mean()) if len(c_lengths) else 0.0,
                }
            )

    return pd.DataFrame(target_rows), pd.DataFrame(feature_rows)


def split_distribution_stats(df_processed_split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (station, split_name), g in df_processed_split.groupby(["Estacao", "split"], sort=False):
        s = g[TARGET_COL]
        rows.append(
            {
                "Estacao": station,
                "split": split_name,
                "rows": int(len(g)),
                "timestamps": int(g["Data e Hora"].nunique()),
                "start": g["Data e Hora"].min(),
                "end": g["Data e Hora"].max(),
                "pm25_mean": float(s.mean()),
                "pm25_std": float(s.std()),
                "pm25_median": float(s.median()),
                "pm25_p95": float(s.quantile(0.95)),
                "pm25_p99": float(s.quantile(0.99)),
                "pm25_max": float(s.max()),
            }
        )
    return pd.DataFrame(rows)


def split_spike_stats(df_processed_split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for station, g_station in df_processed_split.groupby("Estacao", sort=False):
        train = g_station[g_station["split"] == "train"][TARGET_COL]
        if train.empty:
            continue
        p95 = float(train.quantile(0.95))
        p99 = float(train.quantile(0.99))
        q1 = float(train.quantile(0.25))
        q3 = float(train.quantile(0.75))
        iqr = q3 - q1
        iqr_threshold = q3 + (1.5 * iqr)

        for split_name, g in g_station.groupby("split", sort=False):
            s = g[TARGET_COL]
            n = max(1, len(s))
            rows.append(
                {
                    "Estacao": station,
                    "split": split_name,
                    "rows": int(len(s)),
                    "train_p95_threshold": p95,
                    "train_p99_threshold": p99,
                    "train_iqr_threshold": iqr_threshold,
                    "spikes_gt_train_p95": int((s > p95).sum()),
                    "spikes_gt_train_p95_pct": float((s > p95).sum() * 100.0 / n),
                    "spikes_gt_train_p99": int((s > p99).sum()),
                    "spikes_gt_train_p99_pct": float((s > p99).sum() * 100.0 / n),
                    "spikes_gt_train_iqr": int((s > iqr_threshold).sum()),
                    "spikes_gt_train_iqr_pct": float((s > iqr_threshold).sum() * 100.0 / n),
                }
            )
    return pd.DataFrame(rows)


def season_from_month(month: int) -> str:
    # Hemisfério sul (Brasil):
    # Verão: DJF, Outono: MAM, Inverno: JJA, Primavera: SON
    if month in (12, 1, 2):
        return "verao"
    if month in (3, 4, 5):
        return "outono"
    if month in (6, 7, 8):
        return "inverno"
    return "primavera"


def build_seasonality_tables(df_processed_split: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    df = df_processed_split.copy()
    df["hour"] = df["Data e Hora"].dt.hour
    df["weekday"] = df["Data e Hora"].dt.dayofweek
    df["month"] = df["Data e Hora"].dt.month
    df["year"] = df["Data e Hora"].dt.year
    df["season"] = df["month"].map(season_from_month)

    def agg_for(group_cols: List[str]) -> pd.DataFrame:
        out = (
            df.groupby(["Estacao", "split"] + group_cols, sort=False)[TARGET_COL]
            .agg(["mean", "median", "std", "count"])
            .reset_index()
            .rename(columns={"count": "n"})
        )
        return out

    return {
        "hourly": agg_for(["hour"]),
        "weekday": agg_for(["weekday"]),
        "monthly": agg_for(["month"]),
        "yearly": agg_for(["year"]),
        "seasonal": agg_for(["season"]),
    }


def _build_fourier_design_matrix(timestamps: pd.Series, order: int) -> np.ndarray:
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


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_bar = np.mean(y_true)
    denom = np.sum((y_true - y_bar) ** 2)
    if denom <= 1e-12:
        return float("nan")
    return float(1.0 - (np.sum((y_true - y_pred) ** 2) / denom))


def evaluate_fourier_orders(df_imputed_split: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    eval_rows = []
    rec_rows = []

    for station, g_station in df_imputed_split.groupby("Estacao", sort=False):
        g_station = g_station.sort_values("Data e Hora")
        data_by_split = {
            sname: g_station[g_station["split"] == sname].copy()
            for sname in ("train", "val", "test")
        }
        if any(df.empty for df in data_by_split.values()):
            continue

        y_data = {k: v[TARGET_COL].to_numpy(dtype=float) for k, v in data_by_split.items()}
        x_data = {
            k: {order: _build_fourier_design_matrix(v["Data e Hora"], order=order) for order in FOURIER_ORDERS_TO_TEST}
            for k, v in data_by_split.items()
        }

        for order in FOURIER_ORDERS_TO_TEST:
            x_train = x_data["train"][order]
            y_train = y_data["train"]
            beta, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)

            for split_name in ("train", "val", "test"):
                x = x_data[split_name][order]
                y = y_data[split_name]
                y_hat = x @ beta
                eval_rows.append(
                    {
                        "Estacao": station,
                        "order": int(order),
                        "split": split_name,
                        "mae": _mae(y, y_hat),
                        "rmse": _rmse(y, y_hat),
                        "r2": _r2(y, y_hat),
                    }
                )

        eval_df_station = pd.DataFrame(eval_rows)
        eval_df_station = eval_df_station[eval_df_station["Estacao"] == station]
        val_curve = (
            eval_df_station[eval_df_station["split"] == "val"][["order", "rmse"]]
            .sort_values("order")
            .reset_index(drop=True)
        )
        best_rmse = float(val_curve["rmse"].min())
        best_order = int(val_curve.loc[val_curve["rmse"].idxmin(), "order"])
        threshold = best_rmse * 1.02  # within 2% of best
        min_order_within_2pct = int(val_curve[val_curve["rmse"] <= threshold]["order"].min())

        rec_rows.append(
            {
                "Estacao": station,
                "best_order_val_rmse": best_order,
                "best_val_rmse": best_rmse,
                "min_order_within_2pct_val_rmse": min_order_within_2pct,
                "selection_rule": "menor ordem com RMSE de validação <= 102% do melhor",
            }
        )

    eval_df = pd.DataFrame(eval_rows)
    rec_df = pd.DataFrame(rec_rows)

    if not eval_df.empty:
        agg = (
            eval_df.groupby(["order", "split"], as_index=False)[["mae", "rmse"]]
            .mean()
            .rename(columns={"mae": "mean_mae", "rmse": "mean_rmse"})
        )
        agg.to_csv(OUTPUT_DIR / "fourier_terms_eval_aggregate.csv", index=False)

    return eval_df, rec_df


def save_fourier_plot(eval_df: pd.DataFrame) -> None:
    if eval_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    stations = sorted(eval_df["Estacao"].unique().tolist())
    for idx, station in enumerate(stations[:2]):
        ax = axes[idx]
        d = eval_df[(eval_df["Estacao"] == station) & (eval_df["split"].isin(["val", "test"]))]
        for split_name in ("val", "test"):
            ds = d[d["split"] == split_name].sort_values("order")
            ax.plot(ds["order"], ds["rmse"], marker="o", label=split_name)
        ax.set_title(f"{station}: RMSE vs ordem Fourier")
        ax.set_xlabel("ordem Fourier")
        ax.set_ylabel("RMSE")
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fourier_rmse_by_order.png", dpi=200)
    plt.close(fig)


def save_profile_plots(df_processed_split: pd.DataFrame) -> None:
    df = df_processed_split.copy()
    df["hour"] = df["Data e Hora"].dt.hour
    df["month"] = df["Data e Hora"].dt.month

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    for station in sorted(df["Estacao"].unique().tolist())[:2]:
        d = df[df["Estacao"] == station]
        for split_name in ("train", "val", "test"):
            ds = d[d["split"] == split_name]
            if ds.empty:
                continue
            hourly = ds.groupby("hour")[TARGET_COL].mean().reindex(range(24))
            axes[0].plot(hourly.index, hourly.values, label=f"{station}-{split_name}")

            monthly = ds.groupby("month")[TARGET_COL].mean().reindex(range(1, 13))
            axes[1].plot(monthly.index, monthly.values, label=f"{station}-{split_name}")

    axes[0].set_title("Perfil horário médio de PM2.5")
    axes[0].set_xlabel("Hora")
    axes[0].set_ylabel("PM2.5")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Perfil mensal médio de PM2.5")
    axes[1].set_xlabel("Mês")
    axes[1].set_ylabel("PM2.5")
    axes[1].grid(True, alpha=0.3)

    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.savefig(PLOTS_DIR / "pm25_hourly_monthly_profiles.png", dpi=200)
    plt.close(fig)


def run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df_long_raw = load_station_long()
    df_long_filtered = df_long_raw[
        (df_long_raw["Data e Hora"] >= pd.to_datetime(START_DATE))
        & (df_long_raw["Data e Hora"] <= pd.to_datetime(END_DATE))
    ].copy()

    df_wide = long_to_wide(df_long_raw)
    df_wide_filtered = filter_wide_by_period(
        df_wide=df_wide,
        start_date=START_DATE,
        end_date=END_DATE,
        exclude_covid=False,
    )
    end_training_date = infer_end_training_date(df_wide_filtered)
    imputation_result = impute_wide_fit_train_transform_all(
        df_wide=df_wide_filtered,
        method_name=IMPUTATION_METHOD,
        end_training_date=end_training_date,
        params={},
    )
    df_long_imputed = wide_to_long(imputation_result.df_imputed, stations=RAW_FILES.keys())

    feature_cols = list(USE_COLS)
    df_processed = prepare_features(
        df=df_long_imputed,
        target_col=TARGET_COL,
        feature_cols=feature_cols,
        use_time_features=FEATURE_CONFIG["use_time_features"],
        fourier_order=FEATURE_CONFIG["fourier_order"],
        use_lag_24=FEATURE_CONFIG["use_lag_24"],
        use_missingness_features=FEATURE_CONFIG["use_missingness_features"],
        leakage_check=False,
    )
    df_processed["Data e Hora"] = pd.to_datetime(df_processed["Data e Hora"])
    df_processed = df_processed.sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)

    split = compute_train_val_test_dates(df_processed)
    df_processed_split = assign_split_by_dates(df_processed, split)
    df_raw_split = assign_split_by_dates(df_long_filtered, split)
    df_imputed_split = assign_split_by_dates(df_long_imputed, split)

    split_coverage = (
        df_processed_split.groupby(["Estacao", "split"], as_index=False)
        .agg(
            rows=("Data e Hora", "size"),
            timestamps=("Data e Hora", "nunique"),
            start=("Data e Hora", "min"),
            end=("Data e Hora", "max"),
        )
    )
    dist_stats = split_distribution_stats(df_processed_split)
    pm25_gap_stats, feature_gap_stats = split_missing_gap_stats(df_raw_split)
    spike_stats = split_spike_stats(df_processed_split)
    seasonality = build_seasonality_tables(df_processed_split)
    fourier_eval, fourier_rec = evaluate_fourier_orders(df_imputed_split)

    split_coverage.to_csv(OUTPUT_DIR / "split_coverage_processed.csv", index=False)
    dist_stats.to_csv(OUTPUT_DIR / "pm25_distribution_by_split.csv", index=False)
    pm25_gap_stats.to_csv(OUTPUT_DIR / "raw_pm25_gap_stats_by_split.csv", index=False)
    feature_gap_stats.to_csv(OUTPUT_DIR / "raw_feature_gap_stats_by_split.csv", index=False)
    spike_stats.to_csv(OUTPUT_DIR / "pm25_spike_stats_by_split.csv", index=False)
    for name, table in seasonality.items():
        table.to_csv(OUTPUT_DIR / f"pm25_seasonality_{name}.csv", index=False)
    fourier_eval.to_csv(OUTPUT_DIR / "fourier_terms_eval.csv", index=False)
    fourier_rec.to_csv(OUTPUT_DIR / "fourier_recommendation.csv", index=False)

    split_meta = {
        "period_start": START_DATE,
        "period_end": END_DATE,
        "imputation_method": IMPUTATION_METHOD,
        "imputation_train_end": str(end_training_date),
        "split_train_start": str(split.train_start),
        "split_train_end": str(split.train_end),
        "split_val_start": str(split.val_start),
        "split_val_end": str(split.val_end),
        "split_test_start": str(split.test_start),
        "split_test_end": str(split.test_end),
        "n_train_timestamps": int(len(split.train_dates)),
        "n_val_timestamps": int(len(split.val_dates)),
        "n_test_timestamps": int(len(split.test_dates)),
        "n_rows_processed": int(len(df_processed)),
    }
    (OUTPUT_DIR / "split_metadata.json").write_text(
        json.dumps(split_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_fourier_plot(fourier_eval)
    save_profile_plots(df_processed_split)

    summary_lines: List[str] = []
    summary_lines.append("# Stage 2 - EDA (Ibirité)\n")
    summary_lines.append("## Recorte e Split")
    summary_lines.append(f"- Período analisado: `{START_DATE}` até `{END_DATE}`")
    summary_lines.append(f"- Imputação para análise: `{IMPUTATION_METHOD}` (fit até `{end_training_date}`)")
    summary_lines.append(
        f"- Split final do treino: train `{split.train_start}`→`{split.train_end}`, "
        f"val `{split.val_start}`→`{split.val_end}`, test `{split.test_start}`→`{split.test_end}`"
    )

    if not pm25_gap_stats.empty:
        worst_gap = pm25_gap_stats.sort_values("pm25_gap_max_h", ascending=False).iloc[0]
        summary_lines.append("## Gaps")
        summary_lines.append(
            "- Maior gap bruto de PM2.5: "
            f"{worst_gap['pm25_gap_max_h']}h em {worst_gap['Estacao']} ({worst_gap['split']})."
        )

    if not spike_stats.empty:
        worst_spike = spike_stats.sort_values("spikes_gt_train_p99_pct", ascending=False).iloc[0]
        summary_lines.append("## Spikes")
        summary_lines.append(
            "- Maior taxa de spikes (>p99 do treino da estação): "
            f"{worst_spike['spikes_gt_train_p99_pct']:.2f}% "
            f"em {worst_spike['Estacao']} ({worst_spike['split']})."
        )

    if not fourier_rec.empty:
        summary_lines.append("## Fourier")
        for _, row in fourier_rec.iterrows():
            summary_lines.append(
                f"- {row['Estacao']}: melhor ordem em validação = {int(row['best_order_val_rmse'])}; "
                f"ordem mínima dentro de 2% do melhor = {int(row['min_order_within_2pct_val_rmse'])}."
            )

    summary_lines.append("## Artefatos")
    summary_lines.append("- Tabelas CSV: `docs/generated/stage2_eda/`")
    summary_lines.append("- Gráficos: `docs/generated/stage2_eda/plots/`")

    (OUTPUT_DIR / "STAGE2_EDA_SUMMARY.md").write_text(
        "\n".join(summary_lines).strip() + "\n",
        encoding="utf-8",
    )

    print("EDA Stage 2 concluída.")
    print(f"Saídas em: {OUTPUT_DIR}")


if __name__ == "__main__":
    run()
