#!/usr/bin/env python3
"""Generate PM2.5 ranking metrics and a Plotly dashboard for OUTRAS_USINAS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from shared import (
    DATE_COL,
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_ROOT,
    StationFile,
    common_arg_parser,
    ensure_dir,
    finite_or_nan,
    hourly_numeric_frame,
    limit_station_files,
    list_station_files,
    print_progress,
    read_station_csv,
    split_nan_runs,
    station_identity,
    write_csv,
)


EDA_NAME = "dashboard_metricas_pm25"
TARGET_COL = "PM2.5"
SPLIT_ORDER = ["train", "val", "test"]
DEFAULT_PEAK_THRESHOLD = 35.0
DEFAULT_JUMP_THRESHOLD = 15.0
MIN_KS_OBS = 30


@dataclass(frozen=True)
class SplitConfig:
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    train_years: tuple[int, ...]
    val_years: tuple[int, ...]
    test_years: tuple[int, ...]
    source: str


def _as_years(value: object, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return default
    try:
        return tuple(int(item) for item in value)
    except TypeError:
        return default


def load_split_config() -> SplitConfig:
    """Load the current calendar split used by the project config."""
    default_train = (2016, 2017, 2018)
    default_val = (2019,)
    default_test = (2020,)
    default_start = pd.Timestamp("2016-01-01 00:00:00")
    default_end = pd.Timestamp("2020-12-31 23:00:00")

    try:
        from omegaconf import OmegaConf

        project_root = Path(__file__).resolve().parents[3]
        base = OmegaConf.load(project_root / "configs" / "base_config.yaml")
        period = OmegaConf.load(project_root / "configs" / "period" / "consolidated.yaml")
        training = base.get("training", {})
        train_years = _as_years(training.get("train_years"), default_train)
        val_years = _as_years(training.get("val_years"), default_val)
        test_years = _as_years(training.get("test_years"), default_test)
        start = pd.Timestamp(period.get("start_date", default_start))
        end = pd.Timestamp(period.get("end_date", default_end))
        return SplitConfig(start, end, train_years, val_years, test_years, "configs/base_config.yaml + configs/period/consolidated.yaml")
    except Exception:
        return SplitConfig(default_start, default_end, default_train, default_val, default_test, "fallback calendario 2016-2020")


def _split_for_year(year: int, split_config: SplitConfig) -> str:
    if year in split_config.train_years:
        return "train"
    if year in split_config.val_years:
        return "val"
    if year in split_config.test_years:
        return "test"
    return "fora_split"


def _split_labels(index: pd.DatetimeIndex, split_config: SplitConfig) -> pd.Series:
    labels = [_split_for_year(int(year), split_config) for year in index.year]
    return pd.Series(labels, index=index, dtype="object")


def _modal_hour_offset(index: pd.DatetimeIndex) -> pd.Timedelta:
    if index.empty:
        return pd.Timedelta(0)
    minutes = int(pd.Series(index.minute).mode().iloc[0])
    seconds = int(pd.Series(index.second).mode().iloc[0])
    microseconds = int(pd.Series(index.microsecond).mode().iloc[0])
    return pd.Timedelta(minutes=minutes, seconds=seconds, microseconds=microseconds)


def _period_index_for_station(index: pd.DatetimeIndex, split_config: SplitConfig) -> pd.DatetimeIndex:
    offset = _modal_hour_offset(index)
    start = split_config.period_start.floor("h") + offset
    while start < split_config.period_start:
        start += pd.Timedelta(hours=1)

    upper = split_config.period_end + pd.Timedelta(minutes=59, seconds=59)
    end = split_config.period_end.floor("h") + offset
    while end > upper:
        end -= pd.Timedelta(hours=1)
    while end + pd.Timedelta(hours=1) <= upper:
        end += pd.Timedelta(hours=1)

    if end < start:
        return pd.DatetimeIndex([], dtype="datetime64[ns]")
    return pd.date_range(start, end, freq="h")


def _true_runs(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    if mask.empty:
        return []
    mask = mask.fillna(False).astype(bool)
    groups = mask.ne(mask.shift(fill_value=bool(mask.iloc[0]))).cumsum()
    runs = []
    for _, run_mask in mask.groupby(groups):
        if not bool(run_mask.iloc[0]):
            continue
        run_index = run_mask.index
        runs.append((pd.Timestamp(run_index.min()), pd.Timestamp(run_index.max()), int(run_mask.sum())))
    return runs


def _safe_ratio(num: float, den: float) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or den == 0:
        return float("nan")
    return float(num / den)


def _autocorr(series: pd.Series, lag: int) -> float:
    pair = pd.concat([series, series.shift(lag)], axis=1).dropna()
    if len(pair) < MIN_KS_OBS or pair.iloc[:, 0].nunique() <= 1 or pair.iloc[:, 1].nunique() <= 1:
        return float("nan")
    return finite_or_nan(pair.iloc[:, 0].corr(pair.iloc[:, 1]))


def _persistence_mae(series: pd.Series, horizon: int) -> tuple[float, int]:
    pair = pd.concat([series, series.shift(horizon)], axis=1).dropna()
    if pair.empty:
        return float("nan"), 0
    error = pair.iloc[:, 0] - pair.iloc[:, 1]
    return finite_or_nan(error.abs().mean()), int(len(pair))


def _seasonality_strength(series: pd.Series) -> float:
    values = series.dropna()
    if len(values) < 48:
        return float("nan")
    total_var = float(values.var(ddof=0))
    if total_var <= 0:
        return float("nan")
    hourly_means = series.groupby(series.index.hour).mean().dropna()
    if len(hourly_means) < 2:
        return float("nan")
    strength = float(hourly_means.var(ddof=0) / total_var)
    return finite_or_nan(min(1.0, max(0.0, strength)))


def _pm25_metric_row(
    identity: dict[str, str],
    split_name: str,
    series: pd.Series,
    peak_threshold: float,
    jump_threshold: float,
) -> dict[str, object]:
    expected_hours = int(len(series))
    values = series.dropna()
    observed = int(len(values))
    coverage_pct = observed * 100.0 / expected_hours if expected_hours else np.nan

    median = float(values.median()) if observed else np.nan
    mean = float(values.mean()) if observed else np.nan
    std = float(values.std()) if observed > 1 else np.nan
    p25 = float(values.quantile(0.25)) if observed else np.nan
    p75 = float(values.quantile(0.75)) if observed else np.nan
    p90 = float(values.quantile(0.90)) if observed else np.nan
    p95 = float(values.quantile(0.95)) if observed else np.nan
    p99 = float(values.quantile(0.99)) if observed else np.nan
    iqr = p75 - p25 if np.isfinite(p75) and np.isfinite(p25) else np.nan

    gap_runs = split_nan_runs(series.isna())
    peak_runs = _true_runs(series >= peak_threshold)
    diff_abs = series.diff().abs().dropna()
    jump_count = int((diff_abs >= jump_threshold).sum()) if not diff_abs.empty else 0
    persistence_1h, persistence_1h_pairs = _persistence_mae(series, 1)
    persistence_24h, persistence_24h_pairs = _persistence_mae(series, 24)
    scale = iqr if np.isfinite(iqr) and iqr > 0 else std
    if not np.isfinite(scale) or scale <= 0:
        scale = max(abs(mean), 1.0) if np.isfinite(mean) else 1.0

    return {
        **identity,
        "split": split_name,
        "inicio": series.index.min() if expected_hours else pd.NaT,
        "fim": series.index.max() if expected_hours else pd.NaT,
        "horas_esperadas": expected_hours,
        "horas_observadas": observed,
        "cobertura_pct": finite_or_nan(coverage_pct),
        "media": finite_or_nan(mean),
        "desvio_padrao": finite_or_nan(std),
        "cv": finite_or_nan(_safe_ratio(std, mean)),
        "minimo": finite_or_nan(float(values.min()) if observed else np.nan),
        "p25": finite_or_nan(p25),
        "mediana": finite_or_nan(median),
        "p75": finite_or_nan(p75),
        "iqr": finite_or_nan(iqr),
        "p90": finite_or_nan(p90),
        "p95": finite_or_nan(p95),
        "p99": finite_or_nan(p99),
        "maximo": finite_or_nan(float(values.max()) if observed else np.nan),
        "robust_cv_iqr_mediana": finite_or_nan(_safe_ratio(iqr, max(abs(median), 1.0))),
        "p95_mediana_ratio": finite_or_nan(_safe_ratio(p95, max(abs(median), 1.0))),
        "assimetria": finite_or_nan(float(values.skew()) if observed > 2 else np.nan),
        "pm25_peak_threshold": float(peak_threshold),
        "picos_ge_threshold": int((values >= peak_threshold).sum()) if observed else 0,
        "picos_ge_threshold_pct": finite_or_nan(float((values >= peak_threshold).mean() * 100.0) if observed else np.nan),
        "episodios_pico": len(peak_runs),
        "maior_episodio_pico_h": max((hours for _, _, hours in peak_runs), default=0),
        "jump_threshold": float(jump_threshold),
        "saltos_ge_threshold": jump_count,
        "saltos_ge_threshold_pct": finite_or_nan(float(jump_count * 100.0 / len(diff_abs)) if len(diff_abs) else np.nan),
        "lacunas_qtd": len(gap_runs),
        "lacunas_maiores_24h": sum(1 for _, _, hours in gap_runs if hours >= 24),
        "maior_lacuna_h": max((hours for _, _, hours in gap_runs), default=0),
        "autocorr_1h": _autocorr(series, 1),
        "autocorr_24h": _autocorr(series, 24),
        "autocorr_168h": _autocorr(series, 168),
        "persistencia_mae_1h": persistence_1h,
        "persistencia_pares_1h": persistence_1h_pairs,
        "persistencia_mae_24h": persistence_24h,
        "persistencia_pares_24h": persistence_24h_pairs,
        "persistencia_mae_1h_norm_iqr": finite_or_nan(_safe_ratio(persistence_1h, scale)),
        "persistencia_mae_24h_norm_iqr": finite_or_nan(_safe_ratio(persistence_24h, scale)),
        "forca_sazonal_horaria": _seasonality_strength(series),
    }


def _ks_stat(train: pd.Series, other: pd.Series) -> tuple[float, float]:
    if len(train) < MIN_KS_OBS or len(other) < MIN_KS_OBS:
        return float("nan"), float("nan")
    try:
        from scipy.stats import ks_2samp

        result = ks_2samp(train.to_numpy(dtype=float), other.to_numpy(dtype=float))
        return finite_or_nan(float(result.statistic)), finite_or_nan(float(result.pvalue))
    except Exception:
        return float("nan"), float("nan")


def _split_balance_row(
    identity: dict[str, str],
    split_rows: list[dict[str, object]],
    split_series: dict[str, pd.Series],
) -> dict[str, object]:
    metrics = pd.DataFrame(split_rows).set_index("split")
    observed = pd.to_numeric(metrics.reindex(SPLIT_ORDER)["horas_observadas"], errors="coerce").fillna(0.0)
    coverage = pd.to_numeric(metrics.reindex(SPLIT_ORDER)["cobertura_pct"], errors="coerce").fillna(0.0)
    peak_rates = pd.to_numeric(metrics.reindex(SPLIT_ORDER)["picos_ge_threshold_pct"], errors="coerce").fillna(0.0)

    total_observed = float(observed.sum())
    if total_observed > 0:
        shares = observed / total_observed
        nonzero_shares = shares[shares > 0]
        observed_entropy = float(-(nonzero_shares * np.log(nonzero_shares)).sum() / np.log(len(SPLIT_ORDER)))
    else:
        observed_entropy = np.nan

    coverage_mean = float(coverage.mean())
    coverage_cv = float(coverage.std(ddof=0) / coverage_mean) if coverage_mean > 0 else np.nan
    train = split_series.get("train", pd.Series(dtype=float)).dropna()
    train_iqr = float(train.quantile(0.75) - train.quantile(0.25)) if len(train) else np.nan
    if not np.isfinite(train_iqr) or train_iqr <= 0:
        train_iqr = float(train.std()) if len(train) > 1 else 1.0
    if not np.isfinite(train_iqr) or train_iqr <= 0:
        train_iqr = 1.0

    ks_values = []
    p95_delta_norms = []
    mean_delta_norms = []
    peak_rate_deltas = []
    for split_name in ("val", "test"):
        other = split_series.get(split_name, pd.Series(dtype=float)).dropna()
        ks_stat, _ = _ks_stat(train, other)
        if np.isfinite(ks_stat):
            ks_values.append(ks_stat)
        if len(train) and len(other):
            p95_delta_norms.append(abs(float(other.quantile(0.95) - train.quantile(0.95))) / train_iqr)
            mean_delta_norms.append(abs(float(other.mean() - train.mean())) / train_iqr)
            peak_rate_deltas.append(
                abs(float(metrics.loc[split_name, "picos_ge_threshold_pct"] - metrics.loc["train", "picos_ge_threshold_pct"]))
            )

    split_missing_count = int((observed <= 0).sum())
    max_ks = max(ks_values) if ks_values else np.nan
    max_p95_delta_norm = max(p95_delta_norms) if p95_delta_norms else np.nan
    max_mean_delta_norm = max(mean_delta_norms) if mean_delta_norms else np.nan
    max_peak_delta = max(peak_rate_deltas) if peak_rate_deltas else np.nan

    coverage_penalty = coverage_cv * 100.0 if np.isfinite(coverage_cv) else 100.0
    distribution_penalty = 0.0
    distribution_penalty += (max_ks * 100.0) if np.isfinite(max_ks) else 100.0
    distribution_penalty += min(100.0, max_p95_delta_norm * 20.0) if np.isfinite(max_p95_delta_norm) else 100.0
    distribution_penalty += min(100.0, max_mean_delta_norm * 20.0) if np.isfinite(max_mean_delta_norm) else 100.0
    distribution_penalty += min(100.0, max_peak_delta) if np.isfinite(max_peak_delta) else 100.0
    split_balance_penalty = split_missing_count * 100.0 + coverage_penalty + distribution_penalty

    return {
        **identity,
        "train_horas_observadas": int(observed.get("train", 0)),
        "val_horas_observadas": int(observed.get("val", 0)),
        "test_horas_observadas": int(observed.get("test", 0)),
        "min_horas_observadas_split": int(observed.min()),
        "train_cobertura_pct": finite_or_nan(float(coverage.get("train", np.nan))),
        "val_cobertura_pct": finite_or_nan(float(coverage.get("val", np.nan))),
        "test_cobertura_pct": finite_or_nan(float(coverage.get("test", np.nan))),
        "min_cobertura_pct_split": finite_or_nan(float(coverage.min())),
        "cobertura_cv_splits": finite_or_nan(coverage_cv),
        "observed_share_entropy_splits": finite_or_nan(observed_entropy),
        "split_missing_count": split_missing_count,
        "max_ks_stat_vs_train": finite_or_nan(max_ks),
        "max_p95_delta_norm_vs_train": finite_or_nan(max_p95_delta_norm),
        "max_mean_delta_norm_vs_train": finite_or_nan(max_mean_delta_norm),
        "max_peak_rate_delta_pp_vs_train": finite_or_nan(max_peak_delta),
        "split_balance_penalty": finite_or_nan(split_balance_penalty),
    }


def _daily_rows(identity: dict[str, str], series: pd.Series, split_config: SplitConfig) -> list[dict[str, object]]:
    if series.empty:
        return []
    frame = pd.DataFrame({"pm25": series})
    daily = frame.resample("D").agg(
        pm25_mean=("pm25", "mean"),
        pm25_median=("pm25", "median"),
        pm25_p95=("pm25", lambda s: s.dropna().quantile(0.95) if s.notna().any() else np.nan),
        pm25_max=("pm25", "max"),
        horas_observadas=("pm25", "count"),
    )
    daily["cobertura_pct"] = daily["horas_observadas"] * 100.0 / 24.0
    rows = []
    for timestamp, row in daily.iterrows():
        rows.append(
            {
                **identity,
                "data": timestamp.date().isoformat(),
                "split": _split_for_year(int(timestamp.year), split_config),
                "pm25_mean": finite_or_nan(row["pm25_mean"]),
                "pm25_median": finite_or_nan(row["pm25_median"]),
                "pm25_p95": finite_or_nan(row["pm25_p95"]),
                "pm25_max": finite_or_nan(row["pm25_max"]),
                "horas_observadas": int(row["horas_observadas"]),
                "cobertura_pct": finite_or_nan(row["cobertura_pct"]),
            }
        )
    return rows


def _top_peak_rows(
    identity: dict[str, str],
    series: pd.Series,
    split_config: SplitConfig,
    top_n: int = 20,
) -> list[dict[str, object]]:
    values = series.dropna().sort_values(ascending=False).head(top_n)
    rows = []
    for rank, (timestamp, value) in enumerate(values.items(), start=1):
        rows.append(
            {
                **identity,
                "rank_pm25": rank,
                "timestamp": timestamp,
                "split": _split_for_year(int(timestamp.year), split_config),
                "pm25": finite_or_nan(float(value)),
            }
        )
    return rows


def analyze_station(
    station_file: StationFile,
    split_config: SplitConfig,
    peak_threshold: float,
    jump_threshold: float,
) -> tuple[dict[str, object], list[dict[str, object]], dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    df, load_metadata = read_station_csv(station_file.path, columns=[DATE_COL, TARGET_COL])
    identity = station_identity(df, station_file)
    hourly = hourly_numeric_frame(df, [TARGET_COL])
    period_index = _period_index_for_station(hourly.index, split_config)
    if TARGET_COL not in hourly.columns:
        hourly_period = pd.DataFrame({TARGET_COL: np.nan}, index=period_index)
    else:
        hourly_period = hourly.reindex(period_index)

    labels = _split_labels(hourly_period.index, split_config)
    series_all = hourly_period[TARGET_COL]
    overall_row = _pm25_metric_row(identity, "all", series_all, peak_threshold, jump_threshold)
    overall_row.update(
        {
            "arquivo": station_file.path.name,
            "linhas_csv": int(load_metadata["raw_rows"]),
            "datas_invalidas": int(load_metadata["invalid_datetime_rows"]),
            "timestamps_duplicados": int(load_metadata["duplicate_timestamps"]),
            "config_split_source": split_config.source,
            "config_period_start": split_config.period_start,
            "config_period_end": split_config.period_end,
            "train_years": ",".join(str(year) for year in split_config.train_years),
            "val_years": ",".join(str(year) for year in split_config.val_years),
            "test_years": ",".join(str(year) for year in split_config.test_years),
            "primeiro_pm25_valido": series_all.dropna().index.min() if series_all.notna().any() else pd.NaT,
            "ultimo_pm25_valido": series_all.dropna().index.max() if series_all.notna().any() else pd.NaT,
        }
    )

    split_rows = []
    split_series = {}
    for split_name in SPLIT_ORDER:
        split_series[split_name] = series_all[labels == split_name]
        split_rows.append(_pm25_metric_row(identity, split_name, split_series[split_name], peak_threshold, jump_threshold))

    balance_row = _split_balance_row(identity, split_rows, split_series)
    daily_rows = _daily_rows(identity, series_all, split_config)
    top_peaks = _top_peak_rows(identity, series_all, split_config)
    return overall_row, split_rows, balance_row, daily_rows, top_peaks


def _percentile_score(values: pd.Series, higher_better: bool) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = numeric.dropna()
    if valid.empty:
        return pd.Series(50.0, index=values.index)

    if higher_better:
        fill_value = float(valid.min() - max(valid.std(ddof=0), 1.0))
    else:
        fill_value = float(valid.max() + max(valid.std(ddof=0), 1.0))
    filled = numeric.fillna(fill_value)
    ranks = filled.rank(method="average", ascending=True)
    if len(filled) <= 1:
        base = pd.Series(100.0, index=values.index)
    else:
        base = (ranks - 1.0) * 100.0 / (len(filled) - 1.0)
    return base if higher_better else 100.0 - base


def _classify_station(row: pd.Series) -> str:
    if row["cobertura_pct"] < 40 or row["split_missing_count"] > 0:
        return "baixa cobertura para treino"
    if row["score_previsibilidade_pm25"] >= 75:
        return "candidata forte"
    if row["score_previsibilidade_pm25"] >= 60:
        return "candidata intermediaria"
    return "instavel ou com picos"


def compute_scores(station_metrics: pd.DataFrame, split_balance: pd.DataFrame) -> pd.DataFrame:
    df = station_metrics.merge(
        split_balance.drop(columns=["arquivo", "municipio", "estacao", "rotulo"], errors="ignore"),
        on="usina_slug",
        how="left",
        suffixes=("", "_split"),
    )
    df["peak_pressure"] = (
        pd.to_numeric(df["picos_ge_threshold_pct"], errors="coerce").fillna(100.0)
        + pd.to_numeric(df["saltos_ge_threshold_pct"], errors="coerce").fillna(100.0)
    )
    df["variability_pressure"] = (
        pd.to_numeric(df["robust_cv_iqr_mediana"], errors="coerce").fillna(np.inf)
        + pd.to_numeric(df["p95_mediana_ratio"], errors="coerce").fillna(np.inf)
    )
    df["persistence_pressure"] = pd.to_numeric(df["persistencia_mae_24h_norm_iqr"], errors="coerce")
    df["persistence_pressure"] = df["persistence_pressure"].fillna(pd.to_numeric(df["persistencia_mae_1h_norm_iqr"], errors="coerce"))
    df["temporal_signal"] = (
        pd.to_numeric(df["autocorr_24h"], errors="coerce").fillna(0.0)
        + 0.5 * pd.to_numeric(df["forca_sazonal_horaria"], errors="coerce").fillna(0.0)
    )

    df["score_cobertura"] = _percentile_score(df["cobertura_pct"], higher_better=True)
    df["score_continuidade"] = _percentile_score(df["maior_lacuna_h"], higher_better=False)
    df["score_baixa_variabilidade"] = _percentile_score(df["variability_pressure"], higher_better=False)
    df["score_menos_picos"] = _percentile_score(df["peak_pressure"], higher_better=False)
    df["score_persistencia"] = _percentile_score(df["persistence_pressure"], higher_better=False)
    df["score_sinal_temporal"] = _percentile_score(df["temporal_signal"], higher_better=True)
    df["score_equilibrio_splits"] = _percentile_score(df["split_balance_penalty"], higher_better=False)

    df["score_base_previsibilidade_pm25"] = (
        0.15 * df["score_cobertura"]
        + 0.10 * df["score_continuidade"]
        + 0.15 * df["score_baixa_variabilidade"]
        + 0.20 * df["score_menos_picos"]
        + 0.20 * df["score_persistencia"]
        + 0.10 * df["score_sinal_temporal"]
        + 0.10 * df["score_equilibrio_splits"]
    )
    coverage_factor = (pd.to_numeric(df["cobertura_pct"], errors="coerce") / 70.0).clip(lower=0.0, upper=1.0).fillna(0.0)
    split_factor = (pd.to_numeric(df["min_cobertura_pct_split"], errors="coerce") / 40.0).clip(lower=0.0, upper=1.0).fillna(0.0)
    df["availability_factor"] = 0.55 * coverage_factor + 0.45 * split_factor
    df["missing_split_factor"] = (1.0 - 0.35 * pd.to_numeric(df["split_missing_count"], errors="coerce").fillna(3.0)).clip(
        lower=0.25,
        upper=1.0,
    )
    df["score_previsibilidade_pm25"] = (
        df["score_base_previsibilidade_pm25"] * (0.35 + 0.65 * df["availability_factor"]) * df["missing_split_factor"]
    )
    df["rank_previsibilidade_pm25"] = df["score_previsibilidade_pm25"].rank(method="min", ascending=False).astype(int)
    df["classe_analise"] = df.apply(_classify_station, axis=1)

    order_cols = [
        "rank_previsibilidade_pm25",
        "score_previsibilidade_pm25",
        "classe_analise",
        "usina_slug",
        "municipio",
        "estacao",
        "rotulo",
        "cobertura_pct",
        "min_cobertura_pct_split",
        "picos_ge_threshold_pct",
        "saltos_ge_threshold_pct",
        "persistencia_mae_24h_norm_iqr",
        "autocorr_24h",
        "maior_lacuna_h",
        "split_balance_penalty",
        "score_cobertura",
        "score_base_previsibilidade_pm25",
        "availability_factor",
        "missing_split_factor",
        "score_continuidade",
        "score_baixa_variabilidade",
        "score_menos_picos",
        "score_persistencia",
        "score_sinal_temporal",
        "score_equilibrio_splits",
    ]
    remaining = [col for col in df.columns if col not in order_cols]
    return df[order_cols + remaining].sort_values("rank_previsibilidade_pm25").reset_index(drop=True)


def _markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 10) -> list[str]:
    if df.empty:
        return ["_Sem registros._"]
    subset = df.loc[:, columns].head(max_rows)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in subset.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.2f}" if pd.notna(value) else "NA")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_text_summary(scored: pd.DataFrame, output_path: Path, split_config: SplitConfig) -> None:
    lines = [
        "# Ranking PM2.5 - OUTRAS_USINAS",
        "",
        f"- Periodo analisado: `{split_config.period_start}` ate `{split_config.period_end}`",
        f"- Treino: `{','.join(str(year) for year in split_config.train_years)}`",
        f"- Validacao: `{','.join(str(year) for year in split_config.val_years)}`",
        f"- Teste: `{','.join(str(year) for year in split_config.test_years)}`",
        "",
        "## Top candidatas por score composto",
        "",
    ]
    lines.extend(
        _markdown_table(
            scored,
            [
                "rank_previsibilidade_pm25",
                "usina_slug",
                "score_previsibilidade_pm25",
                "classe_analise",
                "cobertura_pct",
                "picos_ge_threshold_pct",
                "split_balance_penalty",
            ],
            15,
        )
    )
    lines.extend(["", "## Menos picos PM2.5 >= limiar", ""])
    low_peak = scored.sort_values(["picos_ge_threshold_pct", "cobertura_pct"], ascending=[True, False])
    lines.extend(_markdown_table(low_peak, ["usina_slug", "cobertura_pct", "picos_ge_threshold_pct", "score_menos_picos"], 15))
    lines.extend(["", "## Splits mais equilibrados", ""])
    balanced = scored.sort_values(["split_balance_penalty", "min_cobertura_pct_split"], ascending=[True, False])
    lines.extend(_markdown_table(balanced, ["usina_slug", "min_cobertura_pct_split", "split_balance_penalty", "score_equilibrio_splits"], 15))
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_html(fig: go.Figure, include_plotlyjs: bool) -> str:
    return pio.to_html(
        fig,
        include_plotlyjs=include_plotlyjs,
        full_html=False,
        config={"responsive": True, "displaylogo": False},
    )


METRIC_LABELS = {
    "rank_previsibilidade_pm25": "Rank",
    "label": "Usina",
    "usina_slug": "ID técnico",
    "score_previsibilidade_pm25": "Score PM2.5 (0-100)",
    "classe_analise": "Classe de análise",
    "cobertura_pct": "Cobertura PM2.5 (%)",
    "min_cobertura_pct_split": "Menor cobertura nos splits (%)",
    "picos_ge_threshold_pct": "Picos >= limiar (%)",
    "saltos_ge_threshold_pct": "Saltos >= limiar (%)",
    "split_balance_penalty": "Penalidade de splits",
    "persistencia_mae_24h_norm_iqr": "Persistência 24h / IQR",
    "horas_observadas": "Horas observadas",
    "maior_lacuna_h": "Maior lacuna (h)",
    "p95": "P95 PM2.5",
    "pm25_mean": "Média diária PM2.5",
    "pm25_p95": "P95 diário PM2.5",
}

COMPONENT_LABELS = {
    "score_cobertura": "Cobertura",
    "score_continuidade": "Continuidade",
    "score_baixa_variabilidade": "Baixa variabilidade",
    "score_menos_picos": "Menos picos",
    "score_persistencia": "Persistência",
    "score_sinal_temporal": "Sinal temporal",
    "score_equilibrio_splits": "Equilíbrio splits",
}


def _dashboard_help_html(peak_threshold: float, jump_threshold: float) -> str:
    peak_label = f"{peak_threshold:g}"
    jump_label = f"{jump_threshold:g}"
    return f"""
    <section class="guide-section">
      <div class="section-head">
        <h2>Como ler este ranking</h2>
        <p>O objetivo é separar estações com sinal de PM2.5 mais útil para modelagem: boa cobertura, poucos picos extremos, menor ruído e splits de treino, validação e teste parecidos entre si.</p>
      </div>
      <div class="formula-box">
        <strong>Score final de previsibilidade PM2.5</strong>
        <code>score_base = 0.15*cobertura + 0.10*continuidade + 0.15*baixa_variabilidade + 0.20*menos_picos + 0.20*persistência + 0.10*sinal_temporal + 0.10*equilíbrio_splits</code>
        <code>score_final = score_base * (0.35 + 0.65 * fator_disponibilidade) * fator_splits_ausentes</code>
        <code>fator_disponibilidade = 0.55*clip(cobertura/70) + 0.45*clip(menor_cobertura_split/40)</code>
        <span>O score fica entre 0 e 100. Maior é melhor. As notas internas são percentis entre as usinas analisadas, já invertidas quando a métrica é uma penalidade.</span>
      </div>
      <div class="weight-grid">
        <div><strong>15%</strong><span>Cobertura total de PM2.5</span></div>
        <div><strong>10%</strong><span>Continuidade, usando a maior lacuna</span></div>
        <div><strong>15%</strong><span>Baixa variabilidade robusta</span></div>
        <div><strong>20%</strong><span>Menos picos e saltos bruscos</span></div>
        <div><strong>20%</strong><span>Persistência 24h mais previsível</span></div>
        <div><strong>10%</strong><span>Sinal temporal diário/sazonal</span></div>
        <div><strong>10%</strong><span>Equilíbrio entre treino, validação e teste</span></div>
      </div>
      <div class="note-row">
        <span><strong>Limiar de pico:</strong> PM2.5 >= {peak_label}</span>
        <span><strong>Limiar de salto:</strong> variação horária absoluta >= {jump_label}</span>
        <span><strong>Splits:</strong> train, val e test conforme a configuração do projeto</span>
      </div>
    </section>
    <section class="guide-section">
      <div class="section-head">
        <h2>Glossário das métricas</h2>
        <p>Use estes nomes para interpretar a tabela, os hovers dos gráficos e os CSVs em <code>docs/generated/eda_outras_usinas/metricas</code>.</p>
      </div>
      <dl class="glossary">
        <div><dt>Score PM2.5 (0-100)</dt><dd>Nota composta do ranking. Maior indica uma série mais promissora para previsão.</dd></div>
        <div><dt>Cobertura PM2.5 (%)</dt><dd>Percentual de horas esperadas que possuem PM2.5 válido no período analisado.</dd></div>
        <div><dt>Menor cobertura nos splits (%)</dt><dd>Pior cobertura entre treino, validação e teste. Evita escolher usinas boas só em um recorte.</dd></div>
        <div><dt>Picos >= limiar (%)</dt><dd>Percentual de observações de PM2.5 acima do limiar de pico. Menor costuma ser mais estável.</dd></div>
        <div><dt>Saltos >= limiar (%)</dt><dd>Percentual de mudanças horárias absolutas acima do limiar de salto. Mede descontinuidades bruscas.</dd></div>
        <div><dt>Persistência 24h / IQR</dt><dd>Erro MAE de usar o mesmo horário do dia anterior como previsão, normalizado pelo IQR. Menor é mais previsível.</dd></div>
        <div><dt>Penalidade de splits</dt><dd>Quanto menor, mais parecidos são treino, validação e teste em cobertura, distribuição, média, P95 e taxa de picos.</dd></div>
        <div><dt>Componentes do score</dt><dd>Notas percentílicas de 0 a 100. Verde alto no mapa de calor significa melhor naquele critério.</dd></div>
      </dl>
    </section>
    """


def build_dashboard(
    scored: pd.DataFrame,
    split_metrics: pd.DataFrame,
    daily: pd.DataFrame,
    output_path: Path,
    peak_threshold: float = DEFAULT_PEAK_THRESHOLD,
    jump_threshold: float = DEFAULT_JUMP_THRESHOLD,
) -> Path:
    ensure_dir(output_path.parent)
    dashboard_df = scored.copy()
    dashboard_df["label"] = dashboard_df["municipio"].astype(str) + " / " + dashboard_df["estacao"].astype(str)
    dashboard_df["classe_display"] = dashboard_df["classe_analise"].replace(
        {
            "candidata intermediaria": "candidata intermediária",
            "instavel ou com picos": "instável ou com picos",
        }
    )
    dashboard_df = dashboard_df.sort_values("rank_previsibilidade_pm25").reset_index(drop=True)
    dashboard_labels = {
        **METRIC_LABELS,
        "classe_display": "Classe de análise",
        "picos_ge_threshold_pct": f"Picos >= {peak_threshold:g} (%)",
        "saltos_ge_threshold_pct": f"Saltos >= {jump_threshold:g} (%)",
    }

    rank_plot = dashboard_df.sort_values("score_previsibilidade_pm25", ascending=True)
    fig_rank = px.bar(
        rank_plot,
        x="score_previsibilidade_pm25",
        y="label",
        orientation="h",
        color="score_previsibilidade_pm25",
        color_continuous_scale="Viridis",
        range_color=[0, 100],
        hover_data={
            "usina_slug": True,
            "cobertura_pct": ":.1f",
            "min_cobertura_pct_split": ":.1f",
            "picos_ge_threshold_pct": ":.2f",
            "split_balance_penalty": ":.1f",
        },
        labels=dashboard_labels,
        title="Ranking composto de previsibilidade PM2.5",
    )
    fig_rank.update_coloraxes(colorbar_title="Score PM2.5")
    fig_rank.update_layout(height=max(620, 22 * len(rank_plot) + 160), margin=dict(l=210, r=30, t=70, b=45))

    fig_scatter = px.scatter(
        dashboard_df,
        x="cobertura_pct",
        y="picos_ge_threshold_pct",
        color="score_previsibilidade_pm25",
        size="horas_observadas",
        color_continuous_scale="Viridis",
        range_color=[0, 100],
        hover_name="label",
        hover_data={
            "usina_slug": True,
            "persistencia_mae_24h_norm_iqr": ":.3f",
            "split_balance_penalty": ":.1f",
            "min_cobertura_pct_split": ":.1f",
            "score_previsibilidade_pm25": ":.1f",
        },
        labels=dashboard_labels,
        title="Cobertura versus pressão de picos",
    )
    fig_scatter.update_coloraxes(colorbar_title="Score PM2.5")
    fig_scatter.update_layout(height=520)

    component_cols = [
        "score_cobertura",
        "score_continuidade",
        "score_baixa_variabilidade",
        "score_menos_picos",
        "score_persistencia",
        "score_sinal_temporal",
        "score_equilibrio_splits",
    ]
    component_matrix = dashboard_df.sort_values("score_previsibilidade_pm25", ascending=False).set_index("label")[component_cols]
    component_matrix = component_matrix.rename(columns=COMPONENT_LABELS)
    fig_components = px.imshow(
        component_matrix,
        aspect="auto",
        color_continuous_scale="RdYlGn",
        zmin=0,
        zmax=100,
        labels=dict(x="Componente", y="Usina", color="Nota"),
        title="Componentes do score",
    )
    fig_components.update_layout(height=max(620, 18 * len(component_matrix) + 160), margin=dict(l=220, r=30, t=70, b=80))

    split_plot = split_metrics.merge(dashboard_df[["usina_slug", "label", "score_previsibilidade_pm25"]], on="usina_slug", how="left")
    fig_split = px.scatter(
        split_plot,
        x="cobertura_pct",
        y="p95",
        color="split",
        size="horas_observadas",
        hover_name="label",
        hover_data={
            "usina_slug": True,
            "picos_ge_threshold_pct": ":.2f",
            "maior_lacuna_h": ":.0f",
            "score_previsibilidade_pm25": ":.1f",
        },
        category_orders={"split": SPLIT_ORDER},
        labels={**dashboard_labels, "split": "Split"},
        title="Cobertura e p95 por split",
    )
    fig_split.update_layout(height=520)

    fig_ts = go.Figure()
    daily_plot = daily.copy()
    daily_plot["data"] = pd.to_datetime(daily_plot["data"])
    ordered_slugs = dashboard_df.sort_values("score_previsibilidade_pm25", ascending=False)["usina_slug"].tolist()
    labels_by_slug = dict(zip(dashboard_df["usina_slug"], dashboard_df["label"]))
    for idx, slug in enumerate(ordered_slugs):
        station_daily = daily_plot[daily_plot["usina_slug"] == slug].sort_values("data")
        visible = idx == 0
        fig_ts.add_trace(
            go.Scatter(
                x=station_daily["data"],
                y=station_daily["pm25_mean"],
                mode="lines",
                name="média diária",
                visible=visible,
                line=dict(width=1.8, color="#2563eb"),
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=station_daily["data"],
                y=station_daily["pm25_p95"],
                mode="lines",
                name="P95 diário",
                visible=visible,
                line=dict(width=1.3, color="#ef4444"),
            )
        )

    buttons = []
    for idx, slug in enumerate(ordered_slugs):
        visible = [False] * (2 * len(ordered_slugs))
        visible[2 * idx] = True
        visible[2 * idx + 1] = True
        buttons.append(
            {
                "label": labels_by_slug.get(slug, slug)[:70],
                "method": "update",
                "args": [
                    {"visible": visible},
                    {"title": f"Série diária PM2.5 - {labels_by_slug.get(slug, slug)}"},
                ],
            }
        )
    if ordered_slugs:
        fig_ts.update_layout(title=f"Série diária PM2.5 - {labels_by_slug.get(ordered_slugs[0], ordered_slugs[0])}")
    fig_ts.update_layout(
        height=560,
        updatemenus=[{"buttons": buttons, "direction": "down", "x": 0.0, "xanchor": "left", "y": 1.17, "yanchor": "top"}],
        yaxis_title="PM2.5",
        xaxis_title="Data",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    for boundary in ("2019-01-01", "2020-01-01"):
        fig_ts.add_vline(x=boundary, line_dash="dash", line_color="#111827", opacity=0.55)

    top_cols = [
        "rank_previsibilidade_pm25",
        "label",
        "score_previsibilidade_pm25",
        "classe_display",
        "cobertura_pct",
        "min_cobertura_pct_split",
        "picos_ge_threshold_pct",
        "split_balance_penalty",
    ]
    table_df = dashboard_df[top_cols].head(15).rename(columns=dashboard_labels)
    table_html = table_df.to_html(index=False, classes="data-table", border=0, float_format=lambda value: f"{value:.2f}")

    best = dashboard_df.iloc[0] if not dashboard_df.empty else None
    best_text = f"{best['label']} ({best['score_previsibilidade_pm25']:.1f})" if best is not None else "NA"
    html = f"""<!doctype html>
<html lang="pt-br">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>EDA PM2.5 OUTRAS_USINAS</title>
  <style>
    :root {{
      color-scheme: light;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f8fafc;
      color: #172033;
    }}
    body {{ margin: 0; }}
    header {{
      padding: 30px 36px 22px;
      background: #ffffff;
      border-bottom: 1px solid #d8dee9;
    }}
    h1 {{ margin: 0 0 8px; font-size: 28px; font-weight: 720; }}
    h2 {{ margin: 0 0 8px; font-size: 21px; line-height: 1.25; color: #111827; }}
    h3 {{ margin: 0 0 6px; font-size: 15px; color: #111827; }}
    p {{ margin: 0; color: #4b5563; line-height: 1.45; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace; }}
    main {{ padding: 24px 36px 40px; }}
    section {{
      margin: 0 0 24px;
      padding: 20px;
      background: #ffffff;
      border: 1px solid #d8dee9;
      border-radius: 8px;
    }}
    .section-head {{ margin-bottom: 14px; max-width: 1080px; }}
    .section-head p {{ font-size: 14px; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      margin-top: 18px;
    }}
    .metric {{
      border: 1px solid #d8dee9;
      border-radius: 8px;
      padding: 14px 16px;
      background: #fbfcfe;
    }}
    .metric strong {{ display: block; font-size: 20px; margin-top: 4px; color: #0f172a; }}
    .metric span {{ font-size: 12px; color: #5b6474; text-transform: uppercase; letter-spacing: .04em; }}
    .formula-box {{
      display: grid;
      gap: 8px;
      margin: 16px 0;
      padding: 14px 16px;
      background: #f8fafc;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
    }}
    .formula-box code {{
      display: block;
      overflow-x: auto;
      padding: 10px 12px;
      color: #0f172a;
      background: #e2e8f0;
      border-radius: 6px;
      white-space: nowrap;
    }}
    .formula-box span {{ color: #475569; font-size: 13px; }}
    .weight-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px;
      margin-top: 12px;
    }}
    .weight-grid div {{
      padding: 12px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #ffffff;
    }}
    .weight-grid strong {{ display: block; font-size: 18px; color: #0f766e; }}
    .weight-grid span {{ display: block; margin-top: 4px; font-size: 13px; color: #475569; }}
    .note-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 14px;
    }}
    .note-row span {{
      padding: 7px 10px;
      border-radius: 999px;
      background: #eef2ff;
      color: #27346b;
      font-size: 12px;
    }}
    .glossary {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 10px;
      margin: 14px 0 0;
    }}
    .glossary div {{
      padding: 12px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #fbfcfe;
    }}
    .glossary dt {{ margin: 0 0 4px; font-weight: 700; color: #111827; }}
    .glossary dd {{ margin: 0; color: #475569; font-size: 13px; line-height: 1.42; }}
    .table-wrap {{ overflow-x: auto; }}
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    .data-table th, .data-table td {{
      border-bottom: 1px solid #e5e7eb;
      padding: 8px 10px;
      text-align: left;
      vertical-align: top;
    }}
    .data-table th {{ background: #f1f5f9; }}
    .data-table tbody tr:nth-child(even) {{ background: #fbfdff; }}
    .plot-note {{
      margin: -4px 0 14px;
      color: #475569;
      font-size: 13px;
    }}
    @media (max-width: 720px) {{
      header, main {{ padding-left: 16px; padding-right: 16px; }}
      h1 {{ font-size: 23px; }}
      section {{ padding: 16px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>EDA PM2.5 - OUTRAS_USINAS</h1>
    <p>Dashboard interativo para comparar cobertura, picos, estabilidade temporal e equilíbrio entre treino, validação e teste.</p>
    <div class="cards">
      <div class="metric"><span>Usinas com PM2.5</span><strong>{len(dashboard_df)}</strong></div>
      <div class="metric"><span>Melhor candidata</span><strong>{best_text}</strong></div>
      <div class="metric"><span>Arquivos textuais</span><strong>docs/generated/eda_outras_usinas/metricas</strong></div>
    </div>
  </header>
  <main>
    {_dashboard_help_html(peak_threshold, jump_threshold)}
    <section>
      <div class="section-head">
        <h2>Top 15 para modelagem</h2>
        <p>Tabela ordenada pelo score final. A penalidade de splits é uma métrica de risco: menor é melhor.</p>
      </div>
      <div class="table-wrap">{table_html}</div>
    </section>
    <section>
      <div class="section-head">
        <h2>Ranking composto</h2>
        <p class="plot-note">Barras maiores indicam candidatas mais fortes. Passe o mouse para ver cobertura, pior split, picos e penalidade de splits.</p>
      </div>
      {_plot_html(fig_rank, True)}
    </section>
    <section>
      <div class="section-head">
        <h2>Cobertura versus picos</h2>
        <p class="plot-note">O canto inferior direito é o melhor caso: muita cobertura e baixa taxa de picos. O tamanho do ponto representa horas observadas.</p>
      </div>
      {_plot_html(fig_scatter, False)}
    </section>
    <section>
      <div class="section-head">
        <h2>Componentes do score</h2>
        <p class="plot-note">Cada coluna é uma nota percentílica de 0 a 100. Tons verdes indicam melhor desempenho naquele critério.</p>
      </div>
      {_plot_html(fig_components, False)}
    </section>
    <section>
      <div class="section-head">
        <h2>Equilíbrio entre splits</h2>
        <p class="plot-note">Compare se treino, validação e teste mantêm cobertura e P95 semelhantes. Grandes deslocamentos sugerem avaliação menos estável.</p>
      </div>
      {_plot_html(fig_split, False)}
    </section>
    <section>
      <div class="section-head">
        <h2>Série diária por usina</h2>
        <p class="plot-note">Use o seletor para trocar a usina. As linhas verticais marcam as fronteiras anuais usadas nos splits de calendário.</p>
      </div>
      {_plot_html(fig_ts, False)}
    </section>
  </main>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path


def run(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    station_glob: str = "*.csv",
    max_stations: int | None = None,
    make_plots: bool = False,
    peak_threshold: float = DEFAULT_PEAK_THRESHOLD,
    jump_threshold: float = DEFAULT_JUMP_THRESHOLD,
) -> dict[str, Path]:
    del make_plots
    metrics_dir = ensure_dir(output_root / "metricas")
    dashboard_dir = ensure_dir(output_root / "dashboard")
    split_config = load_split_config()
    files = limit_station_files(list_station_files(input_dir, station_glob), max_stations)
    if not files:
        raise FileNotFoundError(f"Nenhum CSV com PM2.5 encontrado em {input_dir} com glob {station_glob!r}.")

    station_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []
    balance_rows: list[dict[str, object]] = []
    daily_rows: list[dict[str, object]] = []
    peak_rows: list[dict[str, object]] = []

    for index, station_file in enumerate(files, start=1):
        print_progress(EDA_NAME, index, len(files), station_file.path.name)
        station_row, station_split_rows, balance_row, station_daily_rows, station_peak_rows = analyze_station(
            station_file,
            split_config,
            peak_threshold,
            jump_threshold,
        )
        station_rows.append(station_row)
        split_rows.extend(station_split_rows)
        balance_rows.append(balance_row)
        daily_rows.extend(station_daily_rows)
        peak_rows.extend(station_peak_rows)

    station_metrics = pd.DataFrame(station_rows)
    split_metrics = pd.DataFrame(split_rows)
    split_balance = pd.DataFrame(balance_rows)
    daily = pd.DataFrame(daily_rows)
    top_peaks = pd.DataFrame(peak_rows)
    scored = compute_scores(station_metrics, split_balance)

    paths = {
        "metricas_gerais": metrics_dir / "usina_pm25_metricas_gerais.csv",
        "metricas_por_split": metrics_dir / "usina_pm25_metricas_por_split.csv",
        "equilibrio_splits": metrics_dir / "usina_pm25_equilibrio_splits.csv",
        "ranking": metrics_dir / "usina_pm25_resumo_ranking.csv",
        "top_picos": metrics_dir / "usina_pm25_top_picos.csv",
        "serie_diaria_dashboard": metrics_dir / "usina_pm25_diario_dashboard.csv",
        "resumo_markdown": metrics_dir / "USINAS_PM25_RANKING_SUMMARY.md",
        "dashboard": dashboard_dir / "eda_pm25_outras_usinas.html",
    }
    write_csv(station_metrics, paths["metricas_gerais"])
    write_csv(split_metrics, paths["metricas_por_split"])
    write_csv(split_balance, paths["equilibrio_splits"])
    write_csv(scored, paths["ranking"])
    write_csv(top_peaks, paths["top_picos"])
    write_csv(daily, paths["serie_diaria_dashboard"])
    write_text_summary(scored, paths["resumo_markdown"], split_config)
    build_dashboard(scored, split_metrics, daily, paths["dashboard"])
    return paths


def main() -> None:
    parser = common_arg_parser("Gera metricas comparativas e dashboard Plotly para PM2.5 em OUTRAS_USINAS.")
    parser.add_argument("--peak-threshold", type=float, default=DEFAULT_PEAK_THRESHOLD)
    parser.add_argument("--jump-threshold", type=float, default=DEFAULT_JUMP_THRESHOLD)
    args = parser.parse_args()
    outputs = run(
        args.input_dir,
        args.output_root,
        args.station_glob,
        args.max_stations,
        args.make_static_plots,
        args.peak_threshold,
        args.jump_threshold,
    )
    print(f"Dashboard: {outputs['dashboard']}")
    print(f"Ranking: {outputs['ranking']}")


if __name__ == "__main__":
    main()
