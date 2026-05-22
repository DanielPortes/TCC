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
PM10_COL = "PM10"
SPLIT_ORDER = ["train", "val", "test"]
DEFAULT_PEAK_THRESHOLD = 35.0
DEFAULT_JUMP_THRESHOLD = 15.0
DEFAULT_SIGNIFICANT_GAP_HOURS = 168
MIN_KS_OBS = 30
MIN_AUX_PAIRS = 30
AUX_CORR_REFERENCE = 0.70

POLLUTANT_CONTEXT_COLS = [
    "PM10",
    "PTS",
    "Partículas Totais (µg/m3)",
    "Ozônio",
    "Dióxido de Enxofre",
    "Dióxido de Nitrogênio",
    "Monóxido de Nitrogênio",
    "Óxidos de Nitrogênio",
    "Monóxido de Carbono",
    "HCT (ppm)",
    "CH4 (ppm)",
    "HCNM (ppm)",
    "Benzeno (ppb)",
    "Tolueno (ppb)",
    "Etil Benzeno (ppb)",
    "Para e Meta Xileno (ppb)",
    "Orto Xileno (ppb)",
]
METEO_CONTEXT_COLS = [
    "Temperatura",
    "Umidade Relativa",
    "Velocidade do Vento",
    "Direção do Vento",
    "Precipitação",
    "Radiação Solar",
    "Pressão Atmosférica",
]
AUXILIARY_CONTEXT_COLS = POLLUTANT_CONTEXT_COLS + METEO_CONTEXT_COLS
VARIABLE_CATEGORY = {
    **{col: "poluente_auxiliar" for col in POLLUTANT_CONTEXT_COLS},
    **{col: "meteorologia" for col in METEO_CONTEXT_COLS},
}


@dataclass(frozen=True)
class SplitConfig:
    train_fraction: float = 0.60
    val_fraction: float = 0.20
    test_fraction: float = 0.20
    source: str = "dataset completo por estacao; secoes temporais relativas 60/20/20"


def load_split_config() -> SplitConfig:
    """Use each station's complete available timeline for the EDA ranking."""
    return SplitConfig()


def _split_labels(index: pd.DatetimeIndex, split_config: SplitConfig) -> pd.Series:
    if index.empty:
        return pd.Series(dtype="object", index=index)

    n_hours = len(index)
    train_end = int(round(n_hours * split_config.train_fraction))
    val_end = int(round(n_hours * (split_config.train_fraction + split_config.val_fraction)))

    if n_hours >= 3:
        train_end = min(max(train_end, 1), n_hours - 2)
        val_end = min(max(val_end, train_end + 1), n_hours - 1)
    elif n_hours == 2:
        train_end = 1
        val_end = 2
    else:
        train_end = 1
        val_end = 1

    labels = np.empty(n_hours, dtype=object)
    labels[:train_end] = "train"
    labels[train_end:val_end] = "val"
    labels[val_end:] = "test"
    return pd.Series(labels, index=index, dtype="object")


def _dominant_split(values: pd.Series) -> str:
    values = values.dropna()
    if values.empty:
        return ""
    modes = values.mode()
    if modes.empty:
        return str(values.iloc[0])
    return str(modes.iloc[0])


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


def _clip_ratio(value: float, denominator: float) -> float:
    if not np.isfinite(value) or denominator <= 0:
        return 0.0
    return float(min(1.0, max(0.0, value / denominator)))


def _auxiliary_utility(pair_coverage_pct: float, abs_corr: float) -> float:
    pair_factor = _clip_ratio(pair_coverage_pct, 70.0)
    if not np.isfinite(abs_corr):
        return finite_or_nan(100.0 * pair_factor * 0.20)
    corr_factor = _clip_ratio(abs_corr, AUX_CORR_REFERENCE)
    return finite_or_nan(100.0 * pair_factor * (0.35 + 0.65 * corr_factor))


def _top_mean_score(values: pd.Series, top_n: int) -> float:
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if numeric.empty:
        return 0.0
    top_values = numeric.sort_values(ascending=False).head(top_n).tolist()
    if len(top_values) < top_n:
        top_values.extend([0.0] * (top_n - len(top_values)))
    return finite_or_nan(float(np.mean(top_values)))


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    numeric_values = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    numeric_weights = pd.to_numeric(weights, errors="coerce").replace([np.inf, -np.inf], np.nan)
    mask = numeric_values.notna() & numeric_weights.notna() & (numeric_weights > 0)
    if not mask.any():
        return float("nan")
    return finite_or_nan(float(np.average(numeric_values[mask], weights=numeric_weights[mask])))


def _auxiliary_context_rows(identity: dict[str, str], hourly_period: pd.DataFrame) -> list[dict[str, object]]:
    expected_hours = int(len(hourly_period))
    target = hourly_period[TARGET_COL] if TARGET_COL in hourly_period.columns else pd.Series(index=hourly_period.index, dtype=float)
    pm25_observed = int(target.notna().sum())

    rows: list[dict[str, object]] = []
    for variable in AUXILIARY_CONTEXT_COLS:
        if variable in hourly_period.columns:
            series = hourly_period[variable]
        else:
            series = pd.Series(np.nan, index=hourly_period.index, name=variable, dtype=float)
        values = series.dropna()
        observed = int(len(values))
        coverage_pct = observed * 100.0 / expected_hours if expected_hours else np.nan

        pair = pd.concat([target.rename(TARGET_COL), series.rename(variable)], axis=1).dropna()
        n_pairs = int(len(pair))
        pair_coverage_pct = n_pairs * 100.0 / expected_hours if expected_hours else np.nan
        pair_pct_pm25_observed = n_pairs * 100.0 / pm25_observed if pm25_observed else np.nan
        pearson = np.nan
        spearman = np.nan
        if n_pairs >= MIN_AUX_PAIRS and pair[TARGET_COL].nunique() > 1 and pair[variable].nunique() > 1:
            pearson = float(pair[TARGET_COL].corr(pair[variable], method="pearson"))
            spearman = float(pair[TARGET_COL].corr(pair[variable], method="spearman"))
        abs_corr = abs(pearson) if pd.notna(pearson) else np.nan

        rows.append(
            {
                **identity,
                "variavel": variable,
                "categoria_variavel": VARIABLE_CATEGORY.get(variable, "outra"),
                "horas_esperadas": expected_hours,
                "horas_observadas": observed,
                "cobertura_pct": finite_or_nan(coverage_pct),
                "pares_validos_pm25": n_pairs,
                "cobertura_pares_pct": finite_or_nan(pair_coverage_pct),
                "pares_pct_pm25_observado": finite_or_nan(pair_pct_pm25_observed),
                "correlacao_pearson_pm25": finite_or_nan(pearson),
                "correlacao_spearman_pm25": finite_or_nan(spearman),
                "abs_correlacao_pearson_pm25": finite_or_nan(abs_corr),
                "score_utilidade_variavel": _auxiliary_utility(pair_coverage_pct, abs_corr),
            }
        )
    return rows


def _auxiliary_context_summary(identity: dict[str, str], variable_rows: list[dict[str, object]]) -> dict[str, object]:
    if not variable_rows:
        return {
            **identity,
            "score_pm10_contexto": 0.0,
            "score_poluentes_contexto": 0.0,
            "score_meteo_contexto": 0.0,
            "score_contexto_variaveis": 0.0,
            "pm10_cobertura_pares_pct": np.nan,
            "pm10_abs_correlacao_pm25": np.nan,
            "variaveis_auxiliares_validas": 0,
            "variaveis_auxiliares_cobertura_ge50": 0,
            "media_abs_correlacao_auxiliar_ponderada": np.nan,
            "top_variavel_correlacionada_pm25": "",
            "top_abs_correlacao_auxiliar_pm25": np.nan,
        }

    frame = pd.DataFrame(variable_rows)
    utility = pd.to_numeric(frame["score_utilidade_variavel"], errors="coerce").fillna(0.0)
    frame = frame.assign(score_utilidade_variavel=utility)

    pm10_rows = frame[frame["variavel"] == PM10_COL]
    pm10_score = float(pm10_rows["score_utilidade_variavel"].iloc[0]) if not pm10_rows.empty else 0.0
    pm10_pair_coverage = float(pm10_rows["cobertura_pares_pct"].iloc[0]) if not pm10_rows.empty else np.nan
    pm10_abs_corr = float(pm10_rows["abs_correlacao_pearson_pm25"].iloc[0]) if not pm10_rows.empty else np.nan

    pollutant_other = frame[(frame["categoria_variavel"] == "poluente_auxiliar") & (frame["variavel"] != PM10_COL)]
    meteo = frame[frame["categoria_variavel"] == "meteorologia"]
    pollutant_score = _top_mean_score(pollutant_other["score_utilidade_variavel"], top_n=3)
    meteo_score = _top_mean_score(meteo["score_utilidade_variavel"], top_n=3)
    context_score = finite_or_nan(0.50 * pm10_score + 0.30 * pollutant_score + 0.20 * meteo_score)

    valid_corr = frame[pd.to_numeric(frame["pares_validos_pm25"], errors="coerce") >= MIN_AUX_PAIRS].copy()
    valid_corr["abs_correlacao_pearson_pm25"] = pd.to_numeric(valid_corr["abs_correlacao_pearson_pm25"], errors="coerce")
    valid_corr["pares_validos_pm25"] = pd.to_numeric(valid_corr["pares_validos_pm25"], errors="coerce")
    valid_corr = valid_corr.dropna(subset=["abs_correlacao_pearson_pm25"])
    if valid_corr.empty:
        top_variable = ""
        top_abs_corr = np.nan
    else:
        top_row = valid_corr.sort_values("abs_correlacao_pearson_pm25", ascending=False).iloc[0]
        top_variable = str(top_row["variavel"])
        top_abs_corr = float(top_row["abs_correlacao_pearson_pm25"])

    return {
        **identity,
        "score_pm10_contexto": finite_or_nan(pm10_score),
        "score_poluentes_contexto": finite_or_nan(pollutant_score),
        "score_meteo_contexto": finite_or_nan(meteo_score),
        "score_contexto_variaveis": context_score,
        "pm10_cobertura_pares_pct": finite_or_nan(pm10_pair_coverage),
        "pm10_abs_correlacao_pm25": finite_or_nan(pm10_abs_corr),
        "variaveis_auxiliares_validas": int((pd.to_numeric(frame["pares_validos_pm25"], errors="coerce") >= MIN_AUX_PAIRS).sum()),
        "variaveis_auxiliares_cobertura_ge50": int((pd.to_numeric(frame["cobertura_pares_pct"], errors="coerce") >= 50.0).sum()),
        "media_abs_correlacao_auxiliar_ponderada": _weighted_mean(
            valid_corr["abs_correlacao_pearson_pm25"],
            valid_corr["pares_validos_pm25"],
        ),
        "top_variavel_correlacionada_pm25": top_variable,
        "top_abs_correlacao_auxiliar_pm25": finite_or_nan(top_abs_corr),
    }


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


def _daily_rows(identity: dict[str, str], series: pd.Series, labels: pd.Series) -> list[dict[str, object]]:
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
    daily_split = labels.reindex(series.index).resample("D").agg(_dominant_split) if not labels.empty else pd.Series(dtype="object")
    rows = []
    for timestamp, row in daily.iterrows():
        rows.append(
            {
                **identity,
                "data": timestamp.date().isoformat(),
                "split": daily_split.get(timestamp, ""),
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
    labels: pd.Series,
    top_n: int = 20,
) -> list[dict[str, object]]:
    values = series.dropna().sort_values(ascending=False).head(top_n)
    label_by_time = labels.reindex(series.index) if not labels.empty else pd.Series(dtype="object")
    rows = []
    for rank, (timestamp, value) in enumerate(values.items(), start=1):
        rows.append(
            {
                **identity,
                "rank_pm25": rank,
                "timestamp": timestamp,
                "split": label_by_time.get(timestamp, ""),
                "pm25": finite_or_nan(float(value)),
            }
        )
    return rows


def _continuity_rows(
    identity: dict[str, str],
    series: pd.Series,
    significant_gap_hours: int,
) -> list[dict[str, object]]:
    """Build coarse continuity intervals split only at large PM2.5 gaps."""
    if series.empty:
        return []

    series = series.sort_index()
    significant_gaps = [
        (start, end, hours)
        for start, end, hours in split_nan_runs(series.isna())
        if hours >= significant_gap_hours
    ]
    rows: list[dict[str, object]] = []

    def append_observed_block(start: pd.Timestamp, end: pd.Timestamp) -> None:
        if end < start:
            return
        block = series.loc[start:end]
        observed = int(block.notna().sum())
        if observed <= 0:
            return
        expected = int(len(block))
        small_gaps = [hours for _, _, hours in split_nan_runs(block.isna()) if hours < significant_gap_hours]
        rows.append(
            {
                **identity,
                "tipo_intervalo": "dados_pm25",
                "inicio": start,
                "fim": end,
                "fim_exclusivo": end + pd.Timedelta(hours=1),
                "duracao_h": expected,
                "duracao_dias": finite_or_nan(expected / 24.0),
                "horas_observadas": observed,
                "cobertura_pct_intervalo": finite_or_nan(observed * 100.0 / expected if expected else np.nan),
                "maior_gap_interno_h": int(max(small_gaps, default=0)),
                "gap_threshold_h": int(significant_gap_hours),
            }
        )

    block_start = pd.Timestamp(series.index.min())
    period_end = pd.Timestamp(series.index.max())
    for gap_start, gap_end, gap_hours in significant_gaps:
        gap_start = pd.Timestamp(gap_start)
        gap_end = pd.Timestamp(gap_end)
        append_observed_block(block_start, gap_start - pd.Timedelta(hours=1))
        rows.append(
            {
                **identity,
                "tipo_intervalo": "gap_relevante",
                "inicio": gap_start,
                "fim": gap_end,
                "fim_exclusivo": gap_end + pd.Timedelta(hours=1),
                "duracao_h": int(gap_hours),
                "duracao_dias": finite_or_nan(gap_hours / 24.0),
                "horas_observadas": 0,
                "cobertura_pct_intervalo": 0.0,
                "maior_gap_interno_h": int(gap_hours),
                "gap_threshold_h": int(significant_gap_hours),
            }
        )
        block_start = gap_end + pd.Timedelta(hours=1)

    append_observed_block(block_start, period_end)
    return rows


def analyze_station(
    station_file: StationFile,
    split_config: SplitConfig,
    peak_threshold: float,
    jump_threshold: float,
    significant_gap_hours: int,
) -> tuple[
    dict[str, object],
    list[dict[str, object]],
    dict[str, object],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    dict[str, object],
    list[dict[str, object]],
]:
    df, load_metadata = read_station_csv(station_file.path, columns=[DATE_COL, TARGET_COL, *AUXILIARY_CONTEXT_COLS])
    identity = station_identity(df, station_file)
    hourly = hourly_numeric_frame(df, [TARGET_COL, *AUXILIARY_CONTEXT_COLS])
    period_index = hourly.index
    if TARGET_COL not in hourly.columns:
        hourly_period = hourly.reindex(period_index).copy()
        hourly_period[TARGET_COL] = np.nan
    else:
        hourly_period = hourly.reindex(period_index)

    labels = _split_labels(hourly_period.index, split_config)
    series_all = hourly_period[TARGET_COL]
    dataset_series = series_all
    dataset_values = dataset_series.dropna()
    dataset_expected_hours = int(len(dataset_series))
    dataset_observed_hours = int(len(dataset_values))
    dataset_coverage_pct = dataset_observed_hours * 100.0 / dataset_expected_hours if dataset_expected_hours else np.nan
    score_period_start = series_all.index.min() if len(series_all) else pd.NaT
    score_period_end = series_all.index.max() if len(series_all) else pd.NaT

    overall_row = _pm25_metric_row(identity, "all", series_all, peak_threshold, jump_threshold)
    overall_row.update(
        {
            "arquivo": station_file.path.name,
            "linhas_csv": int(load_metadata["raw_rows"]),
            "datas_invalidas": int(load_metadata["invalid_datetime_rows"]),
            "timestamps_duplicados": int(load_metadata["duplicate_timestamps"]),
            "analysis_scope": "dataset_completo",
            "split_strategy": split_config.source,
            "split_train_fraction": split_config.train_fraction,
            "split_val_fraction": split_config.val_fraction,
            "split_test_fraction": split_config.test_fraction,
            "periodo_score_inicio": score_period_start,
            "periodo_score_fim": score_period_end,
            "primeiro_pm25_valido": series_all.dropna().index.min() if series_all.notna().any() else pd.NaT,
            "ultimo_pm25_valido": series_all.dropna().index.max() if series_all.notna().any() else pd.NaT,
            "dataset_inicio": score_period_start,
            "dataset_fim": score_period_end,
            "horas_esperadas_dataset": dataset_expected_hours,
            "horas_pm25_validas_dataset": dataset_observed_hours,
            "cobertura_pm25_dataset_pct": finite_or_nan(dataset_coverage_pct),
            "primeiro_pm25_valido_dataset": dataset_values.index.min() if dataset_observed_hours else pd.NaT,
            "ultimo_pm25_valido_dataset": dataset_values.index.max() if dataset_observed_hours else pd.NaT,
        }
    )

    split_rows = []
    split_series = {}
    for split_name in SPLIT_ORDER:
        split_series[split_name] = series_all[labels == split_name]
        split_rows.append(_pm25_metric_row(identity, split_name, split_series[split_name], peak_threshold, jump_threshold))

    balance_row = _split_balance_row(identity, split_rows, split_series)
    daily_rows = _daily_rows(identity, series_all, labels)
    top_peaks = _top_peak_rows(identity, series_all, labels)
    continuity_rows = _continuity_rows(identity, series_all, significant_gap_hours)
    context_variable_rows = _auxiliary_context_rows(identity, hourly_period)
    context_row = _auxiliary_context_summary(identity, context_variable_rows)
    return overall_row, split_rows, balance_row, daily_rows, top_peaks, continuity_rows, context_row, context_variable_rows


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
    observed = pd.to_numeric(pd.Series([row.get("horas_observadas", 0)]), errors="coerce").iloc[0]
    coverage = pd.to_numeric(pd.Series([row.get("cobertura_pct", np.nan)]), errors="coerce").iloc[0]
    missing_splits = pd.to_numeric(pd.Series([row.get("split_missing_count", 0)]), errors="coerce").iloc[0]
    if not np.isfinite(observed) or observed <= 0:
        return "sem pm25 valido"
    if not np.isfinite(coverage) or coverage < 40 or missing_splits > 0:
        return "baixa cobertura para treino"
    if row["score_previsibilidade_pm25"] >= 75:
        return "candidata forte"
    if row["score_previsibilidade_pm25"] >= 60:
        return "candidata intermediaria"
    return "instavel ou com picos"


def compute_scores(
    station_metrics: pd.DataFrame,
    split_balance: pd.DataFrame,
    station_context: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = station_metrics.merge(
        split_balance.drop(columns=["arquivo", "municipio", "estacao", "rotulo"], errors="ignore"),
        on="usina_slug",
        how="left",
        suffixes=("", "_split"),
    )
    if station_context is not None and not station_context.empty:
        df = df.merge(
            station_context.drop(columns=["arquivo", "municipio", "estacao", "rotulo"], errors="ignore"),
            on="usina_slug",
            how="left",
        )
    else:
        for col in [
            "score_pm10_contexto",
            "score_poluentes_contexto",
            "score_meteo_contexto",
            "score_contexto_variaveis",
            "pm10_cobertura_pares_pct",
            "pm10_abs_correlacao_pm25",
            "media_abs_correlacao_auxiliar_ponderada",
            "top_abs_correlacao_auxiliar_pm25",
        ]:
            df[col] = np.nan
        df["variaveis_auxiliares_validas"] = 0
        df["variaveis_auxiliares_cobertura_ge50"] = 0
        df["top_variavel_correlacionada_pm25"] = ""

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
    df["score_pm10_contexto"] = pd.to_numeric(df["score_pm10_contexto"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=100.0)
    df["score_contexto_variaveis"] = (
        pd.to_numeric(df["score_contexto_variaveis"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=100.0)
    )
    df["score_previsibilidade_pm25_pm10"] = 0.90 * df["score_previsibilidade_pm25"] + 0.10 * df["score_pm10_contexto"]
    df["score_previsibilidade_multivariavel"] = (
        0.85 * df["score_previsibilidade_pm25"] + 0.15 * df["score_contexto_variaveis"]
    )
    df["rank_previsibilidade_pm25_pm10"] = df["score_previsibilidade_pm25_pm10"].rank(method="min", ascending=False).astype(int)
    df["rank_previsibilidade_multivariavel"] = (
        df["score_previsibilidade_multivariavel"].rank(method="min", ascending=False).astype(int)
    )
    df["classe_analise"] = df.apply(_classify_station, axis=1)

    order_cols = [
        "rank_previsibilidade_pm25",
        "rank_previsibilidade_pm25_pm10",
        "rank_previsibilidade_multivariavel",
        "score_previsibilidade_pm25",
        "score_previsibilidade_pm25_pm10",
        "score_previsibilidade_multivariavel",
        "classe_analise",
        "usina_slug",
        "municipio",
        "estacao",
        "rotulo",
        "analysis_scope",
        "split_strategy",
        "periodo_score_inicio",
        "periodo_score_fim",
        "horas_pm25_validas_dataset",
        "cobertura_pm25_dataset_pct",
        "primeiro_pm25_valido_dataset",
        "ultimo_pm25_valido_dataset",
        "score_contexto_variaveis",
        "score_pm10_contexto",
        "score_poluentes_contexto",
        "score_meteo_contexto",
        "pm10_cobertura_pares_pct",
        "pm10_abs_correlacao_pm25",
        "variaveis_auxiliares_validas",
        "variaveis_auxiliares_cobertura_ge50",
        "media_abs_correlacao_auxiliar_ponderada",
        "top_variavel_correlacionada_pm25",
        "top_abs_correlacao_auxiliar_pm25",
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
    period_start = pd.to_datetime(scored.get("periodo_score_inicio"), errors="coerce").min() if not scored.empty else pd.NaT
    period_end = pd.to_datetime(scored.get("periodo_score_fim"), errors="coerce").max() if not scored.empty else pd.NaT
    period_label = "NA"
    if pd.notna(period_start) and pd.notna(period_end):
        period_label = f"{period_start} ate {period_end}"
    lines = [
        "# Ranking PM2.5 - OUTRAS_USINAS",
        "",
        "- Escopo analisado: dataset completo de cada arquivo consolidado.",
        f"- Janela global coberta pelos datasets: `{period_label}`",
        f"- Split temporal relativo: train `{split_config.train_fraction:.0%}`, val `{split_config.val_fraction:.0%}`, test `{split_config.test_fraction:.0%}` de cada dataset.",
        "- Score PM2.5+PM10: `0.90*score_pm25 + 0.10*score_pm10_contexto`.",
        "- Score multivariavel: `0.85*score_pm25 + 0.15*score_contexto_variaveis`.",
        "- O contexto de variaveis combina PM10 (50%), outros poluentes (30%) e meteorologia (20%); cada variavel ganha utilidade por cobertura pareada com PM2.5 e correlacao absoluta.",
        "",
        "## Top candidatas por score PM2.5 puro",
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
    lines.extend(["", "## Top por score PM2.5 + PM10", ""])
    pm10_top = scored.sort_values("rank_previsibilidade_pm25_pm10")
    lines.extend(
        _markdown_table(
            pm10_top,
            [
                "rank_previsibilidade_pm25_pm10",
                "usina_slug",
                "score_previsibilidade_pm25_pm10",
                "score_previsibilidade_pm25",
                "score_pm10_contexto",
                "pm10_cobertura_pares_pct",
                "pm10_abs_correlacao_pm25",
            ],
            12,
        )
    )
    lines.extend(["", "## Top por score multivariavel compacto", ""])
    multi_top = scored.sort_values("rank_previsibilidade_multivariavel")
    lines.extend(
        _markdown_table(
            multi_top,
            [
                "rank_previsibilidade_multivariavel",
                "usina_slug",
                "score_previsibilidade_multivariavel",
                "score_previsibilidade_pm25",
                "score_contexto_variaveis",
                "variaveis_auxiliares_cobertura_ge50",
                "media_abs_correlacao_auxiliar_ponderada",
                "top_variavel_correlacionada_pm25",
            ],
            12,
        )
    )
    lines.extend(["", "## Menos picos PM2.5 >= limiar", ""])
    low_peak = scored.sort_values(["picos_ge_threshold_pct", "cobertura_pct"], ascending=[True, False])
    lines.extend(_markdown_table(low_peak, ["usina_slug", "cobertura_pct", "picos_ge_threshold_pct", "score_menos_picos"], 15))
    lines.extend(["", "## Secoes temporais mais equilibradas", ""])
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
    "rank_previsibilidade_pm25_pm10": "Rank PM2.5+PM10",
    "rank_previsibilidade_multivariavel": "Rank multivariável",
    "label": "Usina",
    "usina_slug": "ID técnico",
    "score_previsibilidade_pm25": "Score PM2.5 (0-100)",
    "score_previsibilidade_pm25_pm10": "Score PM2.5+PM10 (0-100)",
    "score_previsibilidade_multivariavel": "Score multivariável (0-100)",
    "score_contexto_variaveis": "Contexto variáveis (0-100)",
    "score_pm10_contexto": "Contexto PM10 (0-100)",
    "classe_analise": "Classe de análise",
    "cobertura_pct": "Cobertura PM2.5 no dataset (%)",
    "min_cobertura_pct_split": "Menor cobertura nas seções (%)",
    "cobertura_pm25_dataset_pct": "Cobertura PM2.5 no dataset (%)",
    "horas_pm25_validas_dataset": "Horas PM2.5 no dataset",
    "primeiro_pm25_valido_dataset": "Primeiro PM2.5 no dataset",
    "ultimo_pm25_valido_dataset": "Último PM2.5 no dataset",
    "pm10_cobertura_pares_pct": "Cobertura pareada PM10/PM2.5 (%)",
    "pm10_abs_correlacao_pm25": "|corr| PM10 x PM2.5",
    "variaveis_auxiliares_cobertura_ge50": "Variáveis aux. com cobertura >=50%",
    "media_abs_correlacao_auxiliar_ponderada": "|corr| média ponderada",
    "picos_ge_threshold_pct": "Picos >= limiar (%)",
    "saltos_ge_threshold_pct": "Saltos >= limiar (%)",
    "split_balance_penalty": "Penalidade de seções temporais",
    "persistencia_mae_24h_norm_iqr": "Persistência 24h / IQR",
    "horas_observadas": "Horas observadas no dataset",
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
    "score_equilibrio_splits": "Equilíbrio seções",
}


def _build_continuity_figure(
    score_df: pd.DataFrame,
    continuity: pd.DataFrame,
    dashboard_labels: dict[str, str],
    significant_gap_hours: int,
    score_period_label: str,
) -> go.Figure:
    if continuity.empty or score_df.empty:
        fig = go.Figure()
        fig.update_layout(
            height=360,
            title="Continuidade PM2.5 no dataset completo",
            annotations=[
                {
                    "text": "Sem dados de continuidade para exibir.",
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.5,
                    "y": 0.5,
                    "showarrow": False,
                }
            ],
        )
        return fig

    labels = score_df[["usina_slug", "label", "rank_previsibilidade_pm25", "score_previsibilidade_pm25"]].copy()
    labels["label_ranked"] = labels.apply(
        lambda row: f"{int(row['rank_previsibilidade_pm25']):02d}. {row['label']}",
        axis=1,
    )
    plot_df = continuity.merge(labels, on="usina_slug", how="inner")
    plot_df = plot_df[plot_df["tipo_intervalo"].isin(["dados_pm25", "gap_relevante"])].copy()
    if plot_df.empty:
        return _build_continuity_figure(score_df, pd.DataFrame(), dashboard_labels, significant_gap_hours, score_period_label)

    plot_df["inicio"] = pd.to_datetime(plot_df["inicio"])
    plot_df["fim_exclusivo"] = pd.to_datetime(plot_df["fim_exclusivo"])
    plot_df["tipo_display"] = plot_df["tipo_intervalo"].map(
        {
            "dados_pm25": "Trecho com PM2.5",
            "gap_relevante": f"Gap >= {significant_gap_hours / 24:g} dias",
        }
    )
    label_order = labels.sort_values("rank_previsibilidade_pm25")["label_ranked"].tolist()
    fig = px.timeline(
        plot_df,
        x_start="inicio",
        x_end="fim_exclusivo",
        y="label_ranked",
        color="tipo_display",
        color_discrete_map={
            "Trecho com PM2.5": "#0f766e",
            f"Gap >= {significant_gap_hours / 24:g} dias": "#dc2626",
        },
        category_orders={"label_ranked": label_order},
        hover_data={
            "usina_slug": True,
            "score_previsibilidade_pm25": ":.1f",
            "duracao_dias": ":.1f",
            "horas_observadas": ":.0f",
            "cobertura_pct_intervalo": ":.1f",
            "maior_gap_interno_h": ":.0f",
            "label_ranked": False,
            "tipo_intervalo": False,
            "tipo_display": False,
        },
        labels={
            **dashboard_labels,
            "label_ranked": "Usina",
            "tipo_display": "Intervalo",
            "inicio": "Início",
            "fim_exclusivo": "Fim",
            "duracao_dias": "Duração (dias)",
            "horas_observadas": "Horas PM2.5 no intervalo",
            "cobertura_pct_intervalo": "Cobertura do intervalo (%)",
            "maior_gap_interno_h": "Maior gap interno menor que o limiar (h)",
        },
        title="Continuidade PM2.5 no dataset completo",
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        height=max(760, 24 * len(label_order) + 180),
        margin=dict(l=230, r=30, t=70, b=55),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _dashboard_help_html(peak_threshold: float, jump_threshold: float) -> str:
    peak_label = f"{peak_threshold:g}"
    jump_label = f"{jump_threshold:g}"
    return f"""
    <section class="guide-section">
      <div class="section-head">
        <h2>Como ler este ranking</h2>
        <p>O objetivo é separar estações com sinal de PM2.5 mais útil para modelagem usando todo o período disponível de cada dataset: boa cobertura, poucos picos extremos, menor ruído e seções temporais parecidas entre si.</p>
      </div>
      <div class="formula-box">
        <strong>Score final de previsibilidade PM2.5</strong>
        <code>score_base = 0.15*cobertura + 0.10*continuidade + 0.15*baixa_variabilidade + 0.20*menos_picos + 0.20*persistência + 0.10*sinal_temporal + 0.10*equilíbrio_seções</code>
        <code>score_final = score_base * (0.35 + 0.65 * fator_disponibilidade) * fator_seções_ausentes</code>
        <code>score_pm25_pm10 = 0.90*score_final + 0.10*score_pm10_contexto</code>
        <code>score_multivariavel = 0.85*score_final + 0.15*score_contexto_variaveis</code>
        <code>fator_disponibilidade = 0.55*clip(cobertura/70) + 0.45*clip(menor_cobertura_secao/40)</code>
        <span>O score PM2.5 puro fica como eixo principal. Cada estação é avaliada no próprio dataset completo, sem limitar a análise a um calendário fixo. Para medir estabilidade temporal, o dataset de cada estação é dividido em blocos relativos 60/20/20.</span>
      </div>
      <div class="weight-grid">
        <div><strong>15%</strong><span>Cobertura total de PM2.5</span></div>
        <div><strong>10%</strong><span>Continuidade, usando a maior lacuna</span></div>
        <div><strong>15%</strong><span>Baixa variabilidade robusta</span></div>
        <div><strong>20%</strong><span>Menos picos e saltos bruscos</span></div>
        <div><strong>20%</strong><span>Persistência 24h mais previsível</span></div>
        <div><strong>10%</strong><span>Sinal temporal diário/sazonal</span></div>
        <div><strong>10%</strong><span>Equilíbrio entre início, meio e fim</span></div>
      </div>
      <div class="note-row">
        <span><strong>Limiar de pico:</strong> PM2.5 >= {peak_label}</span>
        <span><strong>Limiar de salto:</strong> variação horária absoluta >= {jump_label}</span>
        <span><strong>Seções temporais:</strong> train 60%, val 20% e test 20% dentro de cada dataset</span>
      </div>
    </section>
    <section class="guide-section">
      <div class="section-head">
        <h2>Glossário das métricas</h2>
        <p>Use estes nomes para interpretar a tabela, os hovers dos gráficos e os CSVs em <code>docs/generated/eda_outras_usinas/metricas</code>.</p>
      </div>
      <dl class="glossary">
        <div><dt>Score PM2.5 (0-100)</dt><dd>Nota composta do ranking. Maior indica uma série mais promissora para previsão.</dd></div>
        <div><dt>Cobertura PM2.5 no dataset (%)</dt><dd>Percentual de horas esperadas que possuem PM2.5 válido em todo o arquivo consolidado da estação.</dd></div>
        <div><dt>Menor cobertura nas seções (%)</dt><dd>Pior cobertura entre início, meio e fim do dataset. Evita escolher usinas boas só em um trecho curto.</dd></div>
        <div><dt>Picos >= limiar (%)</dt><dd>Percentual de observações de PM2.5 acima do limiar de pico. Menor costuma ser mais estável.</dd></div>
        <div><dt>Saltos >= limiar (%)</dt><dd>Percentual de mudanças horárias absolutas acima do limiar de salto. Mede descontinuidades bruscas.</dd></div>
        <div><dt>Persistência 24h / IQR</dt><dd>Erro MAE de usar o mesmo horário do dia anterior como previsão, normalizado pelo IQR. Menor é mais previsível.</dd></div>
        <div><dt>Penalidade de seções temporais</dt><dd>Quanto menor, mais parecidos são início, meio e fim do dataset em cobertura, distribuição, média, P95 e taxa de picos.</dd></div>
        <div><dt>Contexto variáveis</dt><dd>Nota de 0 a 100 calculada com cobertura pareada e correlação absoluta contra PM2.5. PM10 pesa 50%, outros poluentes 30% e meteorologia 20%.</dd></div>
        <div><dt>Componentes do score</dt><dd>Notas percentílicas de 0 a 100. Verde alto no mapa de calor significa melhor naquele critério.</dd></div>
      </dl>
    </section>
    """


def build_dashboard(
    scored: pd.DataFrame,
    split_metrics: pd.DataFrame,
    daily: pd.DataFrame,
    continuity: pd.DataFrame,
    output_path: Path,
    peak_threshold: float = DEFAULT_PEAK_THRESHOLD,
    jump_threshold: float = DEFAULT_JUMP_THRESHOLD,
    significant_gap_hours: int = DEFAULT_SIGNIFICANT_GAP_HOURS,
) -> Path:
    ensure_dir(output_path.parent)
    dashboard_df = scored.copy()
    dashboard_df["label"] = dashboard_df["municipio"].astype(str) + " / " + dashboard_df["estacao"].astype(str)
    dashboard_df["classe_display"] = dashboard_df["classe_analise"].replace(
        {
            "candidata intermediaria": "candidata intermediária",
            "instavel ou com picos": "instável ou com picos",
            "sem pm25 valido": "sem PM2.5 válido",
        }
    )
    dashboard_df = dashboard_df.sort_values("rank_previsibilidade_pm25").reset_index(drop=True)
    score_df = dashboard_df.copy()
    period_start = pd.to_datetime(dashboard_df.get("periodo_score_inicio"), errors="coerce").min() if not dashboard_df.empty else pd.NaT
    period_end = pd.to_datetime(dashboard_df.get("periodo_score_fim"), errors="coerce").max() if not dashboard_df.empty else pd.NaT
    if pd.notna(period_start) and pd.notna(period_end):
        global_period_label = f"{period_start:%Y-%m-%d} a {period_end:%Y-%m-%d}"
    else:
        global_period_label = "NA"
    score_period_label = f"dataset completo de cada estação; janela global {global_period_label}"
    dashboard_labels = {
        **METRIC_LABELS,
        "classe_display": "Classe de análise",
        "picos_ge_threshold_pct": f"Picos >= {peak_threshold:g} (%)",
        "saltos_ge_threshold_pct": f"Saltos >= {jump_threshold:g} (%)",
    }

    fig_continuity = _build_continuity_figure(
        score_df,
        continuity,
        dashboard_labels,
        significant_gap_hours,
        score_period_label,
    )

    rank_plot = score_df.sort_values("score_previsibilidade_pm25", ascending=True)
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
            "score_previsibilidade_multivariavel": ":.1f",
            "score_contexto_variaveis": ":.1f",
            "cobertura_pct": ":.1f",
            "min_cobertura_pct_split": ":.1f",
            "picos_ge_threshold_pct": ":.2f",
            "split_balance_penalty": ":.1f",
        },
        labels=dashboard_labels,
        title="Ranking composto de previsibilidade PM2.5 no dataset completo",
    )
    fig_rank.update_coloraxes(colorbar_title="Score PM2.5")
    fig_rank.update_layout(height=max(620, 22 * len(rank_plot) + 160), margin=dict(l=210, r=30, t=70, b=45))

    fig_scatter = px.scatter(
        score_df,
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
            "score_contexto_variaveis": ":.1f",
            "pm10_abs_correlacao_pm25": ":.3f",
            "split_balance_penalty": ":.1f",
            "min_cobertura_pct_split": ":.1f",
            "score_previsibilidade_pm25": ":.1f",
        },
        labels=dashboard_labels,
        title="Cobertura versus pressão de picos no dataset completo",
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
    component_matrix = score_df.sort_values("score_previsibilidade_pm25", ascending=False).set_index("label")[component_cols]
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

    split_plot = split_metrics.merge(score_df[["usina_slug", "label", "score_previsibilidade_pm25"]], on="usina_slug", how="inner")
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
        labels={**dashboard_labels, "split": "Seção temporal"},
        title="Cobertura e p95 por seção temporal",
    )
    fig_split.update_layout(height=520)

    fig_ts = go.Figure()
    daily_plot = daily.copy()
    daily_plot["data"] = pd.to_datetime(daily_plot["data"])
    ordered_slugs = score_df.sort_values("score_previsibilidade_pm25", ascending=False)["usina_slug"].tolist()
    labels_by_slug = dict(zip(score_df["usina_slug"], score_df["label"]))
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
    top_cols = [
        "rank_previsibilidade_pm25",
        "label",
        "score_previsibilidade_pm25",
        "score_previsibilidade_multivariavel",
        "classe_display",
        "cobertura_pct",
        "min_cobertura_pct_split",
        "picos_ge_threshold_pct",
        "split_balance_penalty",
    ]
    table_df = score_df[top_cols].head(15).rename(columns=dashboard_labels)
    table_html = table_df.to_html(index=False, classes="data-table", border=0, float_format=lambda value: f"{value:.2f}")

    multi_cols = [
        "rank_previsibilidade_multivariavel",
        "label",
        "score_previsibilidade_multivariavel",
        "score_previsibilidade_pm25",
        "score_contexto_variaveis",
        "pm10_cobertura_pares_pct",
        "pm10_abs_correlacao_pm25",
        "variaveis_auxiliares_cobertura_ge50",
    ]
    multi_table_df = (
        score_df.sort_values("rank_previsibilidade_multivariavel")[multi_cols]
        .head(12)
        .rename(columns=dashboard_labels)
    )
    multi_table_html = multi_table_df.to_html(index=False, classes="data-table", border=0, float_format=lambda value: f"{value:.2f}")

    best = score_df.iloc[0] if not score_df.empty else None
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
    .empty-note {{
      padding: 10px 12px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #fbfcfe;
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
    <p>Dashboard interativo para comparar cobertura, picos, estabilidade temporal e equilíbrio entre seções temporais usando o dataset completo de cada estação.</p>
    <div class="cards">
      <div class="metric"><span>Usinas analisadas</span><strong>{len(score_df)}</strong></div>
      <div class="metric"><span>Escopo</span><strong>dataset completo</strong></div>
      <div class="metric"><span>Janela global</span><strong>{global_period_label}</strong></div>
      <div class="metric"><span>Melhor candidata</span><strong>{best_text}</strong></div>
      <div class="metric"><span>Arquivos textuais</span><strong>docs/generated/eda_outras_usinas/metricas</strong></div>
    </div>
  </header>
  <main>
    {_dashboard_help_html(peak_threshold, jump_threshold)}
    <section>
      <div class="section-head">
        <h2>Top 15 para modelagem</h2>
        <p>Tabela ordenada pelo score PM2.5 puro no dataset completo de cada estação. A penalidade de seções temporais é uma métrica de risco: menor é melhor.</p>
      </div>
      <div class="table-wrap">{table_html}</div>
    </section>
    <section>
      <div class="section-head">
        <h2>Continuidade PM2.5</h2>
        <p class="plot-note">Barras verdes mostram trechos com PM2.5 e barras vermelhas destacam apenas gaps relevantes, definidos aqui como lacunas de pelo menos {significant_gap_hours / 24:g} dias. A ordem segue o ranking PM2.5.</p>
      </div>
      {_plot_html(fig_continuity, True)}
    </section>
    <section>
      <div class="section-head">
        <h2>Top com contexto multivariável</h2>
        <p>Reordenação compacta que usa PM10, outros poluentes e meteorologia como ajuste proporcional por cobertura pareada e correlação com PM2.5.</p>
      </div>
      <div class="table-wrap">{multi_table_html}</div>
    </section>
    <section>
      <div class="section-head">
        <h2>Ranking composto</h2>
        <p class="plot-note">Barras maiores indicam candidatas mais fortes quando todo o período disponível de cada dataset é considerado.</p>
      </div>
      {_plot_html(fig_rank, False)}
    </section>
    <section>
      <div class="section-head">
        <h2>Cobertura versus picos</h2>
        <p class="plot-note">O canto inferior direito é o melhor caso: muita cobertura e baixa taxa de picos. O tamanho do ponto representa horas observadas no dataset completo.</p>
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
        <h2>Equilíbrio entre seções temporais</h2>
        <p class="plot-note">Compare se início, meio e fim do dataset mantêm cobertura e P95 semelhantes. Grandes deslocamentos sugerem avaliação menos estável.</p>
      </div>
      {_plot_html(fig_split, False)}
    </section>
    <section>
      <div class="section-head">
        <h2>Série diária por usina</h2>
        <p class="plot-note">Use o seletor para trocar a usina e inspecionar todo o período disponível no dataset consolidado.</p>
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
    significant_gap_hours: int = DEFAULT_SIGNIFICANT_GAP_HOURS,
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
    continuity_rows: list[dict[str, object]] = []
    context_rows: list[dict[str, object]] = []
    context_variable_rows: list[dict[str, object]] = []

    for index, station_file in enumerate(files, start=1):
        print_progress(EDA_NAME, index, len(files), station_file.path.name)
        (
            station_row,
            station_split_rows,
            balance_row,
            station_daily_rows,
            station_peak_rows,
            station_continuity_rows,
            context_row,
            station_context_variable_rows,
        ) = analyze_station(
            station_file,
            split_config,
            peak_threshold,
            jump_threshold,
            significant_gap_hours,
        )
        station_rows.append(station_row)
        split_rows.extend(station_split_rows)
        balance_rows.append(balance_row)
        daily_rows.extend(station_daily_rows)
        peak_rows.extend(station_peak_rows)
        continuity_rows.extend(station_continuity_rows)
        context_rows.append(context_row)
        context_variable_rows.extend(station_context_variable_rows)

    station_metrics = pd.DataFrame(station_rows)
    split_metrics = pd.DataFrame(split_rows)
    split_balance = pd.DataFrame(balance_rows)
    daily = pd.DataFrame(daily_rows)
    top_peaks = pd.DataFrame(peak_rows)
    continuity = pd.DataFrame(continuity_rows)
    station_context = pd.DataFrame(context_rows)
    variable_context = pd.DataFrame(context_variable_rows)
    scored = compute_scores(station_metrics, split_balance, station_context)

    paths = {
        "metricas_gerais": metrics_dir / "usina_pm25_metricas_gerais.csv",
        "metricas_por_split": metrics_dir / "usina_pm25_metricas_por_split.csv",
        "equilibrio_splits": metrics_dir / "usina_pm25_equilibrio_splits.csv",
        "contexto_variaveis": metrics_dir / "usina_contexto_variaveis.csv",
        "contexto_variaveis_detalhado": metrics_dir / "usina_contexto_variaveis_detalhado.csv",
        "ranking": metrics_dir / "usina_pm25_resumo_ranking.csv",
        "top_picos": metrics_dir / "usina_pm25_top_picos.csv",
        "continuidade_pm25": metrics_dir / "usina_pm25_continuidade_dataset.csv",
        "serie_diaria_dashboard": metrics_dir / "usina_pm25_diario_dashboard.csv",
        "resumo_markdown": metrics_dir / "USINAS_PM25_RANKING_SUMMARY.md",
        "dashboard": dashboard_dir / "eda_pm25_outras_usinas.html",
    }
    write_csv(station_metrics, paths["metricas_gerais"])
    write_csv(split_metrics, paths["metricas_por_split"])
    write_csv(split_balance, paths["equilibrio_splits"])
    write_csv(station_context, paths["contexto_variaveis"])
    write_csv(variable_context, paths["contexto_variaveis_detalhado"])
    write_csv(scored, paths["ranking"])
    write_csv(top_peaks, paths["top_picos"])
    write_csv(continuity, paths["continuidade_pm25"])
    write_csv(daily, paths["serie_diaria_dashboard"])
    write_text_summary(scored, paths["resumo_markdown"], split_config)
    build_dashboard(scored, split_metrics, daily, continuity, paths["dashboard"], peak_threshold, jump_threshold, significant_gap_hours)
    return paths


def main() -> None:
    parser = common_arg_parser("Gera metricas comparativas e dashboard Plotly para PM2.5 em OUTRAS_USINAS.")
    parser.add_argument("--peak-threshold", type=float, default=DEFAULT_PEAK_THRESHOLD)
    parser.add_argument("--jump-threshold", type=float, default=DEFAULT_JUMP_THRESHOLD)
    parser.add_argument(
        "--significant-gap-hours",
        type=int,
        default=DEFAULT_SIGNIFICANT_GAP_HOURS,
        help="Limiar minimo, em horas, para destacar lacunas no grafico de continuidade.",
    )
    args = parser.parse_args()
    outputs = run(
        args.input_dir,
        args.output_root,
        args.station_glob,
        args.max_stations,
        args.make_static_plots,
        args.peak_threshold,
        args.jump_threshold,
        args.significant_gap_hours,
    )
    print(f"Dashboard: {outputs['dashboard']}")
    print(f"Ranking: {outputs['ranking']}")


if __name__ == "__main__":
    main()
