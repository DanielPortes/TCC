#!/usr/bin/env python3
"""
Stage 12: diagnostico de periodo/split e compressao de amplitude nas predicoes.

Objetivos:
1) Auditar qualidade dos dados PM2.5 por ano (dados brutos organizados).
2) Ranquear candidatos de recorte temporal + split fixed_days (sem leakage temporal).
3) Diagnosticar runs recentes (MLflow artifacts) quanto a suavizacao/underforecast.

Saidas:
- docs/generated/stage12_period_decoder/yearly_data_quality.csv
- docs/generated/stage12_period_decoder/period_split_candidates.csv
- docs/generated/stage12_period_decoder/run_overall_diagnostics.csv
- docs/generated/stage12_period_decoder/run_station_diagnostics.csv
- docs/generated/stage12_period_decoder/STAGE12_PERIOD_DECODER_REPORT.md
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import json
from src.data import datasets

try:
    from scipy.stats import ks_2samp  # type: ignore
except Exception:  # pragma: no cover
    ks_2samp = None


DATA_ROOT = Path("data/ibirite")
RAW_FILES = {
    "Cascata": DATA_ROOT / "estacoes/cascata_consolidado.csv",
    "Piratininga": DATA_ROOT / "estacoes/piratininga_consolidado.csv",
}
TARGET_COL = "PM2.5"
END_DATE = pd.Timestamp("2020-12-31 23:00:00")
TEST_DAYS = 180
VAL_DAYS_CANDIDATES = [180, 120, 105, 90]
START_DATE_CANDIDATES = [
    "2014-01-01 00:00:00",
    "2015-01-01 00:00:00",
    "2015-11-10 09:00:00",
    "2016-01-01 00:00:00",
    "2016-07-01 00:00:00",
    "2017-01-01 00:00:00",
]

OUTPUT_DIR = Path("docs/generated/stage12_period_decoder")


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


def _nan_run_lengths(series: pd.Series) -> np.ndarray:
    mask = series.isna()
    if not mask.any():
        return np.array([], dtype=int)
    groups = mask.ne(mask.shift()).cumsum()
    run_sizes = mask.groupby(groups).sum()
    run_is_nan = mask.groupby(groups).first()
    lengths = run_sizes[(run_is_nan) & (run_sizes > 0)]
    return lengths.to_numpy(dtype=int)


def _safe_quantile(series: pd.Series, q: float) -> float:
    if series.empty:
        return float("nan")
    return float(series.quantile(q))


def _safe_ks(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    if ks_2samp is not None:
        return float(ks_2samp(a, b).statistic)

    # Fallback simples sem scipy
    all_vals = np.sort(np.unique(np.concatenate([a, b])))
    cdf_a = np.searchsorted(np.sort(a), all_vals, side="right") / max(1, len(a))
    cdf_b = np.searchsorted(np.sort(b), all_vals, side="right") / max(1, len(b))
    return float(np.max(np.abs(cdf_a - cdf_b)))


def load_raw_long() -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for station, path in RAW_FILES.items():
        df = pd.read_csv(path, low_memory=False)
        df = _normalize_columns(df)
        if "Data e Hora" not in df.columns:
            raise ValueError(f"Coluna 'Data e Hora' ausente em {path}")
        if TARGET_COL not in df.columns:
            df[TARGET_COL] = np.nan
        frame = df[["Data e Hora", TARGET_COL]].copy()
        frame["Data e Hora"] = pd.to_datetime(frame["Data e Hora"], errors="coerce", format="mixed")
        frame = frame[frame["Data e Hora"].notna()].copy()
        frame["Estacao"] = station
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    return out


def build_wide_pm25(df_long: pd.DataFrame) -> pd.DataFrame:
    wide = (
        df_long
        .pivot(index="Data e Hora", columns="Estacao", values=TARGET_COL)
        .sort_index()
    )
    return wide


def yearly_quality_table(df_long: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    df = df_long.copy()
    df["year"] = df["Data e Hora"].dt.year
    for (station, year), g in df.groupby(["Estacao", "year"], sort=False):
        s = g[TARGET_COL]
        s_obs = s.dropna()
        diff_std = float(s_obs.diff().dropna().std()) if len(s_obs) > 1 else float("nan")
        gaps = _nan_run_lengths(s)
        rows.append(
            {
                "station": station,
                "year": int(year),
                "n_rows": int(len(s)),
                "n_observed": int(s.notna().sum()),
                "observed_rate": float(s.notna().mean()),
                "mean_pm25_obs": float(s_obs.mean()) if not s_obs.empty else float("nan"),
                "std_pm25_obs": float(s_obs.std()) if not s_obs.empty else float("nan"),
                "std_diff_pm25_obs": diff_std,
                "q95_pm25_obs": _safe_quantile(s_obs, 0.95),
                "q99_pm25_obs": _safe_quantile(s_obs, 0.99),
                "pct_ge_35_obs": float((s_obs >= 35).mean()) if not s_obs.empty else float("nan"),
                "pct_ge_50_obs": float((s_obs >= 50).mean()) if not s_obs.empty else float("nan"),
                "max_pm25_obs": float(s_obs.max()) if not s_obs.empty else float("nan"),
                "max_missing_gap_h": int(gaps.max()) if len(gaps) else 0,
                "mean_missing_gap_h": float(gaps.mean()) if len(gaps) else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["station", "year"]).reset_index(drop=True)


@dataclass
class SplitArrays:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _resolve_fixed_days_split(dates: Iterable[pd.Timestamp], val_days: int, test_days: int) -> SplitArrays | None:
    idx = pd.to_datetime(pd.Index(dates).unique()).sort_values()
    if len(idx) == 0:
        return None
    end_date = idx.max()
    test_cutoff = end_date - pd.Timedelta(days=int(test_days))
    val_cutoff = test_cutoff - pd.Timedelta(days=int(val_days))

    train = idx[idx <= val_cutoff].to_numpy()
    val = idx[(idx > val_cutoff) & (idx <= test_cutoff)].to_numpy()
    test = idx[idx > test_cutoff].to_numpy()

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        return None
    return SplitArrays(train=train, val=val, test=test)


def _split_stats_for_series(
    s: pd.Series,
    split_mask: pd.Series,
) -> Dict[str, float]:
    seg = s[split_mask]
    obs = seg.dropna()
    return {
        "n_total": int(len(seg)),
        "n_obs": int(len(obs)),
        "obs_rate": float(obs.size / max(1, seg.size)),
        "mean_obs": float(obs.mean()) if not obs.empty else float("nan"),
        "std_obs": float(obs.std()) if not obs.empty else float("nan"),
        "q95_obs": _safe_quantile(obs, 0.95),
        "q99_obs": _safe_quantile(obs, 0.99),
        "pct_ge_35_obs": float((obs >= 35).mean()) if not obs.empty else float("nan"),
        "pct_ge_50_obs": float((obs >= 50).mean()) if not obs.empty else float("nan"),
        "spikes35_obs": int((obs >= 35).sum()) if not obs.empty else 0,
    }


def _rel_diff(a: float, b: float, eps: float = 1e-9) -> float:
    if np.isnan(a) or np.isnan(b):
        return float("nan")
    return float(abs(a - b) / (abs(a) + eps))


def _run_id_to_path(run_id: str, filename: str) -> Path | None:
    patterns = [
        Path("runtime/mlflow/artifacts").glob(f"*/{run_id}/artifacts/test_outputs/{filename}"),
        Path("mlruns").glob(f"*/{run_id}/artifacts/test_outputs/{filename}"),
    ]
    for matcher in patterns:
        matches = list(matcher)
        if matches:
            return matches[0]
    return None


def export_decoder_probe_visibility() -> Dict[str, object]:
    candidate_datasets = [
        Path("data/processed/dataset_77800fcf526e.parquet"),  # probe run
        Path("data/processed/dataset_c0da1875f8fc.parquet"),  # runs anteriores
    ]
    dataset_path = next((p for p in candidate_datasets if p.exists()), None)
    if dataset_path is None:
        return {}

    df = pd.read_parquet(dataset_path)
    numeric_cols = sorted(
        [
            c for c in df.columns
            if c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df[c])
        ]
    )
    num_stations = int(df["Estacao"].nunique())

    base_idx = datasets.resolve_decoder_exog_indices(
        numeric_cols=numeric_cols,
        target_col=TARGET_COL,
        num_stations=num_stations,
        decoder_exog_allowlist_prefixes=["sin_", "cos_"],
        decoder_exog_allowlist_exact=None,
        decoder_exog_exclude_prefixes=None,
    )
    probe_exact = [
        "PM10",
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
    probe_idx = datasets.resolve_decoder_exog_indices(
        numeric_cols=numeric_cols,
        target_col=TARGET_COL,
        num_stations=num_stations,
        decoder_exog_allowlist_prefixes=["sin_", "cos_"],
        decoder_exog_allowlist_exact=probe_exact,
        decoder_exog_exclude_prefixes=None,
    )

    def idx_to_names(indices: List[int]) -> List[str]:
        names: List[str] = []
        for idx in indices:
            if idx < len(numeric_cols):
                names.append(numeric_cols[idx])
            else:
                names.append(f"station_one_hot::{idx - len(numeric_cols)}")
        return names

    base_names = idx_to_names(base_idx)
    probe_names = idx_to_names(probe_idx)
    added_names = sorted([x for x in probe_names if x not in base_names])

    payload: Dict[str, object] = {
        "dataset_path": str(dataset_path),
        "numeric_feature_count": len(numeric_cols),
        "num_stations": num_stations,
        "baseline_decoder_exog_count": len(base_idx),
        "probe_decoder_exog_count": len(probe_idx),
        "baseline_decoder_exog_features": base_names,
        "probe_added_features": added_names,
    }

    out_path = OUTPUT_DIR / "decoder_exog_probe_visibility.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def candidate_period_split_table(wide: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []

    for start_str in START_DATE_CANDIDATES:
        start_ts = pd.Timestamp(start_str)
        period = wide.loc[(wide.index >= start_ts) & (wide.index <= END_DATE)].copy()
        if period.empty:
            continue

        for val_days in VAL_DAYS_CANDIDATES:
            split = _resolve_fixed_days_split(period.index, val_days=val_days, test_days=TEST_DAYS)
            if split is None:
                continue

            idx = period.index
            m_train = idx.isin(split.train)
            m_val = idx.isin(split.val)
            m_test = idx.isin(split.test)

            train_ratio = float(m_train.sum() / max(1, len(idx)))

            station_shift_scores: List[float] = []
            station_ks: List[float] = []
            station_obs_train: List[float] = []
            station_obs_test: List[float] = []
            station_test_spikes35: List[int] = []
            station_diff_std_ratio: List[float] = []

            for station in period.columns.tolist():
                s = period[station]
                tr = _split_stats_for_series(s, m_train)
                te = _split_stats_for_series(s, m_test)

                station_obs_train.append(tr["obs_rate"])
                station_obs_test.append(te["obs_rate"])
                station_test_spikes35.append(te["spikes35_obs"])

                train_obs = s[m_train].dropna().to_numpy()
                test_obs = s[m_test].dropna().to_numpy()
                ks_val = _safe_ks(train_obs, test_obs)
                station_ks.append(ks_val)

                train_diff_std = float(pd.Series(train_obs).diff().dropna().std()) if len(train_obs) > 2 else float("nan")
                test_diff_std = float(pd.Series(test_obs).diff().dropna().std()) if len(test_obs) > 2 else float("nan")
                diff_std_ratio = (
                    float(test_diff_std / (train_diff_std + 1e-9))
                    if not np.isnan(train_diff_std) and not np.isnan(test_diff_std)
                    else float("nan")
                )
                station_diff_std_ratio.append(diff_std_ratio)

                comps = [
                    _rel_diff(tr["mean_obs"], te["mean_obs"]),
                    _rel_diff(tr["std_obs"], te["std_obs"]),
                    _rel_diff(tr["q95_obs"], te["q95_obs"]),
                    _rel_diff(tr["q99_obs"], te["q99_obs"]),
                    _rel_diff(tr["pct_ge_35_obs"], te["pct_ge_35_obs"]),
                    ks_val,
                ]
                comps = [c for c in comps if not np.isnan(c)]
                station_shift_scores.append(float(np.mean(comps)) if comps else float("nan"))

            mean_shift = float(np.nanmean(station_shift_scores)) if station_shift_scores else float("nan")
            mean_ks = float(np.nanmean(station_ks)) if station_ks else float("nan")
            min_test_spikes35 = int(min(station_test_spikes35)) if station_test_spikes35 else 0
            min_obs_train = float(min(station_obs_train)) if station_obs_train else float("nan")
            min_obs_test = float(min(station_obs_test)) if station_obs_test else float("nan")
            mean_diff_std_ratio = float(np.nanmean(station_diff_std_ratio)) if station_diff_std_ratio else float("nan")

            # Penalidades leves para evitar candidaturas com treino pequeno e/ou teste sem eventos.
            penalty_train = max(0.0, 0.80 - train_ratio) * 2.5
            penalty_spikes = max(0.0, (50 - min_test_spikes35) / 100.0)
            penalty_obs = max(0.0, 0.80 - min_obs_train) * 2.0 if not np.isnan(min_obs_train) else 0.0
            total_score = mean_shift + penalty_train + penalty_spikes + penalty_obs

            rows.append(
                {
                    "start_date": str(start_ts),
                    "end_date": str(END_DATE),
                    "val_days": int(val_days),
                    "test_days": int(TEST_DAYS),
                    "train_hours": int(m_train.sum()),
                    "val_hours": int(m_val.sum()),
                    "test_hours": int(m_test.sum()),
                    "train_ratio": train_ratio,
                    "mean_shift_score": mean_shift,
                    "mean_ks_train_test": mean_ks,
                    "min_station_obs_rate_train": min_obs_train,
                    "min_station_obs_rate_test": min_obs_test,
                    "min_station_test_spikes35_obs": min_test_spikes35,
                    "mean_diff_std_ratio_test_over_train": mean_diff_std_ratio,
                    "test_start": str(pd.Timestamp(split.test.min())),
                    "test_end": str(pd.Timestamp(split.test.max())),
                    "total_score": total_score,
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("total_score", ascending=True).reset_index(drop=True)
    return out


def _basic_regression_slope(x: np.ndarray, y: np.ndarray) -> float:
    x_var = float(np.var(x))
    if x_var <= 1e-12:
        return float("nan")
    cov_xy = float(np.mean((x - x.mean()) * (y - y.mean())))
    return cov_xy / x_var


def _run_diag_rows(run_id: str) -> Tuple[Dict[str, float] | None, List[Dict[str, float]]]:
    path_pred = _run_id_to_path(run_id, "test_predictions.csv")
    path_h = _run_id_to_path(run_id, "per_horizon_metrics.csv")
    if path_pred is None or not path_pred.exists():
        return None, []

    pred = pd.read_csv(path_pred)
    if pred.empty:
        return None, []

    horizon_factor = float("nan")
    horizon_max = float("nan")
    if path_h is not None and path_h.exists():
        hdf = pd.read_csv(path_h)
        if not hdf.empty:
            h_first = float(hdf.loc[hdf["horizon_step"].idxmin(), "mae"])
            h_last = float(hdf.loc[hdf["horizon_step"].idxmax(), "mae"])
            horizon_factor = h_last / (h_first + 1e-9)
            horizon_max = float(hdf["horizon_step"].max())

    def calc(g: pd.DataFrame, station: str) -> Dict[str, float]:
        y_true = g["y_true"].to_numpy(dtype=float)
        y_pred = g["y_pred"].to_numpy(dtype=float)
        diff_true = np.diff(y_true)
        diff_pred = np.diff(y_pred)

        mask35 = y_true >= 35
        mask50 = y_true >= 50

        return {
            "run_id": run_id,
            "station": station,
            "n": int(len(g)),
            "mae": float(np.mean(np.abs(y_pred - y_true))),
            "rmse": float(np.sqrt(np.mean((y_pred - y_true) ** 2))),
            "corr": float(np.corrcoef(y_true, y_pred)[0, 1]) if len(g) > 1 else float("nan"),
            "slope_pred_vs_true": _basic_regression_slope(y_true, y_pred),
            "std_pred_over_std_true": float(np.std(y_pred) / (np.std(y_true) + 1e-9)),
            "std_diff_pred_over_true": float(np.std(diff_pred) / (np.std(diff_true) + 1e-9)) if len(diff_true) > 1 else float("nan"),
            "q95_true": float(np.quantile(y_true, 0.95)),
            "q95_pred": float(np.quantile(y_pred, 0.95)),
            "q99_true": float(np.quantile(y_true, 0.99)),
            "q99_pred": float(np.quantile(y_pred, 0.99)),
            "n_true_ge_35": int(mask35.sum()),
            "n_true_ge_50": int(mask50.sum()),
            "under_rate_given_true_ge_35": float((y_pred[mask35] < y_true[mask35]).mean()) if mask35.any() else float("nan"),
            "under_rate_given_true_ge_50": float((y_pred[mask50] < y_true[mask50]).mean()) if mask50.any() else float("nan"),
            "mae_true_ge_35": float(np.mean(np.abs(y_pred[mask35] - y_true[mask35]))) if mask35.any() else float("nan"),
            "mae_true_ge_50": float(np.mean(np.abs(y_pred[mask50] - y_true[mask50]))) if mask50.any() else float("nan"),
            "horizon_mae_last_over_first": horizon_factor,
            "horizon_max_step": horizon_max,
        }

    station_rows: List[Dict[str, float]] = []
    for st, gs in pred.groupby("station", sort=False):
        station_rows.append(calc(gs, station=st))

    overall = calc(pred, station="__overall__")
    return overall, station_rows


def run_diagnostics_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    report_paths = sorted(Path("runtime/reports").glob("*_summary.csv"))
    run_ids: List[str] = []
    for path in report_paths:
        try:
            df = pd.read_csv(path)
            if "run_id" in df.columns:
                run_ids.extend(df["run_id"].dropna().astype(str).tolist())
        except Exception:
            continue
    # Inclui runs locais (mlruns) para cobrir execucoes fora de runtime/mlflow/artifacts.
    for exp_dir in Path("mlruns").glob("*"):
        if not exp_dir.is_dir():
            continue
        for run_dir in exp_dir.glob("*"):
            if not run_dir.is_dir():
                continue
            rid = run_dir.name
            if len(rid) == 32 and all(c in "0123456789abcdef" for c in rid.lower()):
                run_ids.append(rid)

    run_ids = sorted(set(run_ids))

    overall_rows: List[Dict[str, float]] = []
    station_rows: List[Dict[str, float]] = []
    for rid in run_ids:
        overall, station = _run_diag_rows(rid)
        if overall is not None:
            overall_rows.append(overall)
        station_rows.extend(station)

    overall_df = pd.DataFrame(overall_rows).sort_values("mae").reset_index(drop=True) if overall_rows else pd.DataFrame()
    station_df = pd.DataFrame(station_rows).sort_values(["run_id", "station"]).reset_index(drop=True) if station_rows else pd.DataFrame()
    return overall_df, station_df


def build_report(
    yearly: pd.DataFrame,
    candidates: pd.DataFrame,
    run_overall: pd.DataFrame,
    run_station: pd.DataFrame,
    decoder_probe_visibility: Dict[str, object],
) -> str:
    lines: List[str] = []
    lines.append("# Stage 12 - Diagnostico de Periodo, Split e Suavizacao")
    lines.append("")

    lines.append("## 1) Qualidade dos dados brutos por ano")
    if yearly.empty:
        lines.append("- Nao foi possivel calcular tabela anual.")
    else:
        y_sub = yearly[(yearly["year"] >= 2015) & (yearly["year"] <= 2020)].copy()
        for station in sorted(y_sub["station"].unique().tolist()):
            ys = y_sub[y_sub["station"] == station]
            mean_obs = ys["observed_rate"].mean()
            mean_std = ys["std_pm25_obs"].mean()
            mean_spike = ys["pct_ge_35_obs"].mean()
            max_gap = ys["max_missing_gap_h"].max()
            lines.append(
                f"- {station} (2015-2020): observacao media={mean_obs:.3f}, "
                f"std media={mean_std:.2f}, taxa >=35 media={mean_spike:.3f}, "
                f"maior gap anual={int(max_gap)}h."
            )

    lines.append("")
    lines.append("## 2) Ranking de periodo+split (fixed_days)")
    if candidates.empty:
        lines.append("- Nenhum candidato valido.")
        best = None
    else:
        best = candidates.iloc[0]
        lines.append(
            f"- Melhor score: start={best['start_date']}, val_days={int(best['val_days'])}, "
            f"test_days={int(best['test_days'])}, total_score={best['total_score']:.4f}."
        )
        lines.append(
            f"- Cobertura: train_ratio={best['train_ratio']:.3f}, "
            f"test_spikes35_min_station={int(best['min_station_test_spikes35_obs'])}, "
            f"mean_ks_train_test={best['mean_ks_train_test']:.4f}."
        )
        # Mostra tambem o melhor entre os starts >= 2015-11 para manter comparabilidade.
        constrained = candidates[candidates["start_date"] >= "2015-11-10"]
        if not constrained.empty:
            c = constrained.iloc[0]
            lines.append(
                f"- Melhor candidato mantendo recorte recente (>=2015-11-10): "
                f"start={c['start_date']}, val={int(c['val_days'])}, test={int(c['test_days'])}, "
                f"score={c['total_score']:.4f}."
            )

    lines.append("")
    lines.append("## 3) Runs recentes: amplitude e subprevisao")
    if run_overall.empty:
        lines.append("- Nao foi possivel ler artifacts de predicao.")
    else:
        comparable = run_overall[run_overall["horizon_max_step"] >= 12].copy()
        if comparable.empty:
            comparable = run_overall.copy()
        best_mae = comparable.sort_values("mae").iloc[0]
        worst_amp = comparable.sort_values("std_diff_pred_over_true").iloc[0]
        lines.append(
            f"- Melhor MAE (comparando runs com horizonte >=12): run={best_mae['run_id']} "
            f"(MAE={best_mae['mae']:.4f}, "
            f"slope={best_mae['slope_pred_vs_true']:.3f}, std_pred/std_true={best_mae['std_pred_over_std_true']:.3f})."
        )
        lines.append(
            f"- Maior compressao de variacao hora-a-hora (h>=12): run={worst_amp['run_id']} "
            f"(std(diff_pred)/std(diff_true)={worst_amp['std_diff_pred_over_true']:.3f})."
        )

        comp_run_ids = set(comparable["run_id"].tolist())
        critical = run_station[
            (run_station["run_id"].isin(comp_run_ids)) &
            (run_station["station"].isin(["Cascata", "Piratininga"])) &
            (run_station["n_true_ge_35"] > 0)
        ].copy()
        if not critical.empty:
            under = critical["under_rate_given_true_ge_35"].mean()
            lines.append(
                f"- Media de under-rate condicionado em y_true>=35 (Cascata/Piratininga): {under:.3f}."
            )
        if decoder_probe_visibility:
            b = decoder_probe_visibility.get("baseline_decoder_exog_count", "N/A")
            p = decoder_probe_visibility.get("probe_decoder_exog_count", "N/A")
            lines.append(f"- Visibilidade do decoder no probe: {b} -> {p} exogenas.")

    lines.append("")
    lines.append("## 4) Leitura tecnica")
    lines.append("- O recorte 2015-2020 e valido, mas o inicio exato impacta equilibrio train/test e drift.")
    lines.append("- O principal gargalo segue sendo compressao de amplitude e subprevisao de picos.")
    lines.append("- Split melhor sozinho melhora pouco; precisa ajuste de modelagem/decoder.")
    lines.append("- O probe com decoder exog ampliado melhora amplitude, mas usa exogenas futuras observadas (oracle); e evidencia de potencial, nao setup causal final.")
    lines.append("")
    lines.append("## 5) Artefatos")
    lines.append("- yearly_data_quality.csv")
    lines.append("- period_split_candidates.csv")
    lines.append("- run_overall_diagnostics.csv")
    lines.append("- run_station_diagnostics.csv")
    lines.append("- decoder_exog_probe_visibility.json")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_long = load_raw_long()
    wide = build_wide_pm25(df_long)

    yearly = yearly_quality_table(df_long)
    yearly.to_csv(OUTPUT_DIR / "yearly_data_quality.csv", index=False)

    candidates = candidate_period_split_table(wide)
    candidates.to_csv(OUTPUT_DIR / "period_split_candidates.csv", index=False)

    run_overall, run_station = run_diagnostics_tables()
    run_overall.to_csv(OUTPUT_DIR / "run_overall_diagnostics.csv", index=False)
    run_station.to_csv(OUTPUT_DIR / "run_station_diagnostics.csv", index=False)

    decoder_probe_visibility = export_decoder_probe_visibility()

    report = build_report(
        yearly,
        candidates,
        run_overall,
        run_station,
        decoder_probe_visibility,
    )
    (OUTPUT_DIR / "STAGE12_PERIOD_DECODER_REPORT.md").write_text(report, encoding="utf-8")

    print("Stage12 concluido.")
    print(f"Saidas em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
