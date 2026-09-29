#!/usr/bin/env python3
"""
Compara duas runs de teste (baseline vs candidate) com foco em picos de PM2.5.

Uso:
  .venv/bin/python scripts/legacy/analysis/compare_run_impacts.py \
    --baseline 5adbabf139204ba783a590d9b2297d51 \
    --candidate f7d01874227b4181aad5f9c2702e1af5 \
    --output docs/generated/run_impact_compare_latest.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def _find_run_dir(run_id: str) -> Path:
    base = Path("mlruns")
    candidates = list(base.glob(f"*/{run_id}"))
    if not candidates:
        raise FileNotFoundError(f"Run ID não encontrada em mlruns: {run_id}")
    return candidates[0]


def _load_predictions(run_id: str) -> pd.DataFrame:
    run_dir = _find_run_dir(run_id)
    window_path = run_dir / "artifacts" / "test_outputs" / "test_predictions_window_level.csv"
    agg_path = run_dir / "artifacts" / "test_outputs" / "test_predictions.csv"

    if window_path.exists():
        df = pd.read_csv(window_path)
        if {"y_true", "y_pred"}.issubset(df.columns):
            return df
    if agg_path.exists():
        df = pd.read_csv(agg_path)
        if {"y_true", "y_pred"}.issubset(df.columns):
            return df
    raise FileNotFoundError(
        f"Arquivos de predição não encontrados para run {run_id}. "
        "Esperado: test_predictions_window_level.csv ou test_predictions.csv"
    )


def _safe_slope(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return float("nan")
    if float(np.std(y_true)) < 1e-8:
        return float("nan")
    return float(np.polyfit(y_true, y_pred, 1)[0])


@dataclass
class RunMetrics:
    run_id: str
    n: int
    mae: float
    rmse: float
    wape: float
    slope: float
    slope_abs_error: float
    peak35_n: int
    peak35_mae: float
    peak35_under_rate: float
    peak50_n: int
    peak50_mae: float
    peak50_under_rate: float
    horizon_last_over_first: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "run_id": self.run_id,
            "n": self.n,
            "mae": self.mae,
            "rmse": self.rmse,
            "wape": self.wape,
            "slope": self.slope,
            "slope_abs_error": self.slope_abs_error,
            "peak35_n": self.peak35_n,
            "peak35_mae": self.peak35_mae,
            "peak35_under_rate": self.peak35_under_rate,
            "peak50_n": self.peak50_n,
            "peak50_mae": self.peak50_mae,
            "peak50_under_rate": self.peak50_under_rate,
            "horizon_last_over_first": self.horizon_last_over_first,
        }


def _subset_metrics(df: pd.DataFrame, threshold: float) -> Tuple[int, float, float]:
    mask = df["y_true"].to_numpy() >= float(threshold)
    n = int(mask.sum())
    if n <= 0:
        return 0, float("nan"), float("nan")
    y_true = df.loc[mask, "y_true"].to_numpy()
    y_pred = df.loc[mask, "y_pred"].to_numpy()
    mae = float(np.mean(np.abs(y_pred - y_true)))
    under_rate = float(np.mean(y_pred < y_true))
    return n, mae, under_rate


def _horizon_ratio(df: pd.DataFrame) -> float:
    if "horizon_step" not in df.columns:
        return float("nan")
    grouped = df.groupby("horizon_step", as_index=True)["y_pred"].mean()
    if grouped.empty:
        return float("nan")
    first = float(grouped.iloc[0])
    last = float(grouped.iloc[-1])
    if abs(first) < 1e-8:
        return float("nan")
    return float(last / first)


def compute_metrics(run_id: str) -> RunMetrics:
    df = _load_predictions(run_id).dropna(subset=["y_true", "y_pred"]).copy()
    y_true = df["y_true"].to_numpy()
    y_pred = df["y_pred"].to_numpy()

    abs_err = np.abs(y_pred - y_true)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    wape = float((np.sum(abs_err) / (np.sum(np.abs(y_true)) + 1e-8)) * 100.0)
    slope = _safe_slope(y_true, y_pred)
    slope_abs_error = float(abs(1.0 - slope)) if np.isfinite(slope) else float("nan")

    peak35_n, peak35_mae, peak35_under = _subset_metrics(df, 35.0)
    peak50_n, peak50_mae, peak50_under = _subset_metrics(df, 50.0)

    return RunMetrics(
        run_id=run_id,
        n=int(len(df)),
        mae=mae,
        rmse=rmse,
        wape=wape,
        slope=slope,
        slope_abs_error=slope_abs_error,
        peak35_n=peak35_n,
        peak35_mae=peak35_mae,
        peak35_under_rate=peak35_under,
        peak50_n=peak50_n,
        peak50_mae=peak50_mae,
        peak50_under_rate=peak50_under,
        horizon_last_over_first=_horizon_ratio(df),
    )


def build_comparison(baseline: RunMetrics, candidate: RunMetrics) -> pd.DataFrame:
    b = baseline.as_dict()
    c = candidate.as_dict()
    rows = []
    for metric in b.keys():
        if metric == "run_id":
            continue
        b_val = b[metric]
        c_val = c[metric]
        delta = c_val - b_val if np.isfinite(b_val) and np.isfinite(c_val) else np.nan
        rows.append(
            {
                "metric": metric,
                "baseline": b_val,
                "candidate": c_val,
                "delta_candidate_minus_baseline": delta,
            }
        )

    out = pd.DataFrame(rows)

    # Critérios go/no-go (candidate precisa reduzir erro e under-rate, e aproximar slope de 1)
    checks = {
        "go_mae": "mae",
        "go_peak35_mae": "peak35_mae",
        "go_peak35_under_rate": "peak35_under_rate",
        "go_slope_abs_error": "slope_abs_error",
    }
    check_rows = []
    for check_name, metric in checks.items():
        row = out[out["metric"] == metric]
        if row.empty:
            passed = False
        else:
            delta = float(row["delta_candidate_minus_baseline"].iloc[0])
            passed = bool(np.isfinite(delta) and delta < 0.0)
        check_rows.append({"metric": check_name, "baseline": np.nan, "candidate": np.nan, "delta_candidate_minus_baseline": float(passed)})

    all_passed = all(bool(r["delta_candidate_minus_baseline"]) for r in check_rows)
    check_rows.append(
        {
            "metric": "go_all_passed",
            "baseline": np.nan,
            "candidate": np.nan,
            "delta_candidate_minus_baseline": float(all_passed),
        }
    )
    return pd.concat([out, pd.DataFrame(check_rows)], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara impacto entre duas runs.")
    parser.add_argument("--baseline", required=True, help="Run ID baseline")
    parser.add_argument("--candidate", required=True, help="Run ID candidata")
    parser.add_argument(
        "--output",
        default="docs/generated/run_impact_compare_latest.csv",
        help="Caminho CSV de saída",
    )
    args = parser.parse_args()

    baseline = compute_metrics(args.baseline)
    candidate = compute_metrics(args.candidate)
    comparison = build_comparison(baseline, candidate)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out_path, index=False)

    md_path = out_path.with_suffix(".md")
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Comparacao de Impacto entre Runs\n\n")
        f.write(f"- Baseline: `{args.baseline}`\n")
        f.write(f"- Candidate: `{args.candidate}`\n\n")
        f.write(comparison.to_markdown(index=False))
        f.write("\n")

    print(f"CSV salvo em: {out_path}")
    print(f"Markdown salvo em: {md_path}")


if __name__ == "__main__":
    main()

