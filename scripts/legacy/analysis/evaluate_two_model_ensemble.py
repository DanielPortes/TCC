#!/usr/bin/env python3
"""
Grid search de ensemble entre duas runs (low/high) usando blending logistic.

Exemplo:
  .venv/bin/python scripts/legacy/analysis/evaluate_two_model_ensemble.py \
    --baseline-run b738c7b71dda4c1b8b93681382efce3f \
    --low-run 34eababbeb2c48189dfe4c078fdaa352 \
    --high-run 63097514641844a98550385afac0167c \
    --output docs/generated/ensemble_low_high_grid_latest.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    abs_err = np.abs(y_pred - y_true)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    wape = float((np.sum(abs_err) / (np.sum(np.abs(y_true)) + 1e-8)) * 100.0)
    slope = _safe_slope(y_true, y_pred)
    slope_abs_error = float(abs(1.0 - slope)) if np.isfinite(slope) else float("nan")

    m35 = y_true >= 35.0
    peak35_mae = float(np.mean(np.abs(y_pred[m35] - y_true[m35]))) if np.any(m35) else float("nan")
    peak35_under = float(np.mean(y_pred[m35] < y_true[m35])) if np.any(m35) else float("nan")

    m50 = y_true >= 50.0
    peak50_mae = float(np.mean(np.abs(y_pred[m50] - y_true[m50]))) if np.any(m50) else float("nan")
    peak50_under = float(np.mean(y_pred[m50] < y_true[m50])) if np.any(m50) else float("nan")

    return {
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "slope_abs_error": slope_abs_error,
        "peak35_mae": peak35_mae,
        "peak35_under_rate": peak35_under,
        "peak50_mae": peak50_mae,
        "peak50_under_rate": peak50_under,
    }


def _align_low_high_predictions(
    low_df: pd.DataFrame, high_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = [k for k in ["datetime", "station", "horizon_step", "sample_id"] if k in low_df.columns and k in high_df.columns]
    if keys:
        merged = low_df.merge(high_df, on=keys, suffixes=("_low", "_high"))
        if {"y_true_low", "y_true_high"}.issubset(merged.columns):
            mismatch = np.abs(merged["y_true_low"].to_numpy() - merged["y_true_high"].to_numpy())
            if float(np.max(mismatch)) > 1e-8:
                raise ValueError("y_true mismatch entre runs low/high após merge.")
            y_true = merged["y_true_low"].to_numpy()
        elif "y_true_low" in merged.columns:
            y_true = merged["y_true_low"].to_numpy()
        elif "y_true" in merged.columns:
            y_true = merged["y_true"].to_numpy()
        else:
            raise ValueError("Coluna y_true não encontrada após alinhamento.")

        y_low = merged["y_pred_low"].to_numpy()
        y_high = merged["y_pred_high"].to_numpy()
        return y_true, y_low, y_high

    if len(low_df) != len(high_df):
        raise ValueError("Runs low/high sem chaves de merge e com tamanhos diferentes.")
    return low_df["y_true"].to_numpy(), low_df["y_pred"].to_numpy(), high_df["y_pred"].to_numpy()


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def run_grid_search(
    y_true: np.ndarray,
    y_low: np.ndarray,
    y_high: np.ndarray,
    baseline_metrics: Dict[str, float],
    thresholds: Sequence[float],
    scales: Sequence[float],
    high_caps: Sequence[float],
) -> pd.DataFrame:
    rows = []
    for th in thresholds:
        for scale in scales:
            # peso cresce com nível previsto do modelo low; em picos puxa para high.
            x = (y_low - th) / max(scale, 1e-8)
            w_sigmoid = 1.0 / (1.0 + np.exp(-x))
            for hi in high_caps:
                w = w_sigmoid * hi
                y_blend = (1.0 - w) * y_low + w * y_high
                metrics = compute_metrics(y_true=y_true, y_pred=y_blend)

                deltas = {f"d_{k}": float(metrics[k] - baseline_metrics[k]) for k in baseline_metrics.keys()}

                # objetivo pragmático: prioriza MAE global, mas penaliza picos ruins e calibração ruim.
                objective = (
                    deltas["d_mae"]
                    + 0.25 * deltas["d_peak35_mae"]
                    + 1.20 * deltas["d_peak35_under_rate"]
                    + 0.20 * deltas["d_slope_abs_error"]
                )

                rows.append(
                    {
                        "th": float(th),
                        "scale": float(scale),
                        "hi": float(hi),
                        "objective": float(objective),
                        **metrics,
                        **deltas,
                    }
                )
    return pd.DataFrame(rows).sort_values("objective", ascending=True).reset_index(drop=True)


def _write_markdown(
    out_md: Path,
    baseline_run: str,
    low_run: str,
    high_run: str,
    results: pd.DataFrame,
    feasible: pd.DataFrame,
    top_n: int = 20,
) -> None:
    top = results.head(top_n).copy()
    cols = [
        "th",
        "scale",
        "hi",
        "objective",
        "d_mae",
        "d_peak35_mae",
        "d_peak35_under_rate",
        "d_slope_abs_error",
        "d_peak50_mae",
        "d_peak50_under_rate",
    ]
    top = top[cols]
    feasible_top = feasible.head(top_n)[cols] if not feasible.empty else pd.DataFrame(columns=cols)

    lines = [
        "# Two-Model Ensemble Grid Search",
        "",
        f"- Baseline run: `{baseline_run}`",
        f"- Low run: `{low_run}`",
        f"- High run: `{high_run}`",
        "",
        "## Top por objetivo",
        "",
        top.to_markdown(index=False),
        "",
        "## Top factível (melhora simultânea de MAE + pico35 + under_rate35 + slope)",
        "",
        feasible_top.to_markdown(index=False) if not feasible_top.empty else "Nenhuma combinação factível encontrada.",
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia ensemble entre duas runs (low/high).")
    parser.add_argument("--baseline-run", required=True, help="Run ID baseline para deltas")
    parser.add_argument("--low-run", required=True, help="Run ID do modelo lowpeak/global")
    parser.add_argument("--high-run", required=True, help="Run ID do modelo highpeak")
    parser.add_argument("--thresholds", default="20,25,30,35,40", help="Lista CSV de thresholds")
    parser.add_argument("--scales", default="3,5,8,12", help="Lista CSV de scales logísticos")
    parser.add_argument("--high-caps", default="0.6,0.7,0.8,0.9,1.0", help="Lista CSV de caps para peso high")
    parser.add_argument(
        "--output",
        default="docs/generated/ensemble_low_high_grid_latest.csv",
        help="CSV com todas as combinações",
    )
    parser.add_argument(
        "--top-output",
        default="docs/generated/ensemble_low_high_top_latest.csv",
        help="CSV com top-30 por objetivo",
    )
    args = parser.parse_args()

    baseline_df = _load_predictions(args.baseline_run).dropna(subset=["y_true", "y_pred"]).copy()
    low_df = _load_predictions(args.low_run).dropna(subset=["y_true", "y_pred"]).copy()
    high_df = _load_predictions(args.high_run).dropna(subset=["y_true", "y_pred"]).copy()

    y_true, y_low, y_high = _align_low_high_predictions(low_df=low_df, high_df=high_df)
    baseline_metrics = compute_metrics(
        y_true=baseline_df["y_true"].to_numpy(),
        y_pred=baseline_df["y_pred"].to_numpy(),
    )

    results = run_grid_search(
        y_true=y_true,
        y_low=y_low,
        y_high=y_high,
        baseline_metrics=baseline_metrics,
        thresholds=_parse_float_list(args.thresholds),
        scales=_parse_float_list(args.scales),
        high_caps=_parse_float_list(args.high_caps),
    )

    feasible = results[
        (results["d_mae"] < 0.0)
        & (results["d_peak35_mae"] < 0.0)
        & (results["d_peak35_under_rate"] < 0.0)
        & (results["d_slope_abs_error"] < 0.0)
    ].copy()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)

    top_out = Path(args.top_output)
    top_out.parent.mkdir(parents=True, exist_ok=True)
    results.head(30).to_csv(top_out, index=False)

    md_out = out.with_suffix(".md")
    _write_markdown(
        out_md=md_out,
        baseline_run=args.baseline_run,
        low_run=args.low_run,
        high_run=args.high_run,
        results=results,
        feasible=feasible,
    )

    print(f"Grid completo salvo em: {out}")
    print(f"Top-30 salvo em: {top_out}")
    print(f"Markdown salvo em: {md_out}")
    print(f"Combinações factíveis: {len(feasible)}")
    if not feasible.empty:
        best = feasible.iloc[0]
        print(
            "Melhor factível: "
            f"th={best['th']}, scale={best['scale']}, hi={best['hi']} | "
            f"d_mae={best['d_mae']:.4f}, d_peak35_mae={best['d_peak35_mae']:.4f}, "
            f"d_peak35_under_rate={best['d_peak35_under_rate']:.4f}, "
            f"d_slope_abs_error={best['d_slope_abs_error']:.4f}"
        )


if __name__ == "__main__":
    main()

