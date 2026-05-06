#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEARCH_ROOTS = [
    ROOT / "mlruns",
    ROOT / "runtime" / "mlflow",
]


@dataclass
class RunSpec:
    scope_label: str
    target: str
    station: str
    in_seq_len: int
    out_seq_len: int
    model_family: str
    run_id: str
    decision: str


def _find_run_dir(run_id: str, search_roots: Iterable[Path]) -> Path:
    def _is_run_dir(path: Path) -> bool:
        return path.is_dir() and ((path / "meta.yaml").exists() or (path / "artifacts").exists())

    for root in search_roots:
        if not root.exists():
            continue
        direct_match = root / run_id
        matches = [direct_match] if _is_run_dir(direct_match) else []
        if not matches:
            matches = [path for path in root.glob(f"**/{run_id}") if _is_run_dir(path)]
        if matches:
            return sorted(matches, key=lambda path: (len(path.parts), str(path)))[0]
    raise FileNotFoundError(f"Run ID não encontrada nos roots informados: {run_id}")


def _load_predictions(run_dir: Path) -> pd.DataFrame:
    candidate_paths = [
        run_dir / "artifacts" / "test_outputs" / "test_predictions_window_level.csv",
        run_dir / "artifacts" / "test_outputs" / "test_predictions.csv",
    ]
    for path in candidate_paths:
        if path.exists():
            df = pd.read_csv(path)
            if {"y_true", "y_pred"}.issubset(df.columns):
                return df.dropna(subset=["y_true", "y_pred"]).copy()
    raise FileNotFoundError(f"Nenhum CSV de predição encontrado para run {run_dir}")


def _safe_metric(fn, *args) -> float:
    try:
        return float(fn(*args))
    except Exception:
        return float("nan")


def _mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    return float(np.mean(np.abs(y_pred - y_true) / (np.abs(y_true) + epsilon)) * 100.0)


def _subset_metrics(df: pd.DataFrame, threshold: float) -> tuple[float, float]:
    mask = df["y_true"].to_numpy(dtype=float) >= float(threshold)
    if not np.any(mask):
        return float("nan"), float("nan")
    y_true = df.loc[mask, "y_true"].to_numpy(dtype=float)
    y_pred = df.loc[mask, "y_pred"].to_numpy(dtype=float)
    return (
        float(np.mean(np.abs(y_pred - y_true))),
        float(np.mean(y_pred < y_true)),
    )


def _horizon_mae(df: pd.DataFrame, step: int) -> float:
    if "horizon_step" not in df.columns:
        return float("nan")
    subset = df[df["horizon_step"] == step]
    if subset.empty:
        return float("nan")
    return float(mean_absolute_error(subset["y_true"], subset["y_pred"]))


def summarize_run(spec: RunSpec, search_roots: Iterable[Path]) -> dict[str, object]:
    run_dir = _find_run_dir(spec.run_id, search_roots)
    df = _load_predictions(run_dir)
    y_true = df["y_true"].to_numpy(dtype=float)
    y_pred = df["y_pred"].to_numpy(dtype=float)

    overall_mae = float(mean_absolute_error(y_true, y_pred))
    overall_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    overall_mape = _mape(y_true, y_pred)
    overall_r2 = _safe_metric(r2_score, y_true, y_pred)
    overall_mbe = float(np.mean(y_pred - y_true))

    peak35_mae, peak35_under_rate = _subset_metrics(df, 35.0)
    peak50_mae, peak50_under_rate = _subset_metrics(df, 50.0)

    horizon_first = _horizon_mae(df, 1)
    horizon_last = _horizon_mae(df, spec.out_seq_len)
    horizon_ratio = float(horizon_last / horizon_first) if np.isfinite(horizon_first) and abs(horizon_first) > 1e-8 else float("nan")

    return {
        "scope_label": spec.scope_label,
        "target": spec.target,
        "station": spec.station,
        "in_seq_len": spec.in_seq_len,
        "out_seq_len": spec.out_seq_len,
        "model_family": spec.model_family,
        "run_id": spec.run_id,
        "overall_mae": overall_mae,
        "overall_rmse": overall_rmse,
        "overall_mape": overall_mape,
        "overall_r2": overall_r2,
        "overall_mbe": overall_mbe,
        "peak35_mae": peak35_mae,
        "peak35_under_rate": peak35_under_rate,
        "peak50_mae": peak50_mae,
        "peak50_under_rate": peak50_under_rate,
        "horizon_1_mae": horizon_first,
        "horizon_last_mae": horizon_last,
        "horizon_last_over_h1": horizon_ratio,
        "artifact_root": str(run_dir / "artifacts"),
        "decision": spec.decision,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build thesis final metrics CSV from run IDs.")
    parser.add_argument("--output", required=True, help="CSV path to write.")
    parser.add_argument(
        "--search-root",
        action="append",
        default=[],
        help="Additional root to search for MLflow file-store runs. Can be repeated.",
    )
    parser.add_argument(
        "--run",
        action="append",
        nargs=8,
        metavar=(
            "SCOPE_LABEL",
            "TARGET",
            "STATION",
            "IN_SEQ_LEN",
            "OUT_SEQ_LEN",
            "MODEL_FAMILY",
            "RUN_ID",
            "DECISION",
        ),
        required=True,
        help="Run specification row. Can be repeated.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    search_roots = DEFAULT_SEARCH_ROOTS + [Path(path).resolve() for path in args.search_root]
    specs = [
        RunSpec(
            scope_label=row[0],
            target=row[1],
            station=row[2],
            in_seq_len=int(row[3]),
            out_seq_len=int(row[4]),
            model_family=row[5],
            run_id=row[6],
            decision=row[7],
        )
        for row in args.run
    ]
    rows = [summarize_run(spec, search_roots) for spec in specs]
    df = pd.DataFrame(rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(output_path)


if __name__ == "__main__":
    main()
