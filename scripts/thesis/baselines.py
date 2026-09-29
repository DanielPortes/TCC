"""Referencias sem rede neural: previsores ingenuos e regressao linear regularizada.

* Ingenuos (Hyndman e Athanasopoulos, 2021): persistencia y(t), sazonal ingenuo
  y(t-24) e y(t-48), medias moveis de 6 h e 24 h.
* Ridge (Hoerl e Kennard, 1970): regressao linear multi-saida sobre exatamente os
  mesmos atributos e janelas do XGBoost, com ``alpha`` escolhido na validacao.

Todos avaliam os MESMOS pares (horario-alvo, horizonte) que as redes e usam apenas
alvos observados. Os arquivos de saida seguem o formato dos modelos treinados.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from pipelines.tasks import model_tasks
from scripts.thesis.common import predictions_path, run_dir, summary_path, write_json
from scripts.thesis.xgb_runner import _windows
from src.data import processing
from src.evaluation import metrics as M

NAIVE_NAMES = ("naive_persistence", "naive_seasonal_24", "naive_seasonal_48", "naive_ma_6h", "naive_ma_24h")
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def _frame(y_true, y_pred, dates, stations, mask) -> pd.DataFrame:
    n, h = y_true.shape
    frame = pd.DataFrame({
        "sample_idx": np.repeat(np.arange(n), h),
        "horizon_step": np.tile(np.arange(1, h + 1), n),
        "datetime": np.asarray(dates).reshape(-1),
        "station": np.repeat(np.asarray(stations), h),
        "y_true": y_true.reshape(-1),
        "y_pred": np.clip(y_pred.reshape(-1), 0.0, None),
    })
    return frame[mask.reshape(-1) & np.isfinite(frame["y_true"]) & np.isfinite(frame["y_pred"])].reset_index(drop=True)


def _persist(case: str, frame: pd.DataFrame, extra: dict[str, Any]) -> dict[str, Any]:
    run_dir(case, 0).mkdir(parents=True, exist_ok=True)
    frame.to_csv(predictions_path(case, 0), index=False)
    summary = {"case": case, "family": "baseline", "seed": 0, **extra,
               "metrics": M.summarize(frame["y_true"], frame["y_pred"])}
    write_json(summary_path(case, 0), summary)
    return summary


def _test_windows(df_test: pd.DataFrame, cfg: DictConfig) -> dict[str, np.ndarray]:
    """Janelas 48+24 contiguas dentro do bloco de teste (mesma regra das redes)."""
    in_len, out_len = int(cfg.experiment.in_seq_len), int(cfg.experiment.out_seq_len)
    target_col = cfg.data_source.target_col
    hist, target, dates, stations, observed = [], [], [], [], []
    total = in_len + out_len
    for station, group in df_test.groupby("Estacao"):
        group = group.sort_values("Data e Hora").reset_index(drop=True)
        if len(group) < total:
            continue
        y = group[target_col].to_numpy(dtype=float)
        miss = group[f"{target_col}__miss"].to_numpy(dtype=float)
        t = group["Data e Hora"].to_numpy(dtype="datetime64[ns]")
        ns = t.astype(np.int64)
        for start in range(0, len(group) - total + 1):
            end = start + total - 1
            if ns[end] - ns[start] != (total - 1) * 3600 * 1_000_000_000:
                continue
            y0 = start + in_len
            hist.append(y[start:y0])
            target.append(y[y0:y0 + out_len])
            dates.append(t[y0:y0 + out_len])
            stations.append(station)
            observed.append(miss[y0:y0 + out_len] < 0.5)
    return {"history": np.asarray(hist), "target": np.asarray(target), "dates": np.asarray(dates),
            "stations": np.asarray(stations, dtype=object), "observed": np.asarray(observed, dtype=bool)}


def run_naive(cfg: DictConfig, dataset_path: str) -> dict[str, dict[str, Any]]:
    df = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    _, _, test_dates = model_tasks._resolve_holdout_dates(sorted(df["Data e Hora"].unique()), cfg)
    win = _test_windows(df[df["Data e Hora"].isin(test_dates)], cfg)
    hist, target = win["history"], win["target"]
    horizon = target.shape[1]
    steps = np.arange(1, horizon + 1)
    preds = {
        "naive_persistence": np.repeat(hist[:, [-1]], horizon, axis=1),
        "naive_seasonal_24": hist[:, steps + 23],
        "naive_seasonal_48": hist[:, steps - 1],
        "naive_ma_6h": np.repeat(hist[:, -6:].mean(axis=1, keepdims=True), horizon, axis=1),
        "naive_ma_24h": np.repeat(hist[:, -24:].mean(axis=1, keepdims=True), horizon, axis=1),
    }
    out = {}
    for name, pred in preds.items():
        frame = _frame(target, pred, win["dates"], win["stations"], win["observed"])
        out[name] = _persist(name, frame, {"description": "previsor ingenuo"})
    return out


def run_ridge(cfg: DictConfig, dataset_path: str, case_name: str = "ridge") -> dict[str, Any]:
    df = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    train_dates, val_dates, test_dates = model_tasks._resolve_holdout_dates(sorted(df["Data e Hora"].unique()), cfg)
    baseline_cfg = model_tasks._get_baseline_cfg(cfg)
    hi = model_tasks._resolve_horizon_indices(cfg.experiment.out_seq_len, baseline_cfg)
    Xtr, ytr, mtr = _windows(df, train_dates, cfg, stride=int(cfg.dataset.train_window_stride))
    Xva, yva, mva = _windows(df, val_dates, cfg, stride=int(cfg.dataset.eval_window_stride))
    Xte, yte, mte = _windows(df, test_dates, cfg, stride=int(cfg.dataset.eval_window_stride))
    obs_tr = np.asarray(mtr["target_observed_mask"], dtype=bool)[:, hi]
    obs_va = np.asarray(mva["target_observed_mask"], dtype=bool)[:, hi]
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zva, Zte = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)

    def fit_predict(alpha: float, features: np.ndarray) -> np.ndarray:
        """Um Ridge por horizonte, cada um com todas as janelas de treino cujo alvo foi observado (mesma regra das redes)."""
        columns = []
        for h in range(len(hi)):
            rows = obs_tr[:, h]
            columns.append(Ridge(alpha=alpha).fit(Ztr[rows], ytr[rows, hi[h]]).predict(features))
        return np.stack(columns, axis=1).astype(np.float32)

    best_alpha, best_mae = None, np.inf
    for alpha in RIDGE_ALPHAS:
        score = M.mae(yva[:, hi][obs_va], fit_predict(alpha, Zva)[obs_va])
        if score < best_mae:
            best_alpha, best_mae = alpha, score
    pred = fit_predict(best_alpha, Zte)
    evaluation = model_tasks._evaluate_xgboost_split_predictions(
        split_name="test", y=yte, y_pred=pred, metadata=mte,
        target_mask=np.asarray(mte["target_observed_mask"], dtype=bool),
        horizon_indices=hi, horizon_labels=[i + 1 for i in hi], logger=None,
    )
    return _persist(case_name, evaluation["window_df"], {
        "description": "Ridge por horizonte sobre os atributos do XGBoost (alvos observados)",
        "alpha": best_alpha, "val_mae": float(best_mae), "train_targets": int(obs_tr.sum()),
    })
