"""Metricas pontuais para previsao horaria de PM2,5.

Definicoes (todas calculadas apenas em pares previsao-observacao finitos):

* MAE, RMSE, MBE, R2: definicoes usuais (Hyndman e Athanasopoulos, 2021).
* MAPE: media de |e|/|y|. Instavel para alvos baixos e inteiros (PM2,5 tem
  mediana ~10 e minimo 1), por isso e reportada apenas como referencia.
* WAPE: soma|e| / soma|y|, em % (erro percentual ponderado; estavel para y baixo).
* sMAPE: media de 2|e| / (|y| + |yhat|), em %, com 0/0 := 0
  (Hyndman e Koehler, 2006 discutem medidas sem escala).
* Metricas de cauda: MAE/MBE/taxa de subestimacao restritos a y >= limiar.
* Razao de desvios (std previsto / std observado) e percentis previstos medem
  suavizacao de amplitude.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

DEFAULT_PEAK_THRESHOLDS: tuple[float, ...] = (25.0, 35.0, 50.0)


def _finite_pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Formas incompativeis: {yt.shape} vs {yp.shape}")
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def mae(y_true, y_pred) -> float:
    yt, yp = _finite_pair(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp))) if yt.size else float("nan")


def rmse(y_true, y_pred) -> float:
    yt, yp = _finite_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2))) if yt.size else float("nan")


def mbe(y_true, y_pred) -> float:
    yt, yp = _finite_pair(y_true, y_pred)
    return float(np.mean(yp - yt)) if yt.size else float("nan")


def r2(y_true, y_pred) -> float:
    yt, yp = _finite_pair(y_true, y_pred)
    if yt.size < 2:
        return float("nan")
    denom = float(np.sum((yt - yt.mean()) ** 2))
    if denom == 0.0:
        return float("nan")
    return float(1.0 - np.sum((yt - yp) ** 2) / denom)


def mape(y_true, y_pred, epsilon: float = 1e-8) -> float:
    yt, yp = _finite_pair(y_true, y_pred)
    if not yt.size:
        return float("nan")
    return float(np.mean(np.abs(yt - yp) / (np.abs(yt) + epsilon)) * 100.0)


def wape(y_true, y_pred) -> float:
    """Weighted Absolute Percentage Error, em %."""
    yt, yp = _finite_pair(y_true, y_pred)
    if not yt.size:
        return float("nan")
    denom = float(np.sum(np.abs(yt)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(np.abs(yt - yp)) / denom * 100.0)


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE, em %, com 0/0 tratado como erro nulo."""
    yt, yp = _finite_pair(y_true, y_pred)
    if not yt.size:
        return float("nan")
    denom = np.abs(yt) + np.abs(yp)
    err = np.abs(yt - yp)
    ratio = np.divide(2.0 * err, denom, out=np.zeros_like(err), where=denom > 0)
    return float(np.mean(ratio) * 100.0)


def peak_metrics(y_true, y_pred, threshold: float) -> dict[str, float]:
    """MAE, MBE e taxa de subestimacao nos pontos observados com y >= threshold."""
    yt, yp = _finite_pair(y_true, y_pred)
    mask = yt >= float(threshold)
    count = int(mask.sum())
    tag = f"peak{int(threshold)}"
    if count == 0:
        return {f"{tag}_count": 0, f"{tag}_mae": float("nan"), f"{tag}_mbe": float("nan"),
                f"{tag}_under_rate": float("nan")}
    err = yp[mask] - yt[mask]
    return {
        f"{tag}_count": count,
        f"{tag}_mae": float(np.mean(np.abs(err))),
        f"{tag}_mbe": float(np.mean(err)),
        f"{tag}_under_rate": float(np.mean(err < 0.0)),
    }


def amplitude_metrics(y_true, y_pred) -> dict[str, float]:
    yt, yp = _finite_pair(y_true, y_pred)
    if not yt.size:
        return {"std_ratio": float("nan"), "pred_p95": float("nan"), "pred_p99": float("nan"),
                "true_p95": float("nan"), "true_p99": float("nan")}
    true_std = float(np.std(yt))
    return {
        "std_ratio": float(np.std(yp) / true_std) if true_std > 0 else float("nan"),
        "pred_p95": float(np.percentile(yp, 95)),
        "pred_p99": float(np.percentile(yp, 99)),
        "true_p95": float(np.percentile(yt, 95)),
        "true_p99": float(np.percentile(yt, 99)),
    }


def summarize(
    y_true,
    y_pred,
    *,
    thresholds: Sequence[float] = DEFAULT_PEAK_THRESHOLDS,
) -> dict[str, float]:
    """Resumo completo usado nas tabelas do relatorio."""
    yt, yp = _finite_pair(y_true, y_pred)
    out: dict[str, float] = {
        "n": int(yt.size),
        "mae": mae(yt, yp),
        "rmse": rmse(yt, yp),
        "mape": mape(yt, yp),
        "wape": wape(yt, yp),
        "smape": smape(yt, yp),
        "r2": r2(yt, yp),
        "mbe": mbe(yt, yp),
    }
    out.update(amplitude_metrics(yt, yp))
    for thr in thresholds:
        out.update(peak_metrics(yt, yp, thr))
    return out


def by_horizon(
    y_true,
    y_pred,
    horizon_step,
    horizons: Iterable[int] = (1, 6, 12, 24),
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    hs = np.asarray(horizon_step).reshape(-1)
    out: dict[str, float] = {}
    for h in horizons:
        sel = hs == h
        out[f"h{h}_mae"] = mae(yt[sel], yp[sel])
        out[f"h{h}_rmse"] = rmse(yt[sel], yp[sel])
    return out


def skill_score(model_error: float, reference_error: float) -> float:
    """1 - erro_modelo / erro_referencia (positivo = melhor que a referencia)."""
    if not np.isfinite(model_error) or not np.isfinite(reference_error) or reference_error == 0:
        return float("nan")
    return float(1.0 - model_error / reference_error)
