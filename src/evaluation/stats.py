"""Inferencia estatistica para comparar previsoes de series temporais.

Motivacao: as janelas de 24 h se sobrepoem (cada horario aparece ~24 vezes) e os
erros sao autocorrelacionados. Tratar os ~116 mil pares como independentes
superestima a precisao. Aqui a unidade de reamostragem e a *origem* da previsao
(horario em que a previsao e emitida) e a reamostragem e feita em blocos
circulares de horas consecutivas.

Metodos e referencias:

* Bootstrap circular em blocos (Politis e Romano, 1992; 1994, "stationary
  bootstrap"; Kunsch, 1989) aplicado a estatisticas suficientes por origem.
* Teste de Diebold e Mariano (1995) com variancia de longo prazo de
  Newey-West (kernel de Bartlett) e correcao de amostra pequena de Harvey,
  Leybourne e Newbold (1997).
* Comparacao pareada por evento (bootstrap sobre eventos independentes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

KEY_COLUMNS = ["datetime", "horizon_step"]


# --------------------------------------------------------------------------- #
# Carga e alinhamento de predicoes
# --------------------------------------------------------------------------- #
def load_window_predictions(path) -> pd.DataFrame:
    """Le ``*_predictions_window_level.csv`` e acrescenta o horario de origem."""
    df = pd.read_csv(path, parse_dates=["datetime"])
    required = {"datetime", "horizon_step", "y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: colunas ausentes {sorted(missing)}")
    df = df[np.isfinite(df["y_true"]) & np.isfinite(df["y_pred"])].copy()
    # as redes gravam o valor observado em float32 (35 vira 34,999996); sem arredondar, os cortes de pico
    # (>= 25, 35, 50) deixam de fora horas que os modelos por horizonte contam
    df["y_true"] = df["y_true"].round(4)
    df["horizon_step"] = df["horizon_step"].astype(int)
    df["origin"] = df["datetime"] - pd.to_timedelta(df["horizon_step"], unit="h")
    return df.reset_index(drop=True)


def align_predictions(frames: Mapping[str, pd.DataFrame], atol: float = 1e-6) -> dict[str, pd.DataFrame]:
    """Restringe todos os modelos ao mesmo conjunto de pares (datetime, horizonte)."""
    if not frames:
        return {}
    keys = None
    for df in frames.values():
        idx = pd.MultiIndex.from_frame(df[KEY_COLUMNS])
        keys = idx if keys is None else keys.intersection(idx)
    aligned: dict[str, pd.DataFrame] = {}
    reference = None
    for name, df in frames.items():
        sub = df.set_index(KEY_COLUMNS).loc[keys].sort_index()
        if reference is None:
            reference = sub["y_true"].to_numpy()
        elif not np.allclose(reference, sub["y_true"].to_numpy(), atol=atol):
            raise ValueError(f"y_true diverge entre modelos apos alinhamento ({name}).")
        aligned[name] = sub.reset_index()
        aligned[name]["origin"] = aligned[name]["datetime"] - pd.to_timedelta(
            aligned[name]["horizon_step"], unit="h"
        )
    return aligned


def ensemble_predictions(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Media das previsoes de varios membros (ex.: sementes) nos mesmos pares."""
    aligned = align_predictions({str(i): f for i, f in enumerate(frames)})
    members = list(aligned.values())
    out = members[0][KEY_COLUMNS + ["y_true", "origin"]].copy()
    out["y_pred"] = np.mean([m["y_pred"].to_numpy() for m in members], axis=0)
    return out


def restrict_period(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Filtra pelo horario-alvo (``datetime``) em [start, end]."""
    mask = np.ones(len(df), dtype=bool)
    if start is not None:
        mask &= df["datetime"] >= pd.Timestamp(start)
    if end is not None:
        mask &= df["datetime"] <= pd.Timestamp(end)
    return df[mask].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Estatisticas suficientes por origem
# --------------------------------------------------------------------------- #
def origin_table(df: pd.DataFrame) -> pd.DataFrame:
    """Soma dos erros absolutos/quadraticos e contagem por horario de origem."""
    err = df["y_pred"].to_numpy() - df["y_true"].to_numpy()
    tmp = pd.DataFrame({"origin": df["origin"].to_numpy(), "abs": np.abs(err), "sq": err ** 2})
    grouped = tmp.groupby("origin").agg(abs_sum=("abs", "sum"), sq_sum=("sq", "sum"), n=("abs", "size"))
    return grouped.sort_index()


def _metric_from_sums(abs_sum, sq_sum, n, metric: str):
    if metric == "mae":
        return abs_sum / n
    if metric == "rmse":
        return np.sqrt(sq_sum / n)
    raise ValueError(f"Metrica de bootstrap desconhecida: {metric!r} (use 'mae' ou 'rmse').")


def circular_block_indices(n: int, block_len: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Indices (n_boot, n) de blocos circulares de tamanho ``block_len``."""
    if n <= 0:
        raise ValueError("n deve ser positivo.")
    block_len = max(1, min(int(block_len), n))
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    n_units: int
    n_boot: int

    def as_dict(self, prefix: str = "") -> dict:
        return {
            f"{prefix}estimate": self.estimate,
            f"{prefix}ci_low": self.ci_low,
            f"{prefix}ci_high": self.ci_high,
            f"{prefix}p_value": self.p_value,
            f"{prefix}n_units": self.n_units,
        }


def _two_sided_p(samples: np.ndarray) -> float:
    lower = float(np.mean(samples <= 0.0))
    upper = float(np.mean(samples >= 0.0))
    return float(min(1.0, 2.0 * min(lower, upper)))


def paired_block_bootstrap(
    table_a: pd.DataFrame,
    table_b: pd.DataFrame,
    *,
    metric: str = "mae",
    block_len: int = 168,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Diferenca ``metrica(A) - metrica(B)`` com IC por bootstrap circular pareado.

    Valores negativos indicam que A tem menor erro que B.
    """
    common = table_a.index.intersection(table_b.index)
    if len(common) == 0:
        raise ValueError("Tabelas por origem sem origens em comum.")
    a = table_a.loc[common]
    b = table_b.loc[common]
    n = len(common)
    rng = np.random.default_rng(seed)
    idx = circular_block_indices(n, block_len, n_boot, rng)

    def boot(t: pd.DataFrame) -> np.ndarray:
        abs_s, sq_s, cnt = (t[c].to_numpy() for c in ("abs_sum", "sq_sum", "n"))
        return _metric_from_sums(abs_s[idx].sum(1), sq_s[idx].sum(1), cnt[idx].sum(1), metric)

    def point(t: pd.DataFrame) -> float:
        return float(_metric_from_sums(t["abs_sum"].sum(), t["sq_sum"].sum(), t["n"].sum(), metric))

    diff = boot(a) - boot(b)
    return BootstrapResult(
        estimate=point(a) - point(b),
        ci_low=float(np.quantile(diff, alpha / 2)),
        ci_high=float(np.quantile(diff, 1 - alpha / 2)),
        p_value=_two_sided_p(diff),
        n_units=n,
        n_boot=n_boot,
    )


def block_bootstrap_ci(
    table: pd.DataFrame,
    *,
    metric: str = "mae",
    block_len: int = 168,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(estimativa, ic_baixo, ic_alto) da metrica de um unico modelo."""
    n = len(table)
    rng = np.random.default_rng(seed)
    idx = circular_block_indices(n, block_len, n_boot, rng)
    abs_s, sq_s, cnt = (table[c].to_numpy() for c in ("abs_sum", "sq_sum", "n"))
    samples = _metric_from_sums(abs_s[idx].sum(1), sq_s[idx].sum(1), cnt[idx].sum(1), metric)
    est = float(_metric_from_sums(abs_s.sum(), sq_s.sum(), cnt.sum(), metric))
    return est, float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1 - alpha / 2))


# --------------------------------------------------------------------------- #
# Diebold-Mariano
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DMResult:
    statistic: float
    p_value: float
    mean_diff: float
    n: int
    lag: int


def diebold_mariano(
    table_a: pd.DataFrame,
    table_b: pd.DataFrame,
    *,
    loss: str = "abs",
    lag: int = 23,
) -> DMResult:
    """Teste DM bilateral sobre a serie de diferencas de perda media por origem.

    ``lag=23`` cobre a dependencia MA(23) induzida por janelas de 24 h.
    Diferenca media negativa: A melhor que B.
    """
    from scipy import stats as sps

    common = table_a.index.intersection(table_b.index)
    col = {"abs": "abs_sum", "sq": "sq_sum"}[loss]
    d = (table_a.loc[common, col] / table_a.loc[common, "n"]) - (
        table_b.loc[common, col] / table_b.loc[common, "n"]
    )
    d = d.to_numpy(dtype=float)
    n = d.size
    if n < 3:
        return DMResult(float("nan"), float("nan"), float(np.mean(d)) if n else float("nan"), n, lag)
    mean_d = float(d.mean())
    centered = d - mean_d
    gamma0 = float(np.dot(centered, centered) / n)
    lrv = gamma0
    max_lag = int(min(lag, n - 1))
    for k in range(1, max_lag + 1):
        gamma_k = float(np.dot(centered[k:], centered[:-k]) / n)
        lrv += 2.0 * (1.0 - k / (max_lag + 1.0)) * gamma_k
    if lrv <= 0:
        return DMResult(float("nan"), float("nan"), mean_d, n, lag)
    stat = mean_d / np.sqrt(lrv / n)
    # correcao de Harvey-Leybourne-Newbold para horizonte de 1 passo
    hln = np.sqrt((n - 1.0) / n)
    stat_adj = float(stat * hln)
    p_value = float(2.0 * (1.0 - sps.t.cdf(abs(stat_adj), df=n - 1)))
    return DMResult(stat_adj, p_value, mean_d, n, lag)


# --------------------------------------------------------------------------- #
# Linha do tempo, eventos e dinamica
# --------------------------------------------------------------------------- #
def timeline(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega janelas sobrepostas por horario-alvo (media das previsoes)."""
    out = df.groupby("datetime", as_index=False).agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean"))
    return out.sort_values("datetime").reset_index(drop=True)


def extract_events(tl: pd.DataFrame, threshold: float) -> list[np.ndarray]:
    """Eventos = corridas de horas consecutivas observadas com y >= limiar.

    Retorna lista de arrays de posicoes (linhas de ``tl``).
    """
    if tl.empty:
        return []
    high = (tl["y_true"].to_numpy() >= float(threshold))
    times = tl["datetime"].to_numpy()
    step_ok = np.zeros(len(tl), dtype=bool)
    step_ok[1:] = (times[1:] - times[:-1]) == np.timedelta64(1, "h")
    events: list[np.ndarray] = []
    current: list[int] = []
    for i in range(len(tl)):
        if high[i]:
            if current and step_ok[i]:
                current.append(i)
            else:
                if current:
                    events.append(np.asarray(current))
                current = [i]
        else:
            if current:
                events.append(np.asarray(current))
                current = []
    if current:
        events.append(np.asarray(current))
    return events


def event_table(tl: pd.DataFrame, events: Sequence[np.ndarray]) -> pd.DataFrame:
    """Metricas por evento: MAE, MBE, taxa de subestimacao e erro no pico."""
    rows = []
    y_true = tl["y_true"].to_numpy()
    y_pred = tl["y_pred"].to_numpy()
    for k, pos in enumerate(events):
        err = y_pred[pos] - y_true[pos]
        peak_pos = pos[int(np.argmax(y_true[pos]))]
        rows.append({
            "event": k,
            "start": tl["datetime"].iloc[pos[0]],
            "hours": int(pos.size),
            "peak_true": float(y_true[peak_pos]),
            "mae": float(np.mean(np.abs(err))),
            "mbe": float(np.mean(err)),
            "under_rate": float(np.mean(err < 0.0)),
            "peak_error": float(y_pred[peak_pos] - y_true[peak_pos]),
        })
    return pd.DataFrame(rows)


def paired_event_bootstrap(
    events_a: pd.DataFrame,
    events_b: pd.DataFrame,
    *,
    column: str = "mae",
    n_boot: int = 5000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Diferenca media (A - B) por evento, IC bootstrap sobre eventos e contagem de vitorias."""
    diff = events_a[column].to_numpy() - events_b[column].to_numpy()
    n = diff.size
    if n == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "p_value": float("nan"), "wins_a": 0, "n_events": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = diff[idx].mean(axis=1)
    return {
        "estimate": float(diff.mean()),
        "ci_low": float(np.quantile(samples, alpha / 2)),
        "ci_high": float(np.quantile(samples, 1 - alpha / 2)),
        "p_value": _two_sided_p(samples),
        "wins_a": int(np.sum(diff < 0)),
        "n_events": int(n),
    }


def dynamics_metrics(tl: pd.DataFrame) -> dict:
    """Nivel vs. dinamica horaria sobre pares consecutivos de horas observadas."""
    y_true = tl["y_true"].to_numpy(dtype=float)
    y_pred = tl["y_pred"].to_numpy(dtype=float)
    times = tl["datetime"].to_numpy()
    consecutive = (times[1:] - times[:-1]) == np.timedelta64(1, "h")
    d_true = (y_true[1:] - y_true[:-1])[consecutive]
    d_pred = (y_pred[1:] - y_pred[:-1])[consecutive]

    def corr(a, b):
        if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    moving = d_true != 0
    direction = float(np.mean(np.sign(d_true[moving]) == np.sign(d_pred[moving]))) if moving.any() else float("nan")
    return {
        "level_corr": corr(y_true, y_pred),
        "diff_corr": corr(d_true, d_pred),
        "direction_accuracy": direction,
        "diff_std_true": float(np.std(d_true)) if d_true.size else float("nan"),
        "diff_std_pred": float(np.std(d_pred)) if d_pred.size else float("nan"),
    }
