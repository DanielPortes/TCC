"""Tabelas e inferencia estatistica do TCC a partir das predicoes salvas.

Le ``<saida>/runs/<caso>/seed_<n>/test_predictions_window_level.csv[.gz]`` (sem retreinar)
e produz, em CSV, LaTeX (booktabs, virgula decimal) e ``summary.md``:

1.  metricas por periodo: teste historico (2020-05-27..2020-12-31, consultado durante
    o desenvolvimento) e holdout confirmatorio (2021-2023), com MAE, RMSE, WAPE,
    sMAPE, MAPE, R2, MBE, H1/H24 e cauda em 25/35/50 (media e desvio entre sementes);
2.  referencias: previsores ingenuos e Ridge no mesmo conjunto de pares;
3.  comparacoes pareadas (bootstrap circular em blocos de 168 h + Diebold-Mariano);
4.  eventos de pico (limiar 35 e 25), dinamica horaria e ensemble de sementes;
5.  quadro de vitorias por criterio, fatorial perda x arquitetura, fatores extras,
    ablacao de PM10 e sensibilidade do limiar;
6.  descricao dos splits (cobertura, eventos) e tabela "igual x diferente".

Uso::

    python -m scripts.thesis.analyze                 # usa runtime/reports/thesis_protocol
    THESIS_OUTPUT_DIR=/caminho python -m scripts.thesis.analyze --quick
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.evaluation import stats as S

PRIMARY_REFERENCE = "lstm_direct__huber"     # vencedor da campanha anterior (pre-especificado)
NAIVE_REFERENCE = "naive_ma_24h"             # melhor previsor ingenuo da campanha anterior
# a Ridge é um modelo treinado e aparece junto dos demais, antes das previsões ingênuas
BEST_REFERENCE = "xgboost__absolute"         # modelo de menor MAE: referência da comparação pareada do texto
BASELINE_CASES = ("ridge", "naive_persistence", "naive_seasonal_24", "naive_seasonal_48", "naive_ma_6h", "naive_ma_24h")

LABELS = {
    "lstm_direct": "LSTM direta", "lstm_recursive": "LSTM recursiva", "seq2seq_basic": "Seq2Seq básico",
    "seq2seq_attention": "Seq2Seq com atenção", "seq2seq_attention_new": "Seq2Seq com atenção por faixas",
    "xgboost": "XGBoost", "ridge": "Regressão Ridge", "naive_persistence": "Persistência",
    "naive_seasonal_24": "Sazonal de 24 h", "naive_seasonal_48": "Sazonal de 48 h",
    "naive_ma_6h": "Média móvel 6 h", "naive_ma_24h": "Média móvel 24 h",
}
SUFFIX_LABELS = {"huber": "Huber", "wl1": "abs. pond.", "wl1__ownhpo": "abs. pond., HPO própria", "absolute": "erro abs.", "huber_res": "Huber + resíduo",
                 "wl1_aux": "abs. pond. + aux. de pico", "wl1_aux_res": "abs. pond. + aux. de pico + resíduo",
                 "huber__no_reset": "sem reinício por horizonte", "huber__input_feeding": "com input feeding",
                 "huber__no_lag_buckets": "sem faixas de defasagem",
                 "huber__no_horizon_query": "consulta sem horizonte/exógenas"}


CONTRACT_LABELS = {"pm10_history_no_decoder_proxy": "PM10 só no histórico", "pm25_time_only": "só PM2,5 e tempo"}


def pretty(case: str) -> str:
    if case in LABELS:
        return LABELS[case]
    base, _, rest = case.partition("__")
    contract = ""
    for tag, text in CONTRACT_LABELS.items():
        if rest.endswith(tag):
            contract = f" [{text}]"
            rest = rest[: -len(tag)].rstrip("_")
    window = ""
    match = re.search(r"(?:^|__)in(\d+)$", rest)
    if match:
        window = f", janela de {match.group(1)} h"
        rest = rest[: match.start()].rstrip("_")
    label = LABELS.get(base, base)
    inner = SUFFIX_LABELS.get(rest, rest)
    if rest:
        return f"{label} ({inner}{window}){contract}"
    return f"{label} (janela de {window[len(', janela de '):]}){contract}" if window else label + contract


@dataclass(frozen=True)
class Periods:
    dev_test: tuple[str, str | None]
    holdout: tuple[str, str | None]

    def items(self) -> list[tuple[str, tuple[str, str | None]]]:
        return [("teste_historico", self.dev_test), ("holdout", self.holdout)]


PERIOD_LABELS = {"teste_historico": "teste preliminar (27/05 a 31/12/2020)", "holdout": "teste final (2021–2023)"}


def default_periods(holdout_start: str = "2021-01-01 00:00:00", dev_start: str = "2020-05-27 07:00:00") -> Periods:
    end_dev = (pd.Timestamp(holdout_start) - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S")
    return Periods(dev_test=(dev_start, end_dev), holdout=(holdout_start, None))


# --------------------------------------------------------------------------- #
# Acesso aos resultados
# --------------------------------------------------------------------------- #
class RunStore:
    """Carrega predicoes por (caso, semente) com cache e ordenacao canonica."""

    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir)
        self._cache: dict[tuple[str, int], pd.DataFrame] = {}

    def cases(self) -> list[str]:
        return sorted(p.name for p in self.runs_dir.iterdir() if p.is_dir()) if self.runs_dir.exists() else []

    def seeds(self, case: str) -> list[int]:
        found = []
        for p in (self.runs_dir / case).glob("seed_*"):
            if self._prediction_file(p) is not None:
                found.append(int(p.name.split("_")[1]))
        return sorted(found)

    @staticmethod
    def _prediction_file(seed_dir: Path) -> Path | None:
        for name in ("test_predictions_window_level.csv.gz", "test_predictions_window_level.csv"):
            if (seed_dir / name).exists():
                return seed_dir / name
        return None

    def frame(self, case: str, seed: int) -> pd.DataFrame:
        key = (case, seed)
        if key not in self._cache:
            path = self._prediction_file(self.runs_dir / case / f"seed_{seed}")
            df = S.load_window_predictions(path)[["datetime", "horizon_step", "y_true", "y_pred", "origin"]]
            df = df.sort_values(["datetime", "horizon_step"]).reset_index(drop=True)
            df["y_true"] = df["y_true"].astype("float32")
            df["y_pred"] = df["y_pred"].astype("float32")
            df["horizon_step"] = df["horizon_step"].astype("int16")
            self._cache[key] = df
        return self._cache[key]

    def period_frame(self, case: str, seed: int, period: tuple[str, str | None]) -> pd.DataFrame:
        return S.restrict_period(self.frame(case, seed), period[0], period[1])


def _same_keys(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return len(a) == len(b) and np.array_equal(a["datetime"].to_numpy(), b["datetime"].to_numpy()) and \
        np.array_equal(a["horizon_step"].to_numpy(), b["horizon_step"].to_numpy())


def common_keys(frames: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Garante mesmo conjunto/ordem de pares; se divergirem, restringe a intersecao."""
    names = list(frames)
    if all(_same_keys(frames[names[0]], frames[n]) for n in names[1:]):
        return dict(frames)
    return S.align_predictions(frames)


# --------------------------------------------------------------------------- #
# Metricas por caso
# --------------------------------------------------------------------------- #
def _model_seed_metrics(frame: pd.DataFrame, thresholds: Iterable[float]) -> dict[str, float]:
    out = M.summarize(frame["y_true"], frame["y_pred"], thresholds=tuple(thresholds))
    out.update(M.by_horizon(frame["y_true"], frame["y_pred"], frame["horizon_step"]))
    return out


def metrics_table(store: RunStore, cases: Iterable[str], period: tuple[str, str | None],
                  thresholds: Iterable[float] = (25.0, 35.0, 50.0)) -> pd.DataFrame:
    rows = []
    for case in cases:
        seeds = store.seeds(case)
        if not seeds:
            continue
        per_seed = pd.DataFrame([_model_seed_metrics(store.period_frame(case, s, period), thresholds) for s in seeds])
        row: dict[str, object] = {"case": case, "model": pretty(case), "n_seeds": len(seeds)}
        for col in per_seed.columns:
            row[col] = float(per_seed[col].mean())
            if col in {"mae", "rmse", "wape", "r2", "peak35_mae"} and len(seeds) > 1:
                row[f"{col}_sd"] = float(per_seed[col].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def ensemble_table(store: RunStore, cases: Iterable[str], period: tuple[str, str | None],
                   thresholds: Iterable[float] = (25.0, 35.0, 50.0)) -> pd.DataFrame:
    rows = []
    for case in cases:
        seeds = store.seeds(case)
        if len(seeds) < 2:
            continue
        frames = [store.period_frame(case, s, period) for s in seeds]
        ens = S.ensemble_predictions(frames)
        row = {"case": case, "model": pretty(case), "n_seeds": len(seeds)}
        row.update(_model_seed_metrics(ens, thresholds))
        rows.append(row)
    return pd.DataFrame(rows)


def add_skill(table: pd.DataFrame, reference: str = NAIVE_REFERENCE) -> pd.DataFrame:
    if table.empty:
        return table
    if reference not in set(table["case"]):  # sem o ingenuo de referencia a habilidade nao existe (coluna vazia)
        table = table.copy()
        table["skill_vs_" + reference] = float("nan")
        return table
    ref = float(table.loc[table["case"] == reference, "mae"].iloc[0])
    table = table.copy()
    table["skill_vs_" + reference] = [M.skill_score(m, ref) for m in table["mae"]]
    return table


# --------------------------------------------------------------------------- #
# Comparacoes pareadas
# --------------------------------------------------------------------------- #
def seed_mean_origin_table(store: RunStore, case: str, period: tuple[str, str | None],
                           keep_seeds: list[int] | None = None) -> pd.DataFrame:
    tables = [S.origin_table(store.period_frame(case, s, period)) for s in (keep_seeds or store.seeds(case))]
    common = tables[0].index
    for t in tables[1:]:
        common = common.intersection(t.index)
    stacked = [t.loc[common] for t in tables]
    return sum(stacked) / len(stacked)


def pairwise_table(store: RunStore, cases: list[str], reference: str, period: tuple[str, str | None], *,
                   metric: str = "mae", n_boot: int = 2000, block_len: int = 168, seed: int = 0) -> pd.DataFrame:
    """Cada caso contra ``reference``: diferenca media do erro (caso - referencia) com IC e DM."""
    if reference not in store.cases() or not store.seeds(reference):
        return pd.DataFrame()
    ref_tab = seed_mean_origin_table(store, reference, period)
    rows = []
    for case in cases:
        if case == reference or not store.seeds(case):
            continue
        tab = seed_mean_origin_table(store, case, period)
        res = S.paired_block_bootstrap(tab, ref_tab, metric=metric, n_boot=n_boot, block_len=block_len, seed=seed)
        dm = S.diebold_mariano(tab, ref_tab, loss="abs" if metric == "mae" else "sq")
        rows.append({"case": case, "model": pretty(case), "reference": reference, "metric": metric,
                     "diff": res.estimate, "ci_low": res.ci_low, "ci_high": res.ci_high,
                     "p_bootstrap": res.p_value, "p_dm": dm.p_value, "n_origins": res.n_units,
                     "verdict": verdict(res.ci_low, res.ci_high)})
    return pd.DataFrame(rows)


def verdict(ci_low: float, ci_high: float) -> str:
    if ci_high < 0:
        return "melhor"
    if ci_low > 0:
        return "pior"
    return "empate estatístico"


def matrix_table(store: RunStore, cases: list[str], period: tuple[str, str | None], *, metric: str = "mae",
                 n_boot: int = 2000, block_len: int = 168, seed: int = 0) -> pd.DataFrame:
    """Diferenca (linha - coluna) e veredito para todos os pares."""
    tabs = {c: seed_mean_origin_table(store, c, period) for c in cases if store.seeds(c)}
    rows = []
    names = list(tabs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res = S.paired_block_bootstrap(tabs[a], tabs[b], metric=metric, n_boot=n_boot, block_len=block_len, seed=seed)
            rows.append({"a": a, "b": b, "diff_a_minus_b": res.estimate, "ci_low": res.ci_low, "ci_high": res.ci_high,
                         "p_bootstrap": res.p_value, "verdict_a_vs_b": verdict(res.ci_low, res.ci_high)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Eventos e dinamica
# --------------------------------------------------------------------------- #
def _seed_timelines(store: RunStore, case: str, period, seeds: list[int] | None = None) -> list[pd.DataFrame]:
    return [S.timeline(store.period_frame(case, s, period)) for s in (seeds or store.seeds(case))]


def event_summary(store: RunStore, cases: list[str], period, threshold: float = 35.0,
                  reference: str = PRIMARY_REFERENCE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metricas por evento (media entre sementes) e comparacao pareada com ``reference``."""
    if not cases:
        return pd.DataFrame(), pd.DataFrame()
    truth_case = cases[0]
    base_tl = _seed_timelines(store, truth_case, period)[0]
    events = S.extract_events(base_tl, threshold)
    per_case: dict[str, pd.DataFrame] = {}
    for case in cases:
        timelines = _seed_timelines(store, case, period)
        for tl in timelines:  # os eventos sao posicoes da serie de referencia: exige mesmos horarios-alvo
            if len(tl) != len(base_tl) or not np.array_equal(tl["datetime"].to_numpy(), base_tl["datetime"].to_numpy()):
                raise ValueError(f"{case}: horarios-alvo diferem da serie de referencia; eventos nao comparaveis.")
        tables = [S.event_table(tl, events) for tl in timelines]
        if not tables or not len(events):
            continue
        per_case[case] = sum(t[["mae", "mbe", "under_rate", "peak_error"]] for t in tables) / len(tables)
    rows = [{"case": c, "model": pretty(c), "threshold": threshold, "n_events": len(events),
             "event_mae": float(t["mae"].mean()), "event_mbe": float(t["mbe"].mean()),
             "event_under_rate": float(t["under_rate"].mean()), "peak_error": float(t["peak_error"].mean())}
            for c, t in per_case.items()]
    summary = pd.DataFrame(rows)
    comparisons = []
    if reference in per_case:
        for case, tab in per_case.items():
            if case == reference:
                continue
            res = S.paired_event_bootstrap(tab, per_case[reference], column="mae")
            comparisons.append({"case": case, "model": pretty(case), "reference": reference, "threshold": threshold, **res,
                                "verdict": verdict(res["ci_low"], res["ci_high"])})
    return summary, pd.DataFrame(comparisons)


def dynamics_summary(store: RunStore, cases: list[str], period) -> pd.DataFrame:
    rows = []
    for case in cases:
        dyn = pd.DataFrame([S.dynamics_metrics(tl) for tl in _seed_timelines(store, case, period)])
        if dyn.empty:
            continue
        rows.append({"case": case, "model": pretty(case), **{c: float(dyn[c].mean()) for c in dyn.columns}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Quadro de vitorias, fatorial, fatores extras, PM10
# --------------------------------------------------------------------------- #
WIN_CRITERIA: list[tuple[str, str, str]] = [
    ("mae", "MAE", "min"), ("rmse", "RMSE", "min"), ("r2", "R²", "max"), ("wape", "WAPE", "min"),
    ("h1_mae", "MAE H1", "min"), ("h24_mae", "MAE H24", "min"), ("peak35_mae", "MAE pico ≥35", "min"),
    ("event_mae", "MAE por pico", "min"), ("std_ratio_gap", "|1 − razão de desvios|", "min"),
    ("abs_mbe", "|viés|", "min"),
]


def win_table(metrics: pd.DataFrame, events: pd.DataFrame | None, candidates: list[str],
              matrix: pd.DataFrame | None = None) -> pd.DataFrame:
    """Melhor modelo por criterio entre ``candidates`` (sem baselines).

    Para MAE e RMSE, ``matrix`` (todos os pares, ver ``matrix_table``) indica com quais modelos o
    melhor esta em empate estatistico.
    """
    df = metrics[metrics["case"].isin(candidates)].copy()
    if df.empty:
        return pd.DataFrame()
    df["std_ratio_gap"] = (1.0 - df["std_ratio"]).abs()
    df["abs_mbe"] = df["mbe"].abs()
    if events is not None and not events.empty:
        df = df.merge(events[["case", "event_mae"]].drop_duplicates("case"), on="case", how="left")
    else:
        df["event_mae"] = np.nan

    def ties_with(best_case: str) -> str:
        if matrix is None or matrix.empty:
            return "—"
        rows = matrix[((matrix["a"] == best_case) | (matrix["b"] == best_case))
                      & (matrix["verdict_a_vs_b"] == "empate estatístico")]
        others = [b if a == best_case else a for a, b in zip(rows["a"], rows["b"])]
        return ", ".join(pretty(c) for c in others) if others else "nenhum"

    rows = []
    for col, label, direction in WIN_CRITERIA:
        if col not in df or df[col].isna().all():
            continue
        best = df.loc[df[col].idxmin() if direction == "min" else df[col].idxmax()]
        row = {"criterio": label, "melhor": pretty(best["case"]), "valor": float(best[col])}
        row["empatados"] = ties_with(best["case"]) if col == "mae" else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def common_seeds(store: RunStore, *cases: str) -> list[int]:
    """Sementes disponiveis em TODOS os casos: comparacoes pareadas nunca misturam medias de conjuntos de sementes diferentes."""
    seeds = set(store.seeds(cases[0]))
    for case in cases[1:]:
        seeds &= set(store.seeds(case))
    return sorted(seeds)


def mean_seed_metrics(store: RunStore, case: str, period, seeds: list[int], thresholds=(35.0,)) -> dict[str, float]:
    per_seed = pd.DataFrame([_model_seed_metrics(store.period_frame(case, s, period), thresholds) for s in seeds])
    return per_seed.mean(numeric_only=True).to_dict()


def factorial_table(store: RunStore, period, archs: list[str], n_boot: int = 2000) -> pd.DataFrame:
    """Efeito da perda (abs. ponderada - Huber) em cada arquitetura, com IC pareado, nas sementes comuns."""
    rows = []
    for arch in archs:
        hub, wl1 = f"{arch}__huber", f"{arch}__wl1"
        seeds = common_seeds(store, hub, wl1)
        if not seeds:
            continue
        t_h = seed_mean_origin_table(store, hub, period, keep_seeds=seeds)
        t_w = seed_mean_origin_table(store, wl1, period, keep_seeds=seeds)
        res = S.paired_block_bootstrap(t_w, t_h, n_boot=n_boot)
        m_h, m_w = mean_seed_metrics(store, hub, period, seeds), mean_seed_metrics(store, wl1, period, seeds)
        rows.append({"arquitetura": pretty(arch), "n_sementes": len(seeds), "mae_huber": float(m_h["mae"]),
                     "mae_wl1": float(m_w["mae"]),
                     "delta_mae": res.estimate, "ic_low": res.ci_low, "ic_high": res.ci_high,
                     "veredito": verdict(res.ci_low, res.ci_high),
                     "peak35_huber": m_h["peak35_mae"], "peak35_wl1": m_w["peak35_mae"],
                     "std_ratio_huber": m_h["std_ratio"], "std_ratio_wl1": m_w["std_ratio"]})
    return pd.DataFrame(rows)


def extras_table(store: RunStore, period, reference_map: Mapping[str, str], n_boot: int = 2000) -> pd.DataFrame:
    """Cada caso extra contra o seu caso-base (ex.: efeito do residuo), nas sementes comuns."""
    rows = []
    for extra, base in reference_map.items():
        seeds = common_seeds(store, extra, base)
        if not seeds:
            continue
        res = S.paired_block_bootstrap(seed_mean_origin_table(store, extra, period, keep_seeds=seeds),
                                       seed_mean_origin_table(store, base, period, keep_seeds=seeds), n_boot=n_boot)
        m_e = mean_seed_metrics(store, extra, period, seeds)
        m_b = mean_seed_metrics(store, base, period, seeds)
        rows.append({"caso": pretty(extra), "base": pretty(base), "n_sementes": len(seeds),
                     "mae_caso": float(m_e["mae"]), "mae_base": float(m_b["mae"]),
                     "delta_mae": res.estimate, "ic_low": res.ci_low,
                     "ic_high": res.ci_high, "veredito": verdict(res.ci_low, res.ci_high),
                     "peak35_mae": m_e["peak35_mae"], "std_ratio": m_e["std_ratio"]})
    return pd.DataFrame(rows)


def pm10_ablation_table(store: RunStore, period, n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    for model, full in (("lstm_direct", "lstm_direct__huber"), ("xgboost", "xgboost__absolute")):
        for contract in ("pm10_history_no_decoder_proxy", "pm25_time_only"):
            abl = f"{full}__{contract}"
            seeds = common_seeds(store, full, abl)
            if not seeds:
                continue
            res = S.paired_block_bootstrap(seed_mean_origin_table(store, abl, period, keep_seeds=seeds),
                                           seed_mean_origin_table(store, full, period, keep_seeds=seeds), n_boot=n_boot)
            rows.append({"modelo": pretty(model), "contrato": CONTRACT_LABELS[contract], "n_sementes": len(seeds),
                         "delta_mae_vs_completo": res.estimate, "ic_low": res.ci_low, "ic_high": res.ci_high,
                         "veredito": verdict(res.ci_low, res.ci_high)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Descricao dos splits
# --------------------------------------------------------------------------- #
def describe_splits(dataset_path: Path, train_end: str, val_end: str, holdout_start: str) -> pd.DataFrame:
    df = pd.read_parquet(dataset_path)
    t = df["Data e Hora"]
    blocks = {
        "treino": t <= pd.Timestamp(train_end),
        "validação": (t > pd.Timestamp(train_end)) & (t <= pd.Timestamp(val_end)),
        "teste preliminar": (t > pd.Timestamp(val_end)) & (t < pd.Timestamp(holdout_start)),
        "teste final": t >= pd.Timestamp(holdout_start),
    }
    rows = []
    for name, mask in blocks.items():
        part = df[mask]
        obs = part.loc[part["PM2.5__miss"] == 0, "PM2.5"]
        # entradas "velhas": horas consecutivas com PM2.5 imputado por propagacao (>24 h)
        miss = part["PM2.5__miss"].to_numpy() > 0.5
        run, longest = 0, 0
        for flag in miss:
            run = run + 1 if flag else 0
            longest = max(longest, run)
        stale = float(np.mean(_stale_mask(miss, 24))) if len(miss) else float("nan")
        rows.append({"bloco": name, "inicio": str(part["Data e Hora"].min()), "fim": str(part["Data e Hora"].max()),
                     "horas": int(len(part)), "pm25_ausente_pct": float(miss.mean() * 100) if len(miss) else float("nan"),
                     "media_observada": float(obs.mean()) if len(obs) else float("nan"),
                     "dp_observado": float(obs.std()) if len(obs) else float("nan"),
                     "horas_ge35": int((obs >= 35).sum()),
                     "maior_lacuna_h": int(longest), "horas_com_entrada_velha_pct": stale * 100})
    return pd.DataFrame(rows)


def _stale_mask(miss: np.ndarray, min_len: int) -> np.ndarray:
    """Marca horas dentro de lacunas com pelo menos ``min_len`` horas seguidas."""
    out = np.zeros(len(miss), dtype=bool)
    i = 0
    while i < len(miss):
        if miss[i]:
            j = i
            while j < len(miss) and miss[j]:
                j += 1
            if j - i >= min_len:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


# --------------------------------------------------------------------------- #
# Saidas (CSV, LaTeX, Markdown)
# --------------------------------------------------------------------------- #
def _latex_escape(text: str) -> str:
    return (str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#").replace("≥", r"$\geq$").replace("−", "-")
            .replace("²", r"$^2$").replace("Δ", r"$\Delta$").replace("δ", r"$\delta$")
            .replace("λ", r"$\lambda$").replace("α", r"$\alpha$").replace("γ", r"$\gamma$").replace("—", "---").replace("–", "--"))


def to_latex(df: pd.DataFrame, caption: str, label: str, decimals: int = 3,
             columns: list[str] | None = None, headers: dict[str, str] | None = None) -> str:
    """Tabela booktabs com virgula decimal (padrao ABNT).

    Colunas numericas ficam alinhadas a direita; colunas de texto a esquerda, e textos longos
    (> 45 caracteres) usam ``p{}`` com quebra de linha, dispensando o ``resizebox``.
    """
    if df.empty:
        return f"% tabela vazia: {label}\n"
    cols = columns or list(df.columns)
    head = headers or {}

    integer_cols = {c for c in cols if df[c].dtype != object and df[c].notna().any()
                    and bool((df[c].dropna() % 1 == 0).all())}

    def fmt(v, col=None):
        if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool):
            if isinstance(v, (float, np.floating)) and np.isnan(v):
                return "--"
            if col in integer_cols:
                return f"{int(v):,}".replace(",", ".") if abs(v) >= 10000 else f"{int(v)}"
            text = f"{v:.{decimals}f}".replace(".", ",")
            return "$-$" + text[1:] if text.startswith("-") else text  # sinal de menos tipográfico
        return _latex_escape(v)

    long_text = [c for c in cols if df[c].dtype == object and df[c].astype(str).str.len().max() > 45]
    n_short = len(cols) - len(long_text)
    budget = max(0.30, 0.86 - 0.075 * n_short)  # fracao da largura do texto para as colunas longas
    sizes = {c: float(df[c].astype(str).str.len().max()) for c in long_text}
    total = sum(sizes.values()) or 1.0
    spec = []
    for c in cols:
        if c in long_text:
            width = max(0.14, budget * sizes[c] / total)
            spec.append(rf">{{\raggedright\arraybackslash}}p{{{width:.2f}\textwidth}}")
        elif df[c].dtype == object:
            spec.append("l")
        else:
            spec.append("r")
    lines = [r"\begin{table}[!htbp]", r"    \centering", f"    \\caption{{{_latex_escape(caption)}}}",
             f"    \\label{{{label}}}", r"    \small", r"    \begin{adjustbox}{max width=\textwidth}",
             f"    \\begin{{tabular}}{{{''.join(spec)}}}", r"        \toprule",
             "        " + " & ".join(_latex_escape(head.get(c, c)) for c in cols) + r" \\", r"        \midrule"]
    for _, row in df[cols].iterrows():
        lines.append("        " + " & ".join(fmt(row[c], c) for c in cols) + r" \\")
    lines += [r"        \bottomrule", r"    \end{tabular}", r"    \end{adjustbox}", r"\end{table}", ""]
    return "\n".join(lines)


DEFAULT_HEADERS = {
    "model": "Modelo", "reference": "Referência", "diff": "Δ MAE", "ci_low": "IC inf.", "ci_high": "IC sup.",
    "p_bootstrap": "p (bootstrap)", "p_dm": "p (DM)", "verdict": "Veredito", "threshold": "Corte",
    "n_events": "Picos", "event_mae": "MAE por pico", "event_mbe": "Viés no pico",
    "event_under_rate": "Subestimação", "peak_error": "Erro no máximo", "estimate": "Δ MAE por pico",
    "wins_a": "Vitórias", "level_corr": "Corr. nível", "diff_corr": "Corr. diferenças",
    "direction_accuracy": "Acerto de direção", "diff_std_true": "DP dif. obs.", "diff_std_pred": "DP dif. prev.",
    "criterio": "Critério", "melhor": "Melhor", "valor": "Valor", "empatados": "Empate estatístico com",
    "arquitetura": "Arquitetura", "mae_caso": "MAE caso", "mae_base": "MAE base", "mae_huber": "MAE Huber", "mae_wl1": "MAE abs. pond.", "delta_mae": "Δ MAE",
    "ic_low": "IC inf.", "ic_high": "IC sup.", "veredito": "Veredito", "peak35_huber": "MAE ≥35 Huber",
    "peak35_wl1": "MAE ≥35 abs. pond.", "std_ratio_huber": "Razão DP Huber", "std_ratio_wl1": "Razão DP abs. pond.",
    "caso": "Caso", "base": "Base", "peak35_mae": "MAE ≥35", "std_ratio": "Razão DP", "modelo": "Modelo",
    "contrato": "Variáveis", "n_sementes": "Sementes", "delta_mae_vs_completo": "Δ MAE vs. completo",
    "bloco": "Bloco", "inicio": "Início", "fim": "Fim", "horas": "Horas", "pm25_ausente_pct": "PM2,5 ausente (%)",
    "media_observada": "Média obs.", "dp_observado": "DP obs.", "horas_ge35": "Horas ≥35",
    "maior_lacuna_h": "Maior lacuna (h)", "horas_com_entrada_velha_pct": "Entrada velha (%)",
    "case": "Caso", "group": "Grupo", "architecture": "Arquitetura", "loss": "Perda",
    "residual_baseline": "Resíduo", "aux_event_loss": "Perda aux. de pico", "contract": "Contrato",
    "hyperparameters_from": "Hiperparâmetros de", "a": "Modelo A", "b": "Modelo B",
    "diff_a_minus_b": "Δ MAE (A − B)", "verdict_a_vs_b": "Veredito (A vs. B)",
}
_CASE_COLUMNS = ("reference", "case", "a", "b", "hyperparameters_from")


class Writer:
    def __init__(self, out_dir: Path):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.md: list[str] = []

    @staticmethod
    def _display(df: pd.DataFrame) -> pd.DataFrame:
        shown = df.copy()
        for col in _CASE_COLUMNS:
            if col in shown.columns and shown[col].dtype == object:
                shown[col] = shown[col].map(lambda v: pretty(v) if isinstance(v, str) else v)
        return shown

    def table(self, name: str, df: pd.DataFrame, caption: str, *, columns: list[str] | None = None,
              headers: dict[str, str] | None = None, decimals: int = 3) -> None:
        if df is None or df.empty:
            self.md.append(f"## {caption}\n\n_(sem dados)_\n")
            return
        df.to_csv(self.out / f"{name}.csv", index=False)
        shown = self._display(df)
        merged = {**DEFAULT_HEADERS, **(headers or {})}
        (self.out / f"{name}.tex").write_text(
            to_latex(shown, caption, f"tab:{name}", decimals=decimals, columns=columns, headers=merged)
            .replace("\n        Persistência &", "\n        \\midrule\n        Persistência &", 1), encoding="utf-8")
        view = shown[columns] if columns else shown
        self.md.append(f"## {caption}\n\n{view.rename(columns=merged).round(decimals).to_markdown(index=False)}\n")

    def finish(self, title: str) -> Path:
        path = self.out / "summary.md"
        path.write_text(f"# {title}\n\n" + "\n".join(self.md), encoding="utf-8")
        return path


FACTOR_COLS = ["caso", "base", "mae_caso", "mae_base", "delta_mae", "ic_low", "ic_high", "veredito"]
ERR_COLS = ["model", "mae", "rmse", "r2", "mbe", "h1_mae", "h24_mae"]
TAIL_COLS = ["model", "peak25_mae", "peak35_mae", "peak50_mae", "peak35_under_rate", "std_ratio", "pred_p99"]
MAIN_COLS = ERR_COLS
MAIN_HEADERS = {"model": "Modelo", "mae": "MAE", "rmse": "RMSE", "wape": "WAPE (%)", "smape": "sMAPE (%)",
                "mape": "MAPE (%)", "r2": "R²", "mbe": "MBE", "h1_mae": "MAE H1", "h24_mae": "MAE H24",
                "peak25_mae": "MAE ≥25", "peak35_mae": "MAE ≥35", "peak50_mae": "MAE ≥50",
                "std_ratio": "Razão DP", "pred_p99": "p99 prev.", "true_p99": "p99 obs.",
                "peak35_under_rate": "Subestim. ≥35", "skill_vs_naive_ma_24h": "Habilidade vs. MM 24 h"}


HPO_NAMES = {
    "lr": "taxa de aprendizado", "weight_decay": "decaimento de pesos", "dropout": "dropout", "num_layers": "camadas",
    "hidden_dim": "neurônios", "pooling": "agregação", "loss_huber_delta": "δ de Huber",
    "hidden_dim_encoder": "unidades do codificador", "hidden_dim_decoder": "unidades do decodificador",
    "input_attention_hidden_dim": "unidades da atenção", "horizon_embedding_dim": "dimensão do horizonte",
    "n_estimators": "árvores", "learning_rate": "taxa de aprendizado", "max_bin": "max_bin", "max_depth": "profundidade",
    "min_child_weight": "peso mínimo do filho", "subsample": "subsample", "colsample_bytree": "colsample",
    "reg_lambda": "λ", "reg_alpha": "α", "gamma": "γ", "early_stopping_rounds": "parada antecipada",
}
POOLING_NAMES = {"attention": "atenção", "mean": "média", "last": "último estado"}


def _hpo_value(v) -> str:
    if isinstance(v, str):
        return POOLING_NAMES.get(v, v)
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}".replace(".", ",")
    return str(v)


def hpo_table(hpo_dir: Path) -> pd.DataFrame:
    """Hiperparametros selecionados (uma linha por HPO propria)."""
    import json

    rows = []
    for path in sorted(Path(hpo_dir).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        params = payload.get("best_params", {})
        text = "; ".join(f"{HPO_NAMES.get(k, k)} = {_hpo_value(v)}" for k, v in params.items())
        states = (payload.get("study") or {}).get("trial_states", {})
        pruned_at = (payload.get("study") or {}).get("prune_steps", [])
        rows.append({"modelo": pretty(payload.get("case", path.stem)), "tentativas": payload.get("n_trials_completed",
                     payload.get("n_trials_requested")), "podadas": states.get("PRUNED", payload.get("n_trials_gpu_oom", 0)),
                     "epoca_mediana_poda": float(np.median(pruned_at)) if pruned_at else None,
                     "hiperparametros": text})
    return pd.DataFrame(rows)


HPO_NET_ROWS = [
    ("lstm_direct__huber", "LSTM direta"), ("lstm_recursive__huber", "LSTM recursiva"), ("seq2seq_basic__huber", "Seq2Seq básico"),
    ("seq2seq_attention__huber", "Seq2Seq com atenção"), ("seq2seq_attention_new__huber", "Seq2Seq com atenção por faixas"),
    ("lstm_direct__wl1__ownhpo", "LSTM direta, perda ponderada"),
    ("seq2seq_attention_new__wl1__ownhpo", "Seq2Seq com atenção por faixas, perda ponderada"),
    ("lstm_direct__huber__pm10_history_no_decoder_proxy", "LSTM direta, PM10 só na janela"),
    ("lstm_direct__huber__pm25_time_only", "LSTM direta, sem PM10"),
]
HPO_XGB_COLS = [("xgboost__absolute", "Comparação principal"), ("xgboost__absolute__pm10_history_no_decoder_proxy", "PM10 só na janela"),
                ("xgboost__absolute__pm25_time_only", "Sem PM10")]
HPO_XGB_ROWS = [("n_estimators", "Número máximo de árvores"), ("learning_rate", "Taxa de aprendizado"), ("max_depth", "Profundidade máxima"),
                ("min_child_weight", "Peso mínimo por folha"), ("subsample", "Fração das janelas por árvore"),
                ("colsample_bytree", "Fração dos atributos por árvore"), ("reg_lambda", "Penalização $\\lambda$"),
                ("reg_alpha", "Penalização $\\alpha$"), ("gamma", "Ganho mínimo por divisão ($\\gamma$)")]


def _tex_number(value) -> str:
    """Número em notação brasileira; valores muito pequenos como potência de dez."""
    if isinstance(value, (int, np.integer)) or float(value).is_integer():
        return str(int(value))
    value = float(value)
    if 0 < abs(value) < 1e-3:
        exp = int(np.floor(np.log10(abs(value))))
        mant = round(value / 10 ** exp, 1)
        head = "" if mant == 1 else f"{mant:g}".replace(".", "{,}") + "\\times"
        return f"${head}10^{{{exp}}}$"
    return f"{value:.3g}".replace(".", ",")


def write_hpo_tables(hpo_dir: Path, out_path: Path) -> None:
    """Hiperparâmetros escolhidos: uma tabela para as redes e outra para o XGBoost, um hiperparâmetro por coluna ou linha."""
    import json

    def load(case):
        path = Path(hpo_dir) / f"{case}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    lines = ["\\begin{table}[!htbp]", "    \\centering",
             "    \\caption[Hiperparâmetros escolhidos para as redes neurais]{Hiperparâmetros escolhidos para as redes neurais. "
             "As cinco primeiras linhas são os modelos da comparação principal; as demais, as verificações. "
             "A coluna Taxa é a taxa de aprendizado; Decaimento, o decaimento de pesos; $\\delta$, o parâmetro da perda de Huber; e Completas, quantas das 24 tentativas da busca foram até o fim.}",
             "    \\label{tab:hpo_melhores}", "    \\small", "    \\setlength{\\tabcolsep}{4pt}", "    \\begin{tabular}{>{\\raggedright\\arraybackslash}p{0.24\\textwidth}rrrrrrr}", "        \\toprule",
             "        Modelo & Taxa & Decaimento & \\textit{Dropout} & Camadas & Neurônios & $\\delta$ & Completas \\\\", "        \\midrule"]
    for n, (case, label) in enumerate(HPO_NET_ROWS):
        payload = load(case)
        if payload is None:
            continue
        b = payload["best_params"]
        hidden = b.get("hidden_dim") or f'{b["hidden_dim_encoder"]}/{b["hidden_dim_decoder"]}'
        delta = "--" if "__wl1" in case else _tex_number(b["loss_huber_delta"])  # a perda ponderada não usa o delta
        done = (payload.get("study") or {}).get("trial_states", {}).get("COMPLETE", "--")
        if n == 5:
            lines.append("        \\midrule")
        lines.append(f'        {label} & {_tex_number(b["lr"])} & {_tex_number(b["weight_decay"])} & {_tex_number(b["dropout"])} & '
                     f'{b["num_layers"]} & {hidden} & {delta} & {done} \\\\')
    lines += ["        \\bottomrule", "    \\end{tabular}", "\\end{table}", "",
              "\\begin{table}[!htbp]", "    \\centering",
              "    \\caption[Hiperparâmetros escolhidos para o XGBoost]{Hiperparâmetros escolhidos para o XGBoost na comparação principal e nas duas verificações sem o PM10. "
              "No XGBoost, as 24 tentativas de cada busca foram até o fim.}",
              "    \\label{tab:hpo_xgboost}", "    \\small", "    \\begin{tabular}{lrrr}", "        \\toprule",
              "        Hiperparâmetro & " + " & ".join(label for _, label in HPO_XGB_COLS) + " \\\\", "        \\midrule"]
    payloads = [load(case) for case, _ in HPO_XGB_COLS]
    for key, label in HPO_XGB_ROWS:
        lines.append(f"        {label} & " + " & ".join("--" if p is None else _tex_number(p["best_params"][key]) for p in payloads) + " \\\\")
    lines += ["        \\bottomrule", "    \\end{tabular}", "\\end{table}", ""]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _read_summaries(runs_dir: Path, case: str) -> list[dict]:
    import json

    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(runs_dir) / case).glob("seed_*/summary.json"))]


def window_sensitivity_table(runs_dir: Path) -> pd.DataFrame:
    """MAE de VALIDACAO por janela de entrada (criterio de escolha; o teste nao entra na decisao)."""
    from scripts.thesis import protocol as P

    rows = []
    for family, base in (("LSTM direta", "lstm_direct__huber"), ("XGBoost", "xgboost__absolute")):
        for lookback in sorted({48, *P.WINDOW_LOOKBACKS}):
            case = base if lookback == 48 else f"{base}__in{lookback}"
            values = [s["val_mae"] for s in _read_summaries(runs_dir, case) if s.get("val_mae") is not None]
            if values:
                rows.append({"modelo": family, "janela_h": lookback, "val_mae": float(np.mean(values)),
                             "dp": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                             "sementes": len(values)})
    return pd.DataFrame(rows)


def imputation_sensitivity_table(store: RunStore, cases: Iterable[str], period: tuple[str, str | None]) -> pd.DataFrame:
    """MAE so em alvos observados (oficial) x incluindo os alvos imputados (sensibilidade)."""
    rows = []
    for case in cases:
        obs_mae, imp_mae, all_mae, n_obs, n_imp = [], [], [], [], []
        for seed in store.seeds(case):
            path = store.runs_dir / case / f"seed_{seed}" / "test_predictions_imputed_targets.csv.gz"
            if not path.exists():
                continue
            obs = store.period_frame(case, seed, period)
            imp = pd.read_csv(path, parse_dates=["datetime"])
            imp = S.restrict_period(imp, period[0], period[1])
            if obs.empty or imp.empty:
                continue
            e_obs = np.abs(obs["y_true"].to_numpy(float) - obs["y_pred"].to_numpy(float))
            e_imp = np.abs(imp["y_true_filled"].to_numpy(float) - imp["y_pred"].to_numpy(float))
            obs_mae.append(e_obs.mean()); imp_mae.append(e_imp.mean())
            all_mae.append((e_obs.sum() + e_imp.sum()) / (len(e_obs) + len(e_imp)))
            n_obs.append(len(e_obs)); n_imp.append(len(e_imp))
        if obs_mae:
            rows.append({"case": case, "model": pretty(case), "n_obs": int(np.mean(n_obs)), "n_imputed": int(np.mean(n_imp)),
                         "mae_observed": float(np.mean(obs_mae)), "mae_imputed_only": float(np.mean(imp_mae)),
                         "mae_all": float(np.mean(all_mae))})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["rank_observed"] = table["mae_observed"].rank(method="min").astype(int)
        table["rank_all"] = table["mae_all"].rank(method="min").astype(int)
    return table


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
OKABE_ITO = ["#000000", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442"]


def horizon_curves(store: RunStore, cases: Iterable[str], period) -> pd.DataFrame:
    """MAE por horizonte (1..24), media entre sementes."""
    rows = []
    for case in cases:
        seeds = store.seeds(case)
        if not seeds:
            continue
        per_seed = []
        for seed in seeds:
            frame = store.period_frame(case, seed, period)
            per_seed.append(frame.assign(err=(frame["y_pred"] - frame["y_true"]).abs()).groupby("horizon_step")["err"].mean())
        curve = pd.concat(per_seed, axis=1).mean(axis=1)
        rows += [{"case": case, "model": pretty(case), "horizon": int(h), "mae": float(v)} for h, v in curve.items()]
    return pd.DataFrame(rows)


GRAYS = ["#333333", "#666666", "#888888", "#555555", "#999999"]
NAIVE_STYLES = ["--", ":", "-.", (0, (5, 1)), (0, (1, 1))]


def plot_horizon_curves(curves: pd.DataFrame, path: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    grays_used = 0
    for i, (case, part) in enumerate(curves.groupby("case", sort=False)):
        dashed = case.startswith("naive")
        # previsões ingênuas em tons de cinza, para não repetir as cores dos modelos treinados
        color = GRAYS[grays_used % len(GRAYS)] if dashed else OKABE_ITO[i % len(OKABE_ITO)]
        grays_used += int(dashed)
        ax.plot(part["horizon"], part["mae"], color=color, lw=1.4 if dashed else 1.8,
                ls=NAIVE_STYLES[(grays_used - 1) % len(NAIVE_STYLES)] if dashed else "-", label=pretty(case))
    ax.set_xlabel("Horizonte de previsão (h)")
    ax.set_ylabel("MAE (µg/m³)")
    ax.set_xticks([1, 6, 12, 18, 24])
    # vírgula decimal, como no texto
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.grid(alpha=0.25)
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_event_window(store: RunStore, cases: list[str], period, path: Path, *, threshold: float = 35.0,
                      half_window_h: int = 60) -> bool:
    """Painel por modelo em torno do maior evento observado do periodo (media das sementes)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = [c for c in cases if store.seeds(c)]
    if not cases:
        return False
    truth = S.timeline(store.period_frame(cases[0], store.seeds(cases[0])[0], period))
    if truth.empty or truth["y_true"].max() < threshold:
        return False
    peak_time = truth.loc[truth["y_true"].idxmax(), "datetime"]
    lo, hi = peak_time - pd.Timedelta(hours=half_window_h), peak_time + pd.Timedelta(hours=half_window_h)
    fig, axes = plt.subplots(len(cases), 1, figsize=(7.4, 1.9 * len(cases)), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, case in zip(axes, cases):
        tls = _seed_timelines(store, case, period)
        merged = pd.concat([t.set_index("datetime")["y_pred"] for t in tls], axis=1).mean(axis=1).rename("y_pred")
        joined = truth.set_index("datetime")[["y_true"]].join(merged, how="left")
        window = joined[(joined.index >= lo) & (joined.index <= hi)]
        # mesma grade horaria das previsoes (os registros ficam no minuto :30); arredondar para a hora cheia
        # fazia o reindex descartar todos os pontos e o painel saia vazio
        full = pd.date_range(lo, hi, freq="h")
        window = window.reindex(full)  # buracos viram quebras na linha
        ax.plot(window.index, window["y_true"], color="black", lw=1.4, label="Observado")
        ax.plot(window.index, window["y_pred"], color=OKABE_ITO[1], lw=1.4, label="Previsão")
        ax.axhline(threshold, color="gray", lw=0.7, ls=":")
        ax.set_ylabel("µg/m³", fontsize=8)
        ax.set_title(pretty(case), fontsize=8, loc="left")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    import matplotlib.dates as mdates

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


def protocol_latex_tables() -> dict[str, str]:
    """Tabelas do Capitulo 4 geradas a partir do proprio protocolo (sem transcricao manual)."""
    from scripts.thesis import protocol as P

    same = pd.DataFrame(P.IDENTICAL_FOR_ALL, columns=["item", "definicao"])
    cases = pd.DataFrame(P.differences_table())
    cases = cases[cases["group"] != "window"].reset_index(drop=True)
    cases["case"] = cases["case"].map(pretty)
    cases["hyperparameters_from"] = cases["hyperparameters_from"].map(pretty)
    cases["loss"] = cases["loss"].map({"huber": "Huber", "weighted_l1": "abs. ponderada", "absolute": "erro absoluto"})
    for flag in ("residual_baseline", "aux_event_loss", "own_hpo"):
        cases[flag] = cases[flag].map({True: "sim", False: "não"})
    cases["contract"] = cases["contract"].map({"clean_pm10_decoder_proxy": "todas", "pm10_history_no_decoder_proxy": "PM10 só no histórico", "pm25_time_only": "só PM2,5 e tempo"})
    cases["group"] = cases["group"].map({"primary": "comparação principal", "loss": "função de perda", "extras": "fatores adicionais",
                                         "design_ablation": "desenho do Seq2Seq", "pm10_ablation": "variáveis de PM10",
                                         "hpo_check": "verificação da busca"})
    return {
        "protocolo_igual": to_latex(same, "Elementos do protocolo idênticos para todos os modelos", "tab:protocolo_igual",
                                    headers={"item": "Elemento", "definicao": "Definição"}),
        "protocolo_casos": to_latex(cases, "Casos experimentais e o que muda entre eles", "tab:protocolo_casos",
                                    columns=["case", "group", "loss", "residual_baseline", "aux_event_loss", "contract", "own_hpo"],
                                    headers={**DEFAULT_HEADERS, "own_hpo": "Busca própria", "case": "Caso", "group": "Grupo",
                                             "contract": "Variáveis", "residual_baseline": "Aprend. residual",
                                             "aux_event_loss": "Perda aux. de pico"}),
    }


def export_latex(tables_dir: Path, latex_dir: Path) -> list[Path]:
    """Copia as tabelas .tex geradas para a pasta do relatorio (``\\input`` no Capitulo 5)."""
    latex_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name, tex in protocol_latex_tables().items():
        (tables_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
    for path in sorted(Path(tables_dir).glob("*.tex")):
        target = latex_dir / path.name
        target.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        copied.append(target)
    for path in sorted(Path(tables_dir).glob("*.pdf")):  # figuras geradas (erro por horizonte, janela de evento)
        target = latex_dir / path.name
        target.write_bytes(path.read_bytes())
        copied.append(target)
    return copied


def run_all(runs_dir: Path, out_dir: Path, *, periods: Periods, n_boot: int = 2000, block_len: int = 168,
            dataset_path: Path | None = None, split_info: Mapping[str, str] | None = None) -> Path:
    from scripts.thesis import protocol as P

    store = RunStore(runs_dir)
    writer = Writer(out_dir)
    available = set(store.cases())
    primary = [c.name for c in P.select_cases(groups=["primary"]) if c.name in available]
    loss_cases = [c.name for c in P.select_cases(groups=["loss"]) if c.name in available]
    extras = [c.name for c in P.select_cases(groups=["extras"]) if c.name in available]
    baselines = [c for c in BASELINE_CASES if c in available]
    neural_primary = [c for c in primary if not c.startswith("xgboost")]
    archs = [a for a in ("lstm_direct", "lstm_recursive", "seq2seq_basic", "seq2seq_attention", "seq2seq_attention_new")]

    if dataset_path and split_info:
        blocks = describe_splits(dataset_path, **split_info)
        for col in ("inicio", "fim"):
            blocks[col] = pd.to_datetime(blocks[col]).dt.strftime("%d/%m/%Y")
        writer.table("splits", blocks, "Blocos cronológicos do conjunto de dados", decimals=2,
                     headers={"horas_com_entrada_velha_pct": "Entrada propagada (%)"})
    writer.table("protocolo_diferencas", pd.DataFrame(P.differences_table()),
                 "Casos experimentais e o que difere entre eles", decimals=2,
                 columns=["case", "group", "architecture", "loss", "residual_baseline", "aux_event_loss",
                          "contract", "hyperparameters_from"])

    hpo_dir = Path(runs_dir).parent / "hpo"
    write_hpo_tables(hpo_dir, Path(out_dir) / "hpo_melhores.tex")
    writer.table("janela_validacao", window_sensitivity_table(runs_dir),
                 "Sensibilidade à janela de entrada (MAE de validação, horizonte fixo de 24 h)",
                 headers={"modelo": "Modelo", "janela_h": "Janela (h)", "val_mae": "MAE validação", "dp": "DP", "sementes": "Sementes"},
                 decimals=3)

    for pname, period in periods.items():
        tag = pname
        lab = PERIOD_LABELS.get(tag, tag)
        main_cases = primary + baselines
        metrics = add_skill(metrics_table(store, main_cases, period))
        writer.table(f"metricas_{tag}", metrics, f"Métricas de erro no {lab}", columns=ERR_COLS, headers=MAIN_HEADERS)
        tail = metrics.assign(peak35_under_rate=metrics["peak35_under_rate"] * 100)
        writer.table(f"cauda_{tag}", tail, f"Métricas nas horas de pico e amplitude no {lab} (MAE em µg/m³)", columns=TAIL_COLS,
                     headers={**MAIN_HEADERS, "peak35_under_rate": "Subestim. ≥35 (%)"}, decimals=2)
        ens = add_skill(ensemble_table(store, primary + [], period))
        writer.table(f"ensemble_{tag}", ens, f"Ensemble das sementes (média das previsões): {lab}",
                     columns=[c for c in ERR_COLS if c != "skill_vs_naive_ma_24h"], headers=MAIN_HEADERS)
        if loss_cases or extras:
            factor_metrics = metrics_table(store, loss_cases + extras, period)
            writer.table(f"metricas_fatores_{tag}", factor_metrics, f"Fatores (perda, resíduo e perda auxiliar de pico), métricas de erro: {lab}",
                         columns=[c for c in ERR_COLS if c != "skill_vs_naive_ma_24h"], headers=MAIN_HEADERS)
            writer.table(f"cauda_fatores_{tag}", factor_metrics, f"Fatores (perda, resíduo e perda auxiliar de pico), métricas nas horas de pico: {lab}",
                         columns=TAIL_COLS, headers=MAIN_HEADERS)

        pair = pairwise_table(store, [c for c in primary + baselines if c != BEST_REFERENCE], BEST_REFERENCE, period,
                              n_boot=n_boot, block_len=block_len) if primary else pd.DataFrame()
        writer.table(f"pareado_{tag}", pair, f"Diferença de MAE em relação ao XGBoost, com IC de 95% (bootstrap em blocos): {lab}",
                     columns=["model", "diff", "ci_low", "ci_high", "verdict"])
        matrix = matrix_table(store, primary + [c for c in baselines if c == "ridge"], period, n_boot=n_boot, block_len=block_len)
        writer.table(f"matriz_{tag}", matrix, f"Diferença de MAE entre todos os pares de modelos: {lab}",
                     columns=["a", "b", "diff_a_minus_b", "ci_low", "ci_high", "verdict_a_vs_b"])

        event_frames, event_tests = [], []
        for thr in (35.0, 25.0):
            ev, ev_cmp = event_summary(store, [c for c in primary + baselines if store.seeds(c)], period, thr)
            event_frames.append(ev)
            event_tests.append(ev_cmp)
        writer.table(f"eventos_{tag}", pd.concat(event_frames) if event_frames else pd.DataFrame(),
                     f"Desempenho nos picos: {lab}",
                     columns=["model", "threshold", "n_events", "event_mae", "event_mbe", "event_under_rate", "peak_error"])
        writer.table(f"eventos_pareado_{tag}", pd.concat(event_tests) if event_tests else pd.DataFrame(),
                     f"Diferença de MAE por pico em relação à referência: {lab}",
                     columns=["model", "reference", "threshold", "estimate", "ci_low", "ci_high", "wins_a", "n_events", "verdict"])
        writer.table(f"dinamica_{tag}", dynamics_summary(store, primary + baselines, period),
                     f"Dinâmica horária: {lab}",
                     columns=["model", "level_corr", "diff_corr", "direction_accuracy", "diff_std_true", "diff_std_pred"])

        ev35 = event_frames[0] if event_frames else pd.DataFrame()
        writer.table(f"vitorias_{tag}", win_table(metrics, ev35, neural_primary + [c for c in primary if c.startswith("xgboost")],
                                                   matrix), f"Melhor modelo por critério: {lab}", decimals=3)
        writer.table(f"fatorial_perda_{tag}", factorial_table(store, period, archs),
                     f"Efeito da perda por arquitetura (abs. ponderada − Huber): {lab}",
                     columns=["arquitetura", "mae_huber", "mae_wl1", "delta_mae", "ic_low", "ic_high", "veredito"])
        writer.table(f"extras_{tag}", extras_table(store, period, {
            "seq2seq_attention_new__wl1_aux": "seq2seq_attention_new__wl1",
            "lstm_direct__huber_res": "lstm_direct__huber",
            "seq2seq_attention_new__huber_res": "seq2seq_attention_new__huber",
            "seq2seq_attention_new__wl1_aux_res": "seq2seq_attention_new__wl1_aux",
        }), f"Efeito isolado de fatores adicionais: {lab}", columns=FACTOR_COLS)
        design = {f"seq2seq_attention_new__huber__{k}": "seq2seq_attention_new__huber"
                  for k in ("no_reset", "input_feeding", "no_lag_buckets", "no_horizon_query")}
        curves = horizon_curves(store, [c for c in primary if not c.startswith("xgboost")] + [c for c in primary if c.startswith("xgboost")] + baselines, period)
        if not curves.empty:
            curves.to_csv(writer.out / f"erro_por_horizonte_{tag}.csv", index=False)
            plot_horizon_curves(curves, writer.out / f"erro_por_horizonte_{tag}.pdf")
        plot_event_window(store, ["lstm_direct__huber", "seq2seq_attention_new__huber", "xgboost__absolute", "naive_ma_24h"],
                          period, writer.out / f"janela_evento_{tag}.pdf")
        writer.table(f"ablacao_desenho_{tag}", extras_table(store, period, design),
                     f"Ablação de cada elemento do desenho do Seq2Seq com atenção por faixas: {lab}", columns=FACTOR_COLS)
        writer.table(f"sensibilidade_imputados_{tag}", imputation_sensitivity_table(store, primary, period),
                     f"Sensibilidade às métricas com valores preenchidos: {lab}",
                     columns=["model", "n_obs", "n_imputed", "mae_observed", "mae_imputed_only", "mae_all",
                              "rank_observed", "rank_all"],
                     headers={"n_obs": "Pares observados", "n_imputed": "Pares preenchidos", "mae_observed": "MAE observados",
                              "mae_imputed_only": "MAE preenchidos", "mae_all": "MAE todos",
                              "rank_observed": "Posição (observados)", "rank_all": "Posição (todos)"})
        writer.table(f"verificacao_hpo_{tag}", extras_table(store, period, {
            "lstm_direct__wl1__ownhpo": "lstm_direct__wl1",
            "seq2seq_attention_new__wl1__ownhpo": "seq2seq_attention_new__wl1",
        }), f"Efeito de refazer a busca de hiperparâmetros para a perda ponderada: {lab}", columns=FACTOR_COLS)
        writer.table(f"ablacao_pm10_{tag}", pm10_ablation_table(store, period), f"Ablação das variáveis de PM10: {lab}")

    return writer.finish("Resultados do protocolo experimental")


def main(argv: list[str] | None = None) -> None:
    from scripts.thesis import protocol as P
    from scripts.thesis.common import DATASETS_DIR, RUNS_DIR, TABLES_DIR

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    parser.add_argument("--out", type=Path, default=TABLES_DIR)
    parser.add_argument("--quick", action="store_true", help="menos repeticoes de bootstrap (revisao rapida)")
    parser.add_argument("--latex-dir", type=Path, default=None,
                        help="copia as tabelas .tex para esta pasta (ex.: ../TCC-RELATORIO/tex/tabelas)")
    args = parser.parse_args(argv)

    cfg = P.compose_cfg(P.CASES["lstm_direct__huber"], phase="final")
    periods = default_periods(str(cfg.protocol.holdout_start), dev_start=str(cfg.training.val_end))
    ds = DATASETS_DIR / "clean_pm10_decoder_proxy.parquet"
    path = run_all(
        args.runs, args.out,
        periods=periods,
        n_boot=200 if args.quick else int(cfg.protocol.bootstrap_reps),
        block_len=int(cfg.protocol.bootstrap_block_hours),
        dataset_path=ds if ds.exists() else None,
        split_info={"train_end": str(cfg.training.train_end), "val_end": str(cfg.training.val_end),
                    "holdout_start": str(cfg.protocol.holdout_start)},
    )
    if args.latex_dir:
        copied = export_latex(args.out, args.latex_dir)
        print(f"{len(copied)} tabelas LaTeX copiadas para {args.latex_dir}")
    else:
        protocol_tables = protocol_latex_tables()
        for name, tex in protocol_tables.items():
            (args.out / f"{name}.tex").write_text(tex, encoding="utf-8")
    print(f"Resumo: {path}")


if __name__ == "__main__":
    main()
