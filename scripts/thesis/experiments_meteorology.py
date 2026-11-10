"""Verificação fora do protocolo oficial: variáveis meteorológicas reduzem o erro?

A estação Sapo não mede meteorologia, mas a estação Aeroporto, no mesmo município, mede. Este script
treina Ridge e XGBoost por horizonte (mesma divisão de datas, janela de 48 h e horizonte de 24 h do
protocolo) em três versões de entrada:

* ``base``: PM2,5, PM10, indicadores de ausência e termos periódicos;
* ``meteo``: base + as 48 h anteriores das variáveis meteorológicas do Aeroporto;
* ``oraculo``: meteo + a meteorologia observada nas 24 h previstas (teto otimista: previsão do tempo perfeita).

Uso: python -m scripts.thesis.experiments_meteorology --data-root /caminho/data --out saida.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

L, H = 48, 24
TRAIN_END, VAL_END = pd.Timestamp("2019-10-21 14:30:00"), pd.Timestamp("2020-05-27 06:30:00")
TEST_START, TEST_END = pd.Timestamp("2021-01-01 00:30:00"), pd.Timestamp("2023-12-31 23:30:00")
START = pd.Timestamp("2017-01-04 00:30:00")
METEO = ["Temperatura", "Umidade Relativa", "Velocidade do Vento", "Precipitacao", "Radiacao Solar", "Pressao Atmosferica"]
PERIODS = [6, 12, 24, 168, 8760]
RIDGE_ALPHAS = [1.0, 10.0, 1e2, 1e3, 1e4, 1e5]
# hiperparâmetros da busca oficial do XGBoost (runtime/reports/thesis_protocol/hpo/xgboost__absolute.json)
XGB = {"objective": "reg:absoluteerror", "tree_method": "hist", "max_bin": 128, "max_depth": 2,
       "learning_rate": 0.07453221010647458, "min_child_weight": 0.6743482387129308,
       "subsample": 0.6125716742746937, "colsample_bytree": 0.8545641645055122,
       "reg_lambda": 0.743178105827883, "reg_alpha": 1.1257038385269e-05, "gamma": 0.0971241116868163,
       "verbosity": 0, "seed": 42}
XGB_ROUNDS, XGB_PATIENCE = 320, 25


def load(root: Path, station: str) -> pd.DataFrame:
    raw = pd.read_csv(root / "OUTRAS_USINAS" / f"consolidado-{station}.csv", low_memory=False)
    tcol = next(c for c in raw.columns if "Data" in c)
    df = raw.drop(columns=[tcol]).apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(raw[tcol])
    return df[~df.index.duplicated()].reindex(pd.date_range(START, TEST_END, freq="h"))


def causal_fill(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Repete o último valor medido (sem usar o futuro) e devolve também o indicador de ausência."""
    miss = s.isna().to_numpy().astype(np.float32)
    return s.ffill().fillna(s.dropna().iloc[0]).to_numpy(np.float32), miss


def build(target: pd.DataFrame, meteo: pd.DataFrame, variant: str) -> dict:
    idx = target.index
    hist, names = [], []
    for col in ("PM2.5", "PM10"):
        v, m = causal_fill(target[col])
        hist += [v, m]
        names += [col, f"{col}__miss"]
    pm10 = hist[2]
    met_cols: list[np.ndarray] = []
    if variant != "base":
        series = {c: meteo[c] for c in METEO}
        ang = np.deg2rad(meteo["Direcao do Vento"])
        series["vento_sen"], series["vento_cos"] = np.sin(ang), np.cos(ang)
        for name, s in series.items():
            v, m = causal_fill(s)
            hist += [v, m]
            met_cols.append(v)
    hist_arr = np.stack(hist, axis=1)
    hours = (idx - pd.Timestamp("2017-01-01")) / pd.Timedelta(hours=1)
    periodic = np.stack([f(2 * np.pi * k * hours / p) for p in PERIODS for k in (1, 2) for f in (np.sin, np.cos)], axis=1).astype(np.float32)
    # PM10 de 24 h antes do instante previsto e sua variação em 3 h: conhecidos no instante de emissão
    lag24 = np.roll(pm10, 24)
    known = [periodic, lag24[:, None], (lag24 - np.roll(pm10, 27))[:, None]]
    if variant == "oraculo":
        known.append(np.stack(met_cols, axis=1))
    known_arr = np.concatenate(known, axis=1)

    y = target["PM2.5"].to_numpy(np.float32)
    obs = ~np.isnan(y)
    emit = np.arange(L - 1 + 27, len(idx) - H)
    X = np.concatenate([np.stack([hist_arr[t - L + 1:t + 1].ravel() for t in emit]),
                        np.stack([known_arr[t + 1:t + H + 1].ravel() for t in emit])], axis=1)
    Y = np.stack([y[t + 1:t + H + 1] for t in emit])
    O = np.stack([obs[t + 1:t + H + 1] for t in emit])
    t_emit, t_last = idx[emit], idx[emit + H]
    return {"X": X, "Y": np.nan_to_num(Y), "O": O, "t": t_emit,
            "train": np.asarray(t_last <= TRAIN_END) & (np.arange(len(emit)) % 2 == 0),
            "val": np.asarray((t_emit > TRAIN_END) & (t_last <= VAL_END)),
            "test": np.asarray((t_emit >= TEST_START - pd.Timedelta(hours=1)) & (t_last <= TEST_END))}


def fit_ridge(d: dict) -> tuple[np.ndarray, float]:
    Xtr = d["X"][d["train"]]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Z = lambda part: (d["X"][d[part]] - mu) / sd
    Ztr, Zva, Zte = Z("train"), Z("val"), Z("test")
    best = (np.inf, None)
    for alpha in RIDGE_ALPHAS:
        pred = np.stack([Ridge(alpha=alpha).fit(Ztr[d["O"][d["train"]][:, h]], d["Y"][d["train"]][d["O"][d["train"]][:, h], h]).predict(Zva) for h in range(H)], axis=1)
        mae = np.abs(pred - d["Y"][d["val"]])[d["O"][d["val"]]].mean()
        if mae < best[0]:
            best = (mae, alpha)
    alpha = best[1]
    pred = np.stack([Ridge(alpha=alpha).fit(Ztr[d["O"][d["train"]][:, h]], d["Y"][d["train"]][d["O"][d["train"]][:, h], h]).predict(Zte) for h in range(H)], axis=1)
    return pred, alpha


def fit_xgb(d: dict, device: str) -> np.ndarray:
    cols = []
    for h in range(H):
        otr, ova = d["O"][d["train"]][:, h], d["O"][d["val"]][:, h]
        dtr = xgb.DMatrix(d["X"][d["train"]][otr], d["Y"][d["train"]][otr, h])
        dva = xgb.DMatrix(d["X"][d["val"]][ova], d["Y"][d["val"]][ova, h])
        booster = xgb.train({**XGB, "device": device}, dtr, XGB_ROUNDS, evals=[(dva, "val")], early_stopping_rounds=XGB_PATIENCE, verbose_eval=False)
        cols.append(booster.predict(xgb.DMatrix(d["X"][d["test"]]), iteration_range=(0, booster.best_iteration + 1)))
    return np.stack(cols, axis=1)


def block_bootstrap(diff_sum: np.ndarray, count: np.ndarray, block: int = 168, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """IC de 95% da diferença de MAE, com blocos circulares de uma semana de instantes de emissão."""
    rng = np.random.default_rng(seed)
    n = len(count)
    starts = rng.integers(0, n, size=(reps, int(np.ceil(n / block))))
    out = np.empty(reps)
    for r in range(reps):
        ids = ((starts[r][:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        out[r] = diff_sum[ids].sum() / count[ids].sum()
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root = Path(args.data_root)
    aeroporto = load(root, "conceicao-do-mato-dentro-aeroporto-cmd")
    targets = {"sapo": load(root, "conceicao-do-mato-dentro-sapo"), "aeroporto": aeroporto}
    results = []
    for tname, target in targets.items():
        errors: dict[tuple[str, str], np.ndarray] = {}
        for variant in ("base", "meteo", "oraculo"):
            d = build(target, aeroporto, variant)
            Yte, Ote = d["Y"][d["test"]], d["O"][d["test"]]
            ridge_pred, alpha = fit_ridge(d)
            for model, pred in (("ridge", ridge_pred), ("xgboost", fit_xgb(d, args.device))):
                ae = np.abs(pred - Yte) * Ote
                errors[(model, variant)] = ae
                peak = Ote & (Yte >= 35)
                row = {"alvo": tname, "modelo": model, "entrada": variant, "atributos": int(d["X"].shape[1]),
                       "janelas_treino": int(d["train"].sum()), "MAE": float(ae.sum() / Ote.sum()),
                       "MAE_h1": float(ae[:, 0].sum() / Ote[:, 0].sum()), "MAE_h24": float(ae[:, -1].sum() / Ote[:, -1].sum()),
                       "MAE_pico": float(np.abs(pred - Yte)[peak].mean()), "horas_pico": int(peak.sum()),
                       "MBE": float(((pred - Yte) * Ote).sum() / Ote.sum()), "alpha": alpha if model == "ridge" else None}
                if variant != "base":
                    lo, hi = block_bootstrap((ae - errors[(model, "base")]).sum(1), Ote.sum(1))
                    row.update({"delta_vs_base": row["MAE"] - results[[r["alvo"] + r["modelo"] + r["entrada"] for r in results].index(tname + model + "base")]["MAE"], "ic_inf": lo, "ic_sup": hi})
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
