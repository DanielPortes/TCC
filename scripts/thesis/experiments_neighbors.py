"""Verificação fora do protocolo oficial: as outras estações do município ajudam a prever a Sapo?

Duas formas de usar as estações Aeroporto e Córregos, de Conceição do Mato Dentro:

* ``vizinhas``: o PM2,5 e o PM10 das duas entram como variáveis de entrada (48 h anteriores);
* ``vizinhas_meteo``: o anterior mais a meteorologia medida no Aeroporto;
* ``global``: um único modelo treinado com as janelas das três estações, avaliado na Sapo.

Cada versão é avaliada com a Ridge, com o XGBoost nos hiperparâmetros oficiais e com o XGBoost após
uma busca aleatória própria (mesmo orçamento em todas as versões, escolhida na validação).

Uso: python -m scripts.thesis.experiments_neighbors --data-root /caminho/data --out saida.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from scripts.thesis.experiments_meteorology import (H, L, METEO, PERIODS, TEST_END, TEST_START, TRAIN_END, VAL_END, XGB,
                                                     XGB_PATIENCE, XGB_ROUNDS, block_bootstrap, causal_fill, fit_ridge, load)

STATIONS = {"sapo": "conceicao-do-mato-dentro-sapo", "aeroporto": "conceicao-do-mato-dentro-aeroporto-cmd",
            "corregos": "conceicao-do-mato-dentro-corregos"}
TUNE_TRIALS, TUNE_HORIZONS = 16, (0, 5, 11, 17, 23)


def build(target: pd.DataFrame, neighbors: list[pd.DataFrame], meteo: pd.DataFrame | None, station_id: int | None = None) -> dict:
    idx = target.index
    hist = []
    for frame in [target, *neighbors]:
        for col in ("PM2.5", "PM10"):
            hist += list(causal_fill(frame[col]))
    pm10 = hist[2]
    if meteo is not None:
        series = {c: meteo[c] for c in METEO}
        ang = np.deg2rad(meteo["Direcao do Vento"])
        series["vento_sen"], series["vento_cos"] = np.sin(ang), np.cos(ang)
        for s in series.values():
            hist += list(causal_fill(s))
    hist_arr = np.stack(hist, axis=1)
    hours = (idx - pd.Timestamp("2017-01-01")) / pd.Timedelta(hours=1)
    periodic = np.stack([f(2 * np.pi * k * hours / p) for p in PERIODS for k in (1, 2) for f in (np.sin, np.cos)], axis=1).astype(np.float32)
    lag24 = np.roll(pm10, 24)
    known_arr = np.concatenate([periodic, lag24[:, None], (lag24 - np.roll(pm10, 27))[:, None]], axis=1)

    y = target["PM2.5"].to_numpy(np.float32)
    obs = ~np.isnan(y)
    emit = np.arange(L - 1 + 27, len(idx) - H)
    X = np.concatenate([np.stack([hist_arr[t - L + 1:t + 1].ravel() for t in emit]),
                        np.stack([known_arr[t + 1:t + H + 1].ravel() for t in emit])], axis=1)
    if station_id is not None:  # modelo global: indica de qual estação é a janela
        onehot = np.zeros((len(emit), len(STATIONS)), np.float32)
        onehot[:, station_id] = 1.0
        X = np.concatenate([X, onehot], axis=1)
    t_emit, t_last = idx[emit], idx[emit + H]
    return {"X": X, "Y": np.nan_to_num(np.stack([y[t + 1:t + H + 1] for t in emit])), "O": np.stack([obs[t + 1:t + H + 1] for t in emit]),
            "train": np.asarray(t_last <= TRAIN_END) & (np.arange(len(emit)) % 2 == 0),
            "val": np.asarray((t_emit > TRAIN_END) & (t_last <= VAL_END)),
            "test": np.asarray((t_emit >= TEST_START - pd.Timedelta(hours=1)) & (t_last <= TEST_END))}


def pooled(frames: dict[str, pd.DataFrame]) -> dict:
    """Treino com as três estações; validação e teste apenas com a Sapo."""
    parts = [build(frames[name], [], None, station_id=i) for i, name in enumerate(STATIONS)]
    sapo = parts[0]
    X = np.concatenate([sapo["X"]] + [p["X"][p["train"]] for p in parts[1:]])
    Y = np.concatenate([sapo["Y"]] + [p["Y"][p["train"]] for p in parts[1:]])
    O = np.concatenate([sapo["O"]] + [p["O"][p["train"]] for p in parts[1:]])
    extra = len(X) - len(sapo["X"])
    pad = lambda mask, value: np.concatenate([mask, np.full(extra, value)])
    return {"X": X, "Y": Y, "O": O, "train": pad(sapo["train"], True), "val": pad(sapo["val"], False), "test": pad(sapo["test"], False)}


def _fit_h(d: dict, params: dict, h: int, device: str):
    otr, ova = d["O"][d["train"]][:, h], d["O"][d["val"]][:, h]
    dtr = xgb.DMatrix(d["X"][d["train"]][otr], d["Y"][d["train"]][otr, h])
    dva = xgb.DMatrix(d["X"][d["val"]][ova], d["Y"][d["val"]][ova, h])
    booster = xgb.train({**params, "device": device}, dtr, params.get("rounds", XGB_ROUNDS), evals=[(dva, "val")],
                        early_stopping_rounds=XGB_PATIENCE, verbose_eval=False)
    return booster, float(booster.best_score)


def fit_xgb(d: dict, params: dict, device: str) -> np.ndarray:
    dte = xgb.DMatrix(d["X"][d["test"]])
    cols = []
    for h in range(H):
        booster, _ = _fit_h(d, params, h, device)
        cols.append(booster.predict(dte, iteration_range=(0, booster.best_iteration + 1)))
    return np.stack(cols, axis=1)


def tune_xgb(d: dict, device: str, seed: int = 0) -> tuple[dict, float]:
    """Busca aleatória na validação, em cinco horizontes, com o mesmo orçamento para todas as versões."""
    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    for _ in range(TUNE_TRIALS):
        params = {**XGB, "rounds": 600, "max_depth": int(rng.choice([2, 3, 4, 6])), "learning_rate": float(np.exp(rng.uniform(np.log(0.02), np.log(0.15)))),
                  "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": float(rng.uniform(0.2, 1.0)),
                  "min_child_weight": float(np.exp(rng.uniform(np.log(0.5), np.log(20)))), "reg_lambda": float(np.exp(rng.uniform(np.log(0.1), np.log(20))))}
        score = float(np.mean([_fit_h(d, params, h, device)[1] for h in TUNE_HORIZONS]))
        if score < best[0]:
            best = (score, params)
    return best[1], best[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 21])
    ap.add_argument("--tune", action="store_true", help="acrescenta o XGBoost com busca aleatória própria")
    args = ap.parse_args()
    frames = {name: load(Path(args.data_root), station) for name, station in STATIONS.items()}
    sapo, aero = frames["sapo"], frames["aeroporto"]
    viz = [aero, frames["corregos"]]
    plans = {"sapo": {"base": lambda: build(sapo, [], None), "vizinhas": lambda: build(sapo, viz, None),
                      "meteo": lambda: build(sapo, [], aero), "vizinhas_meteo": lambda: build(sapo, viz, aero),
                      "global": lambda: pooled(frames)},
             "aeroporto": {"base": lambda: build(aero, [], None), "meteo": lambda: build(aero, [], aero)}}
    results = []
    for target, variants in plans.items():
        errors = {}
        for variant, make in variants.items():
            d = make()
            Yte, Ote = d["Y"][d["test"]], d["O"][d["test"]]
            runs = {"ridge": [fit_ridge(d)[0]], "xgboost": [fit_xgb(d, {**XGB, "seed": s}, args.device) for s in args.seeds]}
            if args.tune:
                runs["xgboost_busca"] = [fit_xgb(d, tune_xgb(d, args.device)[0], args.device)]
            for model, preds in runs.items():
                ae = np.mean([np.abs(p - Yte) for p in preds], axis=0) * Ote  # média do erro entre sementes
                errors[(model, variant)] = ae
                peak = Ote & (Yte >= 35)
                row = {"alvo": target, "entrada": variant, "modelo": model, "sementes": len(preds), "atributos": int(d["X"].shape[1]),
                       "janelas_treino": int(d["train"].sum()), "MAE": float(ae.sum() / Ote.sum()),
                       "MAE_h1": float(ae[:, 0].sum() / Ote[:, 0].sum()), "MAE_h24": float(ae[:, -1].sum() / Ote[:, -1].sum()),
                       "MAE_pico": float(ae[peak].mean())}
                if variant != "base":
                    base = errors[(model, "base")]
                    lo, hi = block_bootstrap((ae - base).sum(1), Ote.sum(1))
                    row.update({"delta_vs_base": row["MAE"] - float(base.sum() / Ote.sum()), "ic_inf": lo, "ic_sup": hi})
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
