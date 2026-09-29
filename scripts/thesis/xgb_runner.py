"""HPO walk-forward e treino final do XGBoost multi-saida sob o protocolo do TCC.

Diferencas em relacao ao pipeline antigo:
* atributos e imputacao sao recalculados dentro de cada dobra da HPO
  (``thesis_dataset.build_thesis_dataset``), sem ancoras posteriores ao corte;
* o objetivo e ``reg:absoluteerror`` (consistente com o MAE), configuravel;
* o orcamento de HPO e igual ao das redes (24 tentativas).
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from omegaconf import DictConfig

from pipelines.tasks import model_tasks
from scripts.thesis import protocol as P
from scripts.thesis.common import (HPO_DIR, hpo_path, predictions_path, run_dir, summary_path,
                                   write_json)
from src.data import processing, thesis_dataset
from src.evaluation import metrics as M


def _default_device() -> str:
    """GPU acelera ~8x o XGBoost multi-saida; ``THESIS_XGB_DEVICE=cpu`` forca CPU."""
    forced = os.environ.get("THESIS_XGB_DEVICE", "").strip().lower()
    if forced in {"cpu", "cuda"}:
        return forced
    try:
        import torch

        return "cuda" if xgb.build_info().get("USE_CUDA", False) and torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover
        return "cpu"


def train_booster(native: dict[str, Any], dtrain: "xgb.DMatrix", dval: "xgb.DMatrix", rounds: int, early: int):
    """Treina com parada antecipada; se a GPU falhar (ex.: memoria), refaz em CPU."""
    kwargs = dict(num_boost_round=int(rounds), evals=[(dtrain, "train"), (dval, "eval")],
                  early_stopping_rounds=int(early), verbose_eval=False)
    try:
        return xgb.train(native, dtrain, **kwargs)
    except xgb.core.XGBoostError:
        if native.get("device") != "cuda":
            raise
        return xgb.train({**native, "device": "cpu"}, dtrain, **kwargs)


def native_params(params: dict[str, Any], seed: int, objective: str = P.XGB_OBJECTIVE) -> dict[str, Any]:
    native = {
        "objective": objective,
        "tree_method": "hist",
        "device": _default_device(),
        "multi_strategy": "multi_output_tree",
        "max_bin": int(params["max_bin"]),
        "max_depth": int(params["max_depth"]),
        "learning_rate": float(params["learning_rate"]),
        "subsample": float(params["subsample"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "verbosity": 0,
        "seed": int(seed),
        # XGBoost multi-saida so roda em CPU e domina o custo do protocolo: usa quase todos os nucleos.
        "nthread": max(1, (os.cpu_count() or 2) - 2),
    }
    for key in ("min_child_weight", "reg_lambda", "reg_alpha", "gamma"):
        if params.get(key) is not None:
            native[key] = float(params[key])
    return native


def suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    space = P.XGB_SEARCH_SPACE
    out: dict[str, Any] = {}
    for name, spec in space.items():
        if isinstance(spec, list):
            out[name] = trial.suggest_categorical(name, spec)
            continue
        low, high, kind = spec
        if kind == "int":
            out[name] = trial.suggest_int(name, low, high)
        else:
            out[name] = trial.suggest_float(name, low, high, log=(kind == "log"))
    return out


def _windows(df: pd.DataFrame, dates, cfg: DictConfig, *, stride: int):
    baseline_cfg = model_tasks._get_baseline_cfg(cfg)
    subset = df[df["Data e Hora"].isin(dates)]
    return model_tasks.create_xgboost_features(
        subset,
        cfg.data_source.target_col,
        cfg.experiment.in_seq_len,
        cfg.experiment.out_seq_len,
        return_metadata=True,
        append_known_future_inputs=True,
        known_future_mode="strict_causal",
        known_future_allowlist_prefixes=baseline_cfg.get("known_future_allowlist_prefixes"),
        known_future_allowlist_exact=baseline_cfg.get("known_future_allowlist_exact"),
        window_stride=stride,
        include_historical_target=True,
        include_station_features=True,
    )


def _complete_rows(meta: dict, horizon_indices) -> np.ndarray:
    return model_tasks._complete_horizon_selector(np.asarray(meta["target_observed_mask"], dtype=bool), horizon_indices)


def build_cv_folds(cfg: DictConfig, dataset_path: str, raw_wide: pd.DataFrame) -> list[dict[str, Any]]:
    """Dobras walk-forward com imputacao e atributos refeitos dentro de cada dobra."""
    df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())
    train_dates, val_dates, _ = model_tasks._resolve_holdout_dates(unique_dates, cfg)
    dev_dates = sorted(train_dates + val_dates)
    splits = processing.resolve_walk_forward_splits(dev_dates, split_cfg=cfg.training)
    if not splits:
        raise ValueError("Nenhuma dobra walk-forward criada para o XGBoost.")
    from src.training import trainer as trainer_mod

    spec = trainer_mod._thesis_spec_from_cfg(cfg)
    baseline_cfg = model_tasks._get_baseline_cfg(cfg)
    horizon_indices = model_tasks._resolve_horizon_indices(cfg.experiment.out_seq_len, baseline_cfg)
    train_stride = int(cfg.dataset.train_window_stride)
    eval_stride = int(cfg.dataset.eval_window_stride)
    folds = []
    for k, (fold_train, fold_val) in enumerate(splits, start=1):
        train_end = pd.to_datetime(fold_train).max()
        fold_end = pd.to_datetime(fold_val).max()
        fold_df = thesis_dataset.build_thesis_dataset(
            raw_wide[raw_wide.index <= fold_end], end_training_date=train_end, spec=spec
        )
        Xtr, ytr, mtr = _windows(fold_df, fold_train, cfg, stride=train_stride)
        Xva, yva, mva = _windows(fold_df, fold_val, cfg, stride=eval_stride)
        folds.append({
            "fold": k, "horizon_indices": horizon_indices,
            "X_train": Xtr, "y_train": ytr, "train_meta": mtr,
            "X_val": Xva, "y_val": yva, "val_meta": mva,
            "train_end": str(train_end), "val_end": str(fold_end),
        })
    return folds


def _fit_predict_val(params: dict[str, Any], fold: dict[str, Any], seed: int, objective: str):
    hi = fold["horizon_indices"]
    sel_tr = _complete_rows(fold["train_meta"], hi)
    sel_va = _complete_rows(fold["val_meta"], hi)
    if not sel_tr.any() or not sel_va.any():
        return None
    dtrain = xgb.DMatrix(fold["X_train"][sel_tr], label=fold["y_train"][:, hi][sel_tr])
    dval = xgb.DMatrix(fold["X_val"][sel_va], label=fold["y_val"][:, hi][sel_va])
    booster = train_booster(native_params(params, seed, objective), dtrain, dval,
                            params["n_estimators"], params["early_stopping_rounds"])
    pred = booster.predict(xgb.DMatrix(fold["X_val"]))
    return pred.reshape(-1, len(hi))


def cv_score(params: dict[str, Any], folds: list[dict[str, Any]], seed: int, objective: str) -> float:
    """MAE medio nas dobras, apenas em alvos observados (mesma regra das redes)."""
    scores = []
    for fold in folds:
        pred = _fit_predict_val(params, fold, seed, objective)
        if pred is None:
            return float("inf")
        hi = fold["horizon_indices"]
        truth = fold["y_val"][:, hi]
        observed = np.asarray(fold["val_meta"]["target_observed_mask"], dtype=bool)[:, hi]
        scores.append(M.mae(truth[observed], pred[observed]))
    return float(np.mean(scores)) if scores else float("inf")


def run_xgb_hpo(cfg: DictConfig, dataset_path: str, raw_wide: pd.DataFrame, case_name: str,
                n_trials: int | None = None) -> dict[str, Any]:
    n_trials = int(n_trials if n_trials is not None else cfg.optimization.n_trials)
    folds = build_cv_folds(cfg, dataset_path, raw_wide)
    HPO_DIR.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        direction="minimize",
        study_name=f"thesis_xgb_{case_name}",
        storage=f"sqlite:///{(HPO_DIR / 'xgb_studies.db').as_posix()}",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=int(cfg.seed)),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=min(8, n_trials)),
    )
    done = [t for t in study.trials if t.state in {optuna.trial.TrialState.COMPLETE,
                                                    optuna.trial.TrialState.PRUNED,
                                                    optuna.trial.TrialState.FAIL}]
    remaining = max(0, n_trials - len(done))
    if remaining:
        study.optimize(
            lambda trial: cv_score(suggest_params(trial), folds, int(cfg.seed) + trial.number, P.XGB_OBJECTIVE),
            n_trials=remaining, gc_after_trial=True, n_jobs=1,
        )
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("HPO do XGBoost sem tentativas completas.")
    payload = {
        "case": case_name, "family": "xgboost", "objective": P.XGB_OBJECTIVE,
        "n_trials_requested": n_trials, "n_trials_completed": len(completed),
        "best_value_cv_mae": float(study.best_value), "best_params": dict(study.best_trial.params),
        "folds": [{k: f[k] for k in ("fold", "train_end", "val_end")} for f in folds],
        "fold_specific_imputation": True,
    }
    write_json(hpo_path(case_name), payload)
    return payload


def run_xgb_final(cfg: DictConfig, dataset_path: str, case_name: str, seed: int,
                  params: dict[str, Any]) -> dict[str, Any]:
    df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())
    train_dates, val_dates, test_dates = model_tasks._resolve_holdout_dates(unique_dates, cfg)
    baseline_cfg = model_tasks._get_baseline_cfg(cfg)
    hi = model_tasks._resolve_horizon_indices(cfg.experiment.out_seq_len, baseline_cfg)
    labels = [i + 1 for i in hi]
    tr_stride = int(cfg.dataset.train_window_stride)
    ev_stride = int(cfg.dataset.eval_window_stride)
    Xtr, ytr, mtr = _windows(df_full, train_dates, cfg, stride=tr_stride)
    Xva, yva, mva = _windows(df_full, val_dates, cfg, stride=ev_stride)
    Xte, yte, mte = _windows(df_full, test_dates, cfg, stride=ev_stride)
    sel_tr, sel_va = _complete_rows(mtr, hi), _complete_rows(mva, hi)
    dtrain = xgb.DMatrix(Xtr[sel_tr], label=ytr[:, hi][sel_tr])
    dval = xgb.DMatrix(Xva[sel_va], label=yva[:, hi][sel_va])
    booster = train_booster(native_params(params, seed), dtrain, dval,
                            params["n_estimators"], params["early_stopping_rounds"])
    pred = np.asarray(booster.predict(xgb.DMatrix(Xte)), dtype=np.float32).reshape(-1, len(hi))
    evaluation = model_tasks._evaluate_xgboost_split_predictions(
        split_name="test", y=yte, y_pred=pred, metadata=mte,
        target_mask=np.asarray(mte["target_observed_mask"], dtype=bool),
        horizon_indices=hi, horizon_labels=labels, logger=None,
    )
    out = run_dir(case_name, seed)
    out.mkdir(parents=True, exist_ok=True)
    window_df = evaluation["window_df"]
    window_df.to_csv(predictions_path(case_name, seed), index=False)
    summary = {
        "case": case_name, "family": "xgboost", "seed": int(seed), "objective": P.XGB_OBJECTIVE,
        "params": params, "best_iteration": int(getattr(booster, "best_iteration", -1)),
        "train_windows": int(sel_tr.sum()), "test_pairs": int(len(window_df)),
        "metrics": M.summarize(window_df["y_true"], window_df["y_pred"]),
    }
    write_json(summary_path(case_name, seed), summary)
    return summary
