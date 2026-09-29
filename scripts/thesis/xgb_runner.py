"""HPO walk-forward e treino final do XGBoost sob o protocolo do TCC.

Estrategia multi-passo *direta* (Taieb et al., 2012): um modelo por horizonte h = 1..24, todos com os
mesmos hiperparametros. Cada horizonte treina com TODAS as janelas cujo alvo naquele horizonte foi
observado, a mesma regra de mascara das redes (perda somente em alvos observados). A versao
``multi_output_tree`` anterior exigia as 24 saidas observadas na mesma janela, o que descartava ~70% das
janelas de treino, e estourava os 8 GB da GPU nas configuracoes maiores da HPO.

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
from scripts.thesis.common import (HPO_DIR, hpo_path, imputed_predictions_path, predictions_path, run_dir, summary_path,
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


class XGBGpuMemoryError(RuntimeError):
    """A GPU nao comportou a configuracao. Nao ha retorno silencioso a CPU (seria inviavel em tempo)."""


def train_horizon_boosters(native: dict[str, Any], X_train: np.ndarray, y_train: np.ndarray,
                           observed_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                           observed_val: np.ndarray, rounds: int, early: int) -> list["xgb.Booster"]:
    """Um booster por horizonte; linhas sem alvo observado entram com peso zero (mascara das redes)."""
    dtrain = xgb.DMatrix(X_train)
    dval = xgb.DMatrix(X_val)
    boosters = []
    for h in range(y_train.shape[1]):
        w_tr = observed_train[:, h].astype(np.float32)
        w_va = observed_val[:, h].astype(np.float32)
        if w_tr.sum() == 0 or w_va.sum() == 0:
            raise ValueError(f"Horizonte {h + 1} sem alvos observados no treino ou na validacao.")
        dtrain.set_info(label=np.nan_to_num(y_train[:, h]), weight=w_tr)
        dval.set_info(label=np.nan_to_num(y_val[:, h]), weight=w_va)
        try:
            boosters.append(xgb.train(native, dtrain, num_boost_round=int(rounds),
                                      evals=[(dval, "eval")], early_stopping_rounds=int(early),
                                      verbose_eval=False))
        except xgb.core.XGBoostError as exc:
            if "memory" in str(exc).lower() or "cudaMalloc" in str(exc) or "device_vector" in str(exc):
                raise XGBGpuMemoryError(str(exc)[:200]) from exc
            raise
    return boosters


def predict_horizons(boosters: list["xgb.Booster"], X: np.ndarray) -> np.ndarray:
    dmat = xgb.DMatrix(X)
    return np.stack([np.asarray(b.predict(dmat, iteration_range=(0, b.best_iteration + 1)), dtype=np.float32)
                     for b in boosters], axis=1)


def native_params(params: dict[str, Any], seed: int, objective: str = P.XGB_OBJECTIVE) -> dict[str, Any]:
    native = {
        "objective": objective,
        "tree_method": "hist",
        "device": _default_device(),
        "max_bin": int(params["max_bin"]),
        "max_depth": int(params["max_depth"]),
        "learning_rate": float(params["learning_rate"]),
        "subsample": float(params["subsample"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "verbosity": 0,
        "seed": int(seed),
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


def _imputed_pairs(y: np.ndarray, pred: np.ndarray, meta: dict, hi, labels) -> pd.DataFrame:
    """Pares com alvo imputado (fora das metricas oficiais), para a analise de sensibilidade."""
    observed = np.asarray(meta["target_observed_mask"], dtype=bool)[:, hi]
    dates = np.asarray(meta["dates"])[:, hi]
    n, h = y.shape
    frame = pd.DataFrame({
        "sample_idx": np.repeat(np.arange(n), h), "horizon_step": np.tile(np.asarray(labels), n),
        "datetime": dates.reshape(-1), "station": np.repeat(np.asarray(meta["stations"]), h),
        "y_pred": np.clip(pred.reshape(-1).astype(float), 0.0, None), "y_true_filled": y.reshape(-1).astype(float),
    })
    keep = (~observed.reshape(-1)) & np.isfinite(frame["y_true_filled"]) & np.isfinite(frame["y_pred"])
    return frame[keep].reset_index(drop=True)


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
    obs_tr = np.asarray(fold["train_meta"]["target_observed_mask"], dtype=bool)[:, hi]
    obs_va = np.asarray(fold["val_meta"]["target_observed_mask"], dtype=bool)[:, hi]
    if not obs_tr.any() or not obs_va.any():
        return None
    boosters = train_horizon_boosters(
        native_params(params, seed, objective), fold["X_train"], fold["y_train"][:, hi], obs_tr,
        fold["X_val"], fold["y_val"][:, hi], obs_va, params["n_estimators"], params["early_stopping_rounds"])
    return predict_horizons(boosters, fold["X_val"])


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
        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(trial)
            try:
                return cv_score(params, folds, int(cfg.seed) + trial.number, P.XGB_OBJECTIVE)
            except XGBGpuMemoryError as exc:
                trial.set_user_attr("gpu_oom", str(exc))
                raise optuna.TrialPruned("GPU sem memoria para esta configuracao") from exc

        study.optimize(objective, n_trials=remaining, gc_after_trial=True, n_jobs=1)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("HPO do XGBoost sem tentativas completas.")
    payload = {
        "case": case_name, "family": "xgboost", "objective": P.XGB_OBJECTIVE,
        "n_trials_requested": n_trials, "n_trials_completed": len(completed),
        "best_value_cv_mae": float(study.best_value), "best_params": dict(study.best_trial.params),
        "n_trials_gpu_oom": sum(1 for t in study.trials if "gpu_oom" in t.user_attrs),
        "strategy": "direct_per_horizon",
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
    obs_tr = np.asarray(mtr["target_observed_mask"], dtype=bool)[:, hi]
    obs_va = np.asarray(mva["target_observed_mask"], dtype=bool)[:, hi]
    boosters = train_horizon_boosters(native_params(params, seed), Xtr, ytr[:, hi], obs_tr,
                                      Xva, yva[:, hi], obs_va, params["n_estimators"], params["early_stopping_rounds"])
    pred = predict_horizons(boosters, Xte)
    evaluation = model_tasks._evaluate_xgboost_split_predictions(
        split_name="test", y=yte, y_pred=pred, metadata=mte,
        target_mask=np.asarray(mte["target_observed_mask"], dtype=bool),
        horizon_indices=hi, horizon_labels=labels, logger=None,
    )
    val_pred = predict_horizons(boosters, Xva)
    val_mae = float(M.mae(yva[:, hi][obs_va], val_pred[obs_va]))
    out = run_dir(case_name, seed)
    out.mkdir(parents=True, exist_ok=True)
    window_df = evaluation["window_df"]
    window_df.to_csv(predictions_path(case_name, seed), index=False)
    _imputed_pairs(yte[:, hi], pred, mte, hi, labels).to_csv(imputed_predictions_path(case_name, seed), index=False)
    summary = {
        "case": case_name, "family": "xgboost", "seed": int(seed), "objective": P.XGB_OBJECTIVE,
        "params": params, "strategy": "direct_per_horizon", "best_iterations": [int(b.best_iteration) for b in boosters],
        "val_mae": val_mae, "device": str(native_params(params, seed).get("device")),
        "train_windows": int(obs_tr.any(axis=1).sum()), "train_targets": int(obs_tr.sum()), "test_pairs": int(len(window_df)),
        "metrics": M.summarize(window_df["y_true"], window_df["y_pred"]),
    }
    write_json(summary_path(case_name, seed), summary)
    return summary
