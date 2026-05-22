from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_quick_experiment import prepare_dataset_simple
from src.data import datasets, processing
from src.models.base import invert_log1p_pm25_safe
from src.training.trainer import MODEL_CLASSES, _resolve_checkpoint_dir, run_final_model_training


CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_pm25_cmd_sapo_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_attention_counterfactual_ablation_20260508"
EXPERIMENT_NAME = "Seq2Seq_Attention_Counterfactual_Ablation_2026_05_08"

BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    "training.max_epochs_final=12",
    "training.patience_final=4",
    "training.accumulate_grad_batches=1",
    "training.dataset_device=auto",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_learning_curves=false",
    "training.log_test_artifacts=false",
    "training.monitor_metric_final=val/selection_score",
    "training.monitor_mode_final=min",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=2",
    "dataset.train_window_stride=4",
    "dataset.eval_window_stride=1",
    "model.compile_model=false",
    "data_source.disable_cache=false",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

BASE_MODEL_OVERRIDES = [
    "model.residual_learning=true",
    "model.residual_baseline_mode=persistence",
    "model.decoder_strategy=semi_direct",
    "model.horizon_embedding_dim=16",
    "model.use_input_attention_encoder=true",
    "model.input_attention_hidden_dim=96",
    "model.input_attention_use_softmax=false",
    "model.use_decoder_exog_gate=false",
    "model.attention_conditioning=current_state",
    "model.attention_bias_mode=none",
    "model.attention_recency_strength=0.0",
    "model.attention_seasonal_strength=0.0",
    "model.attention_num_heads=1",
    "model.attention_score_activation=softmax",
    "model.attention_temperature=1.0",
    "model.attention_group_mode=none",
    "model.attention_query_use_horizon=false",
    "model.attention_query_use_decoder_exog=false",
]

COUNTERFACTUAL_MODES = [
    ("learned", "none", "Pesos aprendidos pelo modelo."),
    ("zero_context", "zero_context", "Remove completamente o vetor de contexto temporal."),
    ("uniform", "uniform", "Substitui atencao aprendida por media uniforme dos estados do encoder."),
    ("last", "last", "Forca todo o contexto para o ultimo timestep observado."),
    ("recency", "recency", "Forca uma distribuicao monotonicamente recente."),
    ("lag24", "lag24", "Forca o timestep alinhado com mesma hora do dia anterior."),
    ("lag48", "lag48", "Forca o timestep alinhado com mesma hora de dois dias antes."),
]


def _compose_cfg(variant_name: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=[*BASE_OVERRIDES, *BASE_MODEL_OVERRIDES])
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = variant_name
    OmegaConf.set_struct(cfg, True)
    return cfg


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def _checkpoint_path(experiment_name: str, run_id: str) -> Path:
    path = _resolve_checkpoint_dir(experiment_name, run_id) / "best_model.ckpt"
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _prepare_or_reuse_checkpoint(cfg) -> tuple[str, str, Path]:
    base_run_id = os.environ.get("BASE_RUN_ID", "").strip()
    base_experiment = os.environ.get("BASE_EXPERIMENT_NAME", "").strip() or EXPERIMENT_NAME
    if base_run_id:
        return base_run_id, base_experiment, _checkpoint_path(base_experiment, base_run_id)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    dataset_path = str(prepare_dataset_simple(cfg))
    with mlflow.start_run(run_name="learned_attention_base") as run:
        run_id = run.info.run_id
        run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params={},
            parent_run_id=run_id,
        )
    return run_id, EXPERIMENT_NAME, _checkpoint_path(EXPERIMENT_NAME, run_id)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def _build_test_loader(cfg, dataset_path: str, batch_size: int) -> tuple[DataLoader, list[str]]:
    df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    numeric_cols = sorted(
        [
            c
            for c in df_full.columns
            if c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df_full[c])
        ]
    )
    unique_dates = sorted(df_full["Data e Hora"].unique())
    train_dates, _val_dates, test_dates = processing.resolve_holdout_split_dates(
        unique_dates,
        split_cfg=cfg.training,
        default_val_ratio=float(cfg.training.get("val_ratio", 0.15)),
        default_test_ratio=float(cfg.training.get("test_ratio", 0.15)),
    )
    embargo_size = max(0, int(cfg.training.get("embargo_size", 0) or 0))
    if embargo_size > 0:
        test_dates = test_dates[embargo_size:]

    df_train = df_full[df_full["Data e Hora"].isin(train_dates)]
    df_test = df_full[df_full["Data e Hora"].isin(test_dates)]
    station_stats = processing.compute_station_stats(df_train, numeric_cols)

    _model_class, dataset_class = MODEL_CLASSES[cfg.model.name]
    include_station_features = cfg.model.get("include_station_features", True)
    num_stations = df_full["Estacao"].nunique()

    ds_test = dataset_class(
        df_test,
        cfg.experiment.in_seq_len,
        cfg.experiment.out_seq_len,
        cfg.data_source.target_col,
        station_stats,
        return_dates=True,
        device="cpu",
        fast_indexing=False,
        return_station=True,
        decoder_exog_exclude_prefixes=cfg.model.get("decoder_exog_exclude_prefixes", []),
        decoder_exog_allowlist_prefixes=cfg.model.get("decoder_exog_allowlist_prefixes", None),
        decoder_exog_allowlist_exact=cfg.model.get("decoder_exog_allowlist_exact", None),
        decoder_exog_mode=cfg.model.get("decoder_exog_mode", "default"),
        include_station_features=include_station_features,
        return_full_target=cfg.model.get("return_full_target", False),
        full_target_indices=cfg.model.get("full_target_indices", None),
        return_time_features=cfg.get("dataset", {}).get("return_time_features", False),
        return_future_inputs=bool(cfg.model.get("use_known_future_inputs", False)),
        known_future_mode=cfg.model.get("known_future_mode", cfg.get("known_future_mode", "strict_causal")),
        known_future_allowlist_prefixes=cfg.model.get("known_future_allowlist_prefixes", None),
        known_future_allowlist_exact=cfg.model.get("known_future_allowlist_exact", None),
        known_future_exclude_prefixes=cfg.model.get("known_future_exclude_prefixes", None),
        window_stride=cfg.get("dataset", {}).get("eval_window_stride", 1),
    )

    loader = DataLoader(
        ds_test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=datasets.fast_collate_fn,
    )
    return loader, numeric_cols


def _denormalize_predictions(model, batch: dict[str, Any], means_norm: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    y_norm = batch["target_normalized"]
    mean_target = batch["mean_target"]
    std_target = batch["std_target"]

    means_denorm = means_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
    y_denorm = y_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
    if model.hparams.get("log_target", False):
        means_denorm = invert_log1p_pm25_safe(means_denorm)
        y_denorm = invert_log1p_pm25_safe(y_denorm)

    metrics_mask = model._get_target_observed_mask(batch, y_denorm, for_metrics=True)
    if metrics_mask is not None:
        nan_value = torch.tensor(float("nan"), device=y_denorm.device, dtype=y_denorm.dtype)
        y_denorm = torch.where(metrics_mask, y_denorm, nan_value)
        means_denorm = torch.where(metrics_mask, means_denorm, nan_value)

    return (
        y_denorm.detach().cpu().numpy().astype(float),
        means_denorm.detach().cpu().numpy().astype(float),
    )


def _metrics_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    err = y_pred[finite] - y_true[finite]
    if err.size == 0:
        return {}

    row: dict[str, Any] = {
        "rows": int(err.size),
        "overall_mae": float(np.mean(np.abs(err))),
        "overall_rmse": float(np.sqrt(np.mean(np.square(err)))),
        "overall_mbe": float(np.mean(err)),
        "pred_std": float(np.nanstd(y_pred)),
        "true_std": float(np.nanstd(y_true)),
    }
    row["std_ratio"] = row["pred_std"] / row["true_std"] if row["true_std"] > 0 else None

    for horizon in [1, 6, 12, 24]:
        idx = horizon - 1
        if idx >= y_true.shape[1]:
            continue
        mask_h = np.isfinite(y_true[:, idx]) & np.isfinite(y_pred[:, idx])
        if mask_h.any():
            err_h = y_pred[mask_h, idx] - y_true[mask_h, idx]
            row[f"horizon_{horizon}_mae"] = float(np.mean(np.abs(err_h)))
            row[f"horizon_{horizon}_rmse"] = float(np.sqrt(np.mean(np.square(err_h))))

    peak35 = finite & (y_true > 35.0)
    if peak35.any():
        err_peak = y_pred[peak35] - y_true[peak35]
        row["peak35_count"] = int(peak35.sum())
        row["peak35_mae"] = float(np.mean(np.abs(err_peak)))
        row["peak35_mbe"] = float(np.mean(err_peak))
        row["peak35_underprediction_rate"] = float(np.mean(err_peak < 0.0))
    else:
        row["peak35_count"] = 0
    return row


def _load_model(ckpt_path: Path, device: torch.device):
    model_class, _dataset_class = MODEL_CLASSES["seq2seq_attention"]
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hparams = dict(checkpoint.get("hyper_parameters", {}))
    state_dict = dict(checkpoint["state_dict"])
    old_attn_v_key = "model.decoder.attention.attn_v.weight"
    new_attn_v_key = "model.decoder.attention.attn_v"
    if old_attn_v_key in state_dict and new_attn_v_key not in state_dict:
        state_dict[new_attn_v_key] = state_dict.pop(old_attn_v_key)
    model = model_class(**hparams)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def _evaluate_attention_mode(
    ckpt_path: Path,
    loader: DataLoader,
    device: torch.device,
    mode: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    model = _load_model(ckpt_path, device)
    model.model.decoder.attention.set_override_mode(mode)
    model._reset_attention_diagnostics_state()

    y_true_batches = []
    y_pred_batches = []
    for batch in loader:
        batch = _move_batch(batch, device)
        means_norm, _stds_norm, attention_weights, _event_logits, _aux_predictions = model.model(
            batch["encoder_input"],
            batch["decoder_input"],
            target_normalized=None,
            teacher_forcing_ratio=0.0,
        )
        model._update_attention_diagnostics(attention_weights.detach())
        y_true, y_pred = _denormalize_predictions(model, batch, means_norm)
        y_true_batches.append(y_true)
        y_pred_batches.append(y_pred)

    y_true_all = np.concatenate(y_true_batches, axis=0)
    y_pred_all = np.concatenate(y_pred_batches, axis=0)
    row = _metrics_from_arrays(y_true_all, y_pred_all)
    row.update({f"diag_{key}": value for key, value in model._attention_diagnostics().items()})
    return row, y_true_all, y_pred_all


@torch.no_grad()
def _evaluate_raw_lag_baselines(
    ckpt_path: Path,
    loader: DataLoader,
    device: torch.device,
    target_idx_in_numeric: int,
) -> list[tuple[str, dict[str, Any], np.ndarray, np.ndarray]]:
    model = _load_model(ckpt_path, device)
    rows = {
        "raw_persistence": {"y_true": [], "y_pred": []},
        "raw_lag24": {"y_true": [], "y_pred": []},
        "raw_lag48": {"y_true": [], "y_pred": []},
        "raw_mean_persist_lag24_lag48": {"y_true": [], "y_pred": []},
    }

    for batch in loader:
        batch = _move_batch(batch, device)
        y_norm = batch["target_normalized"]
        batch_size, horizon = y_norm.shape
        encoder_target = batch["encoder_input"][:, :, target_idx_in_numeric]
        seq_len = encoder_target.size(1)
        anchor = batch["decoder_input"][:, 0, 0]

        persistence = anchor.unsqueeze(1).expand(batch_size, horizon)
        lag24 = persistence.clone()
        lag48 = persistence.clone()
        lag_mean = persistence.clone()
        for step in range(horizon):
            candidates = [anchor]
            idx24 = seq_len - 24 + step
            if 0 <= idx24 < seq_len:
                lag24[:, step] = encoder_target[:, idx24]
                candidates.append(encoder_target[:, idx24])
            idx48 = seq_len - 48 + step
            if 0 <= idx48 < seq_len:
                lag48[:, step] = encoder_target[:, idx48]
                candidates.append(encoder_target[:, idx48])
            lag_mean[:, step] = torch.stack(candidates, dim=1).mean(dim=1)

        for name, pred_norm in [
            ("raw_persistence", persistence),
            ("raw_lag24", lag24),
            ("raw_lag48", lag48),
            ("raw_mean_persist_lag24_lag48", lag_mean),
        ]:
            y_true, y_pred = _denormalize_predictions(model, batch, pred_norm)
            rows[name]["y_true"].append(y_true)
            rows[name]["y_pred"].append(y_pred)

    output = []
    for name, values in rows.items():
        y_true_all = np.concatenate(values["y_true"], axis=0)
        y_pred_all = np.concatenate(values["y_pred"], axis=0)
        output.append((name, _metrics_from_arrays(y_true_all, y_pred_all), y_true_all, y_pred_all))
    return output


def _gradient_diagnostics(ckpt_path: Path, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model = _load_model(ckpt_path, device)
    model.train()
    model.model.decoder.attention.set_override_mode("none")
    model.zero_grad(set_to_none=True)

    batch = _move_batch(next(iter(loader)), device)
    saved_outputs = []
    saved_score_weights = []

    attention = model.model.decoder.attention
    original_compute_context = attention.compute_context
    original_score_weights = attention._score_weights

    def wrapped_compute_context(*args, **kwargs):
        context, weights = original_compute_context(*args, **kwargs)
        if context.requires_grad:
            context.retain_grad()
        if weights.requires_grad:
            weights.retain_grad()
        saved_outputs.append((context, weights))
        return context, weights

    def wrapped_score_weights(*args, **kwargs):
        weights = original_score_weights(*args, **kwargs)
        if weights.requires_grad:
            weights.retain_grad()
        saved_score_weights.append(weights)
        return weights

    attention.compute_context = wrapped_compute_context
    attention._score_weights = wrapped_score_weights
    try:
        means_norm, _stds_norm, _attention_weights, _event_logits, _aux_predictions = model.model(
            batch["encoder_input"],
            batch["decoder_input"],
            target_normalized=None,
            teacher_forcing_ratio=0.0,
        )
        y_norm = batch["target_normalized"]
        mask = model._get_target_observed_mask(batch, y_norm, for_metrics=False)
        if mask is not None and torch.any(mask):
            loss = F.l1_loss(means_norm[mask], y_norm[mask])
        else:
            loss = F.l1_loss(means_norm, y_norm)
        loss.backward()
    finally:
        attention.compute_context = original_compute_context
        attention._score_weights = original_score_weights

    def module_grad_norm(module: torch.nn.Module) -> float:
        total = 0.0
        for param in module.parameters():
            if param.grad is not None:
                total += float(param.grad.detach().pow(2).sum().item())
        return float(np.sqrt(total))

    context_norms = [
        float(context.grad.detach().norm().item())
        for context, _weights in saved_outputs
        if context.grad is not None
    ]
    weight_norms = [
        float(weights.grad.detach().norm().item())
        for _context, weights in saved_outputs
        if weights.grad is not None
    ]
    score_weight_norms = [
        float(weights.grad.detach().norm().item())
        for weights in saved_score_weights
        if weights.grad is not None
    ]

    attention_param_norm = module_grad_norm(model.model.decoder.attention)
    decoder_param_norm = module_grad_norm(model.model.decoder)
    encoder_param_norm = module_grad_norm(model.model.encoder)
    fc_out_norm = module_grad_norm(model.model.decoder.fc_out)
    return {
        "diagnostic_loss_l1_norm": float(loss.detach().item()),
        "attention_context_grad_norm_mean": float(np.mean(context_norms)) if context_norms else 0.0,
        "attention_context_grad_norm_max": float(np.max(context_norms)) if context_norms else 0.0,
        "attention_weights_grad_norm_mean": float(np.mean(weight_norms)) if weight_norms else 0.0,
        "attention_weights_grad_norm_max": float(np.max(weight_norms)) if weight_norms else 0.0,
        "attention_score_weights_grad_norm_mean": float(np.mean(score_weight_norms)) if score_weight_norms else 0.0,
        "attention_score_weights_grad_norm_max": float(np.max(score_weight_norms)) if score_weight_norms else 0.0,
        "attention_param_grad_norm": attention_param_norm,
        "decoder_param_grad_norm": decoder_param_norm,
        "encoder_param_grad_norm": encoder_param_norm,
        "fc_out_param_grad_norm": fc_out_norm,
        "attention_over_decoder_grad_ratio": attention_param_norm / decoder_param_norm if decoder_param_norm > 0 else None,
        "attention_over_fc_out_grad_ratio": attention_param_norm / fc_out_norm if fc_out_norm > 0 else None,
    }


def _prediction_delta(base_pred: np.ndarray, candidate_pred: np.ndarray) -> float | None:
    mask = np.isfinite(base_pred) & np.isfinite(candidate_pred)
    if not mask.any():
        return None
    return float(np.mean(np.abs(candidate_pred[mask] - base_pred[mask])))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = _compose_cfg("attention_counterfactual_base")
    dataset_path = str(prepare_dataset_simple(cfg))
    run_id, checkpoint_experiment, ckpt_path = _prepare_or_reuse_checkpoint(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_batch_size = int(os.environ.get("EVAL_BATCH_SIZE", cfg.training.batch_size_test))
    loader, numeric_cols = _build_test_loader(cfg, dataset_path, batch_size=eval_batch_size)
    grad_loader, _ = _build_test_loader(cfg, dataset_path, batch_size=int(os.environ.get("GRAD_BATCH_SIZE", 256)))

    rows = []
    learned_pred = None
    learned_true = None
    for name, mode, description in COUNTERFACTUAL_MODES:
        print(f"\n=== {name} ===", flush=True)
        metrics, y_true, y_pred = _evaluate_attention_mode(ckpt_path, loader, device, mode)
        if name == "learned":
            learned_pred = y_pred
            learned_true = y_true
        row = {
            "name": name,
            "kind": "attention_counterfactual",
            "description": description,
            "run_id": run_id,
            "checkpoint_experiment": checkpoint_experiment,
            "checkpoint_path": str(ckpt_path),
            **metrics,
        }
        if learned_pred is not None and name != "learned":
            row["prediction_delta_mae_vs_learned"] = _prediction_delta(learned_pred, y_pred)
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ["name", "overall_mae", "overall_rmse", "peak35_mae", "prediction_delta_mae_vs_learned", "diag_attention_lag24_aligned_mass"]}, indent=2, default=float), flush=True)

    target_idx = numeric_cols.index(cfg.data_source.target_col)
    for name, metrics, y_true, y_pred in _evaluate_raw_lag_baselines(ckpt_path, loader, device, target_idx):
        row = {
            "name": name,
            "kind": "raw_lag_baseline",
            "description": "Baseline deterministico sobre lags crus normalizados do historico.",
            "run_id": run_id,
            "checkpoint_experiment": checkpoint_experiment,
            "checkpoint_path": str(ckpt_path),
            **metrics,
        }
        if learned_pred is not None:
            row["prediction_delta_mae_vs_learned"] = _prediction_delta(learned_pred, y_pred)
        if learned_true is not None:
            row["target_delta_check"] = _prediction_delta(learned_true, y_true)
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ["name", "overall_mae", "overall_rmse", "peak35_mae", "prediction_delta_mae_vs_learned"]}, indent=2, default=float), flush=True)

    gradient = _gradient_diagnostics(ckpt_path, grad_loader, device)
    _write_json(OUTPUT_DIR / "attention_gradient_diagnostics.json", gradient)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "seq2seq_attention_counterfactual_ablation_summary.csv", index=False)
    _write_json(OUTPUT_DIR / "seq2seq_attention_counterfactual_ablation_summary.json", rows)
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_attention_counterfactual_ablation_summary.csv'}", flush=True)
    print(json.dumps(gradient, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
