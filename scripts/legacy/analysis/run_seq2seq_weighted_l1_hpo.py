from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.legacy.analysis.run_sapo_clean_pm10_hpo_all_models import (  # noqa: E402
    CONFIG_NAME,
    CONFIGS_DIR,
    PM10_DECODER_EXACT,
    SEQ2SEQ_STACK,
    _prepare_clean_pm10_dataset,
)
from scripts.legacy.analysis.run_seq2seq_amplitude_behavior_ablation import (  # noqa: E402
    REFERENCE_SEQ2SEQ_RUN_ID,
    _load_predictions,
    _metric_block,
)
from scripts.run_quick_experiment import prepare_dataset_simple  # noqa: E402
from src.training.trainer import run_final_model_training, run_optuna_study  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_weighted_l1_hpo_20260509"
EXPERIMENT_NAME = "Seq2Seq_Weighted_L1_HPO_2026_05_09"

HPO_TRIALS = int(os.environ.get("WEIGHTED_L1_HPO_TRIALS", "18") or 18)
HPO_MAX_EPOCHS = int(os.environ.get("WEIGHTED_L1_HPO_MAX_EPOCHS", "14") or 14)
FINAL_MAX_EPOCHS = int(os.environ.get("WEIGHTED_L1_FINAL_MAX_EPOCHS", "48") or 48)

BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "optimization.max_epochs=0",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    f"training.max_epochs_final={FINAL_MAX_EPOCHS}",
    "training.patience_final=10",
    "training.patience_hpo=5",
    "training.n_splits_validation=1",
    "training.cv_val_size_ratio=0.15",
    "training.hpo_fold_specific_imputation=false",
    "training.accumulate_grad_batches=1",
    "training.dataset_device=auto",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_learning_curves=true",
    "training.log_test_artifacts=true",
    "training.log_test_artifacts_max_rows=2000000",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=3",
    "training.compile_for_hpo=false",
    "dataset.train_window_stride=4",
    "dataset.eval_window_stride=1",
    "model.compile_model=false",
    "data_source.disable_cache=false",
    "ignore_imputed_target_for_loss=true",
    "ignore_imputed_target_for_metrics=true",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

WEIGHTED_L1_CONTRACT = [
    *SEQ2SEQ_STACK,
    "model.decoder_exog_allowlist_prefixes=[sin_,cos_]",
    "model.decoder_exog_allowlist_exact=[PM10_proxy_exante,PM10_trend_exante]",
    "model.aux_event.loss_weight=0.0",
    "model.loss_config.type=weighted_l1",
    "model.loss_config.moderate_pollution_threshold=15.0",
    "model.loss_config.high_pollution_threshold=35.0",
]

SEARCH_SPACE: dict[str, str] = {
    "model.lr": "choice(0.0012,0.0018,0.0025,0.0035,0.005)",
    "model.weight_decay": "choice(0,0.000001,0.000005,0.00001,0.00005)",
    "model.dropout": "choice(0.10,0.15,0.20,0.25)",
    "model.hidden_dim_encoder": "choice(64,96,128)",
    "model.hidden_dim_decoder": "choice(64,96,128)",
    "model.num_layers": "choice(1,2)",
    "model.input_attention_hidden_dim": "choice(64,96,128)",
    "model.horizon_embedding_dim": "choice(8,16,24)",
    "model.loss_config.moderate_weight": "choice(1.00,1.05,1.10,1.15,1.20)",
    "model.loss_config.high_weight": "choice(1.20,1.35,1.50,1.65)",
    "model.loss_config.high_underestimate_factor": "choice(1.00,1.15,1.25,1.35,1.50)",
}

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "weighted_l1_hpo_mae",
        "description": "Weighted L1 com HPO monitorando val/mae.",
        "overrides": [
            "training.monitor_metric_hpo=val/mae",
            "training.monitor_mode_hpo=min",
            "training.monitor_metric_final=val/mae",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "weighted_l1_hpo_balanced_selection",
        "description": "Weighted L1 com HPO monitorando selection_score suave: 65% MAE, 25% pico, 10% vies de pico.",
        "overrides": [
            "selection_metric.overall_mae_weight=0.65",
            "selection_metric.peak_mae_weight=0.25",
            "selection_metric.peak_mbe_weight=0.10",
            "training.monitor_metric_hpo=val/selection_score",
            "training.monitor_mode_hpo=min",
            "training.monitor_metric_final=val/selection_score",
            "training.monitor_mode_final=min",
        ],
    },
]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def _compose_cfg(run_name: str, overrides: list[str]):
    compose_overrides = [*BASE_OVERRIDES, *WEIGHTED_L1_CONTRACT, *overrides]
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=compose_overrides)

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = run_name
    cfg.model.decoder_exog_allowlist_exact = list(PM10_DECODER_EXACT)
    cfg.model.decoder_exog_allowlist_prefixes = ["sin_", "cos_"]
    cfg.optimization.n_trials = HPO_TRIALS
    cfg.optimization.max_epochs = HPO_MAX_EPOCHS
    cfg.optimization.min_completed_trials = min(8, HPO_TRIALS)
    cfg.optimization.study_name_suffix = run_name
    cfg.hydra = {"sweeper": {"params": SEARCH_SPACE}}
    OmegaConf.set_struct(cfg, True)
    return cfg


def _download_outputs(client: MlflowClient, run_id: str, run_name: str, artifact_path: str) -> Path:
    dst_dir = OUTPUT_DIR / "artifacts" / run_name / artifact_path
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    return Path(client.download_artifacts(run_id, artifact_path, str(dst_dir)))


def _best_checkpoint_epoch(run_id: str) -> int | None:
    ckpt_path = PROJECT_ROOT / "runtime" / "training" / EXPERIMENT_NAME / run_id / "checkpoints" / "best_model.ckpt"
    if not ckpt_path.exists():
        return None
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch")
    return int(epoch) if epoch is not None else None


def _prepare_dataset() -> tuple[str, dict[str, Any]]:
    cfg = _compose_cfg("weighted_l1_hpo_dataset_base", ["training.monitor_metric_hpo=val/mae"])
    OmegaConf.set_struct(cfg, False)
    cfg.optimization.n_trials = 0
    cfg.optimization.max_epochs = 0
    OmegaConf.set_struct(cfg, True)
    base_dataset_path = str(prepare_dataset_simple(cfg))
    return _prepare_clean_pm10_dataset(base_dataset_path)


def _load_existing_rows() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not OUTPUT_DIR.exists():
        return rows
    for summary_path in OUTPUT_DIR.glob("*/summary.json"):
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        name = str(payload.get("name", "")).strip()
        if name:
            rows[name] = payload
    return rows


def _reference_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    amplitude_summary = (
        PROJECT_ROOT
        / "runtime"
        / "reports"
        / "seq2seq_amplitude_behavior_ablation_20260509"
        / "seq2seq_amplitude_behavior_ablation_summary.csv"
    )
    previous_summary = (
        PROJECT_ROOT
        / "runtime"
        / "reports"
        / "sapo_clean_pm10_hpo_all_models_20260509"
        / "sapo_clean_pm10_hpo_vs_reference.csv"
    )
    if amplitude_summary.exists():
        amp = pd.read_csv(amplitude_summary)
        keep = amp[
            amp["name"].isin(
                [
                    "weighted_l1_tiny",
                    "weighted_l1_medium",
                    "weighted_l1_light",
                    "reference_seq2seq_attention_hpo_mae",
                ]
            )
        ].copy()
        keep["kind"] = "reference"
        rows.extend(keep.to_dict("records"))
    if previous_summary.exists():
        prev = pd.read_csv(previous_summary)
        keep = prev[prev["name"].isin(["lstm_direct_clean_pm10_hpo", "xgboost_clean_pm10_hpo"])].copy()
        keep["kind"] = "external_reference"
        rows.extend(keep.to_dict("records"))
    return rows


def _run_variant(
    *,
    client: MlflowClient,
    spec: dict[str, Any],
    dataset_path: str,
    dataset_summary: dict[str, Any],
) -> dict[str, Any]:
    run_name = spec["name"]
    cfg = _compose_cfg(run_name, list(spec.get("overrides", [])))
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        mlflow.set_tag("feature_contract", "clean_pm10_decoder_proxy")
        mlflow.set_tag("ablation_goal", "weighted_l1_hpo")
        mlflow.set_tag("base_hpo_run_id", REFERENCE_SEQ2SEQ_RUN_ID)
        best_params = run_optuna_study(cfg, dataset_path, run_id)
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=best_params,
            parent_run_id=run_id,
        )

    test_dir = _download_outputs(client, run_id, run_name, "test_outputs")
    window, timeline = _load_predictions(test_dir)
    loss_cfg = cfg.model.get("loss_config", {}) or {}
    row = {
        "name": run_name,
        "kind": "hpo_weighted_l1",
        "description": spec["description"],
        "run_id": run_id,
        "dataset_path": dataset_path,
        "hpo_trials": HPO_TRIALS,
        "hpo_max_epochs": HPO_MAX_EPOCHS,
        "final_max_epochs": FINAL_MAX_EPOCHS,
        "monitor_metric_hpo": str(cfg.training.monitor_metric_hpo),
        "monitor_metric_final": str(cfg.training.monitor_metric_final),
        "selection_overall_weight": float(cfg.selection_metric.overall_mae_weight),
        "selection_peak_mae_weight": float(cfg.selection_metric.peak_mae_weight),
        "selection_peak_mbe_weight": float(cfg.selection_metric.peak_mbe_weight),
        "loss_type": str(loss_cfg.get("type", "default")),
        "best_checkpoint_epoch": _best_checkpoint_epoch(run_id),
        "best_params": best_params,
        "best_params_json": json.dumps(best_params, sort_keys=True, default=float),
        **dataset_summary,
        **metrics,
        **_metric_block(window, timeline),
    }
    return row


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_names = {
        item.strip()
        for item in os.environ.get("WEIGHTED_L1_HPO_NAMES", "").split(",")
        if item.strip()
    }
    force = os.environ.get("FORCE_WEIGHTED_L1_HPO", "0") == "1"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    dataset_path, dataset_summary = _prepare_dataset()
    _write_json(OUTPUT_DIR / "dataset_summary.json", dataset_summary)
    print(json.dumps(dataset_summary, indent=2, default=float), flush=True)

    rows_by_name = _load_existing_rows()
    for ref in _reference_rows():
        name = str(ref.get("name", "")).strip()
        if name:
            rows_by_name[name] = ref

    for spec in VARIANTS:
        run_name = spec["name"]
        if selected_names and run_name not in selected_names:
            continue
        if not force and run_name in rows_by_name:
            print(f"Skipping existing {run_name}", flush=True)
            continue
        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        row = _run_variant(
            client=client,
            spec=spec,
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
        )
        rows_by_name[run_name] = row
        _write_json(OUTPUT_DIR / run_name / "summary.json", row)
        _write_json(OUTPUT_DIR / run_name / "best_params.json", row.get("best_params", {}))
        print(
            json.dumps(
                {
                    "name": row["name"],
                    "run_id": row["run_id"],
                    "mae": row.get("test/overall_mae"),
                    "rmse": row.get("test/overall_rmse"),
                    "r2": row.get("test/overall_r2"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                    "peak35_mbe": row.get("peak35_mbe_recomputed"),
                    "std_ratio": row.get("std_ratio"),
                    "pred_p99": row.get("pred_p99"),
                    "true_p99": row.get("true_p99"),
                    "best_params": row.get("best_params"),
                },
                indent=2,
                default=float,
            ),
            flush=True,
        )

    rows = list(rows_by_name.values())
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "seq2seq_weighted_l1_hpo_summary.csv", index=False)
    _write_json(OUTPUT_DIR / "seq2seq_weighted_l1_hpo_summary.json", rows)
    columns = [
        "name",
        "kind",
        "test/overall_mae",
        "test/overall_rmse",
        "test/overall_r2",
        "peak35_mae_recomputed",
        "peak35_mbe_recomputed",
        "std_ratio",
        "pred_p99",
        "true_p99",
        "run_id",
    ]
    existing_cols = [col for col in columns if col in df.columns]
    print("\nSaved summary:", OUTPUT_DIR / "seq2seq_weighted_l1_hpo_summary.csv", flush=True)
    print(df[existing_cols].sort_values("test/overall_mae").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
