from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

from pipelines.utils.naming import generate_run_name
from src.training.trainer import run_final_model_training


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "saturation_ablation"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_07fade7c4be3.parquet"
EXPERIMENT_NAME = "Seq2SeqAttention_Saturation_Ablation_2026_04_12"

BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "imputation=knn",
    "feature_set=fs_lag",
    "experiment=seq_len_24h",
    "period=consolidated",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "training.max_epochs_final=20",
    "training.patience_final=20",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=1",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_test_artifacts=false",
    "training.log_learning_curves=false",
    "model.compile_model=false",
    "model.attention_conditioning=previous_state",
    "model.loss_config.type=default",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

ABLATIONS = [
    {
        "name": "baseline_selection_sched",
        "overrides": [],
    },
    {
        "name": "no_sched_selection",
        "overrides": [
            "model.scheduled_sampling_params.enabled=false",
        ],
    },
    {
        "name": "stride2_selection_sched",
        "overrides": [
            "dataset.train_window_stride=2",
        ],
    },
    {
        "name": "stride4_selection_sched",
        "overrides": [
            "dataset.train_window_stride=4",
        ],
    },
    {
        "name": "monitor_loss_sched",
        "overrides": [
            "training.monitor_metric_final=val/loss",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "monitor_loss_no_sched",
        "overrides": [
            "model.scheduled_sampling_params.enabled=false",
            "training.monitor_metric_final=val/loss",
            "training.monitor_mode_final=min",
        ],
    },
]

TRACKED_KEYS = [
    "train/loss",
    "val/loss",
    "val/selection_score",
    "val/peak35_mae",
    "val/peak35_mbe",
    "train/teacher_forcing_ratio",
]


def _compose_cfg(overrides: list[str]):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name="base_config", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = generate_run_name(cfg)
    OmegaConf.set_struct(cfg, True)
    return cfg


def _metric_history_map(client: MlflowClient, run_id: str, key: str) -> list[dict]:
    history = client.get_metric_history(run_id, key)
    rows = [{"step": int(m.step), "value": float(m.value)} for m in history]
    rows.sort(key=lambda x: x["step"])
    return rows


def _best_from_history(rows: list[dict], mode: str = "min") -> dict | None:
    if not rows:
        return None
    if mode == "min":
        return min(rows, key=lambda x: (x["value"], x["step"]))
    return max(rows, key=lambda x: (x["value"], -x["step"]))


def _read_best_checkpoint_epoch(run_id: str) -> int | None:
    ckpt_path = (
        PROJECT_ROOT
        / "runtime"
        / "training"
        / EXPERIMENT_NAME
        / run_id
        / "checkpoints"
        / "best_model.ckpt"
    )
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return int(ckpt.get("epoch")) if "epoch" in ckpt else None


def _summarize_run(client: MlflowClient, run_id: str) -> dict:
    summary: dict[str, float | int | None] = {
        "best_checkpoint_epoch": _read_best_checkpoint_epoch(run_id),
    }
    for key in TRACKED_KEYS:
        rows = _metric_history_map(client, run_id, key)
        if not rows:
            continue
        best = _best_from_history(rows, mode="min" if key != "train/teacher_forcing_ratio" else "max")
        final = rows[-1]
        safe = key.replace("/", "__")
        summary[f"{safe}__final"] = final["value"]
        summary[f"{safe}__final_step"] = final["step"]
        if best is not None:
            summary[f"{safe}__best"] = best["value"]
            summary[f"{safe}__best_step"] = best["step"]
    return summary


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    selected_names = {
        name.strip()
        for name in os.environ.get("ABLATION_NAMES", "").split(",")
        if name.strip()
    }

    rows: list[dict] = []
    for spec in ABLATIONS:
        if selected_names and spec["name"] not in selected_names:
            continue
        run_name = spec["name"]
        overrides = [*BASE_OVERRIDES, *spec["overrides"]]
        print(f"\n=== {run_name} ===", flush=True)
        cfg = _compose_cfg(overrides)

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            metrics = run_final_model_training(
                cfg=cfg,
                dataset_path=str(DATASET_PATH),
                best_params={},
                parent_run_id=run_id,
            )
            summary = _summarize_run(client, run_id)
            row = {
                "name": run_name,
                "run_id": run_id,
                "train_window_stride": int(cfg.dataset.train_window_stride),
                "monitor_metric_final": str(cfg.training.monitor_metric_final),
                "scheduled_sampling_enabled": bool(cfg.model.scheduled_sampling_params.enabled),
                "scheduled_sampling_start_decay_epoch": int(
                    cfg.model.scheduled_sampling_params.get("start_decay_epoch", -1)
                ),
                **metrics,
                **summary,
            }
            rows.append(row)
            print(json.dumps(row, indent=2, default=float), flush=True)

    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "seq2seq_saturation_ablation_summary.csv"
    json_path = OUTPUT_DIR / "seq2seq_saturation_ablation_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved summary to {csv_path}", flush=True)
    print(f"Saved summary to {json_path}", flush=True)


if __name__ == "__main__":
    main()
