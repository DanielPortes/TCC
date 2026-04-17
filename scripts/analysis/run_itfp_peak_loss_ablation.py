from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, ListConfig, OmegaConf

from pipelines.utils.naming import generate_run_name
from src.training.trainer import run_final_model_training


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "itfp_peak_loss_ablation"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_07fade7c4be3.parquet"
EXPERIMENT_NAME = "Seq2SeqAttention_ITFP_PeakLoss_Ablation_2026_04_13"
TRACKING_URI = "http://127.0.0.1:5000"

BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "imputation=knn",
    "feature_set=fs_lag",
    "experiment=seq_len_24h",
    "period=consolidated",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "training.max_epochs_final=16",
    "training.patience_final=16",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=1",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=true",
    "training.log_attention_every_n_epochs=4",
    "training.log_test_artifacts=true",
    "training.log_learning_curves=true",
    "training.log_train_metrics=true",
    "model.compile_model=false",
    "model.attention_conditioning=previous_state",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

ABLATIONS = [
    {
        "name": "tf_default_artifacts",
        "overrides": [
            "model.scheduled_sampling_params.enabled=false",
            "model.loss_config.type=default",
        ],
    },
    {
        "name": "itfp_default_artifacts",
        "overrides": [
            "model.scheduled_sampling_params.enabled=true",
            "+model.scheduled_sampling_params.direction=increase",
            "+model.scheduled_sampling_params.max_ratio=1.0",
            "model.scheduled_sampling_params.initial_ratio=0.0",
            "model.scheduled_sampling_params.min_ratio=0.0",
            "model.scheduled_sampling_params.decay_type=linear",
            "model.scheduled_sampling_params.decay_rate=0.10",
            "model.scheduled_sampling_params.start_decay_epoch=0",
            "model.loss_config.type=default",
        ],
    },
    {
        "name": "itfp_adaptive_peak_artifacts",
        "overrides": [
            "model.scheduled_sampling_params.enabled=true",
            "+model.scheduled_sampling_params.direction=increase",
            "+model.scheduled_sampling_params.max_ratio=1.0",
            "model.scheduled_sampling_params.initial_ratio=0.0",
            "model.scheduled_sampling_params.min_ratio=0.0",
            "model.scheduled_sampling_params.decay_type=linear",
            "model.scheduled_sampling_params.decay_rate=0.10",
            "model.scheduled_sampling_params.start_decay_epoch=0",
            "model.loss_config.type=adaptive_asymmetric",
            "+model.loss_config.underestimate_weight=4.0",
            "+model.loss_config.gamma=2.0",
            "+model.loss_config.high_pollution_threshold=35.0",
            "+model.loss_config.high_pollution_weight=2.5",
            "+model.loss_config.use_huber=true",
            "+model.loss_config.huber_delta=1.0",
        ],
    },
    {
        "name": "itfp_regime_peak_artifacts",
        "overrides": [
            "model.scheduled_sampling_params.enabled=true",
            "+model.scheduled_sampling_params.direction=increase",
            "+model.scheduled_sampling_params.max_ratio=1.0",
            "model.scheduled_sampling_params.initial_ratio=0.0",
            "model.scheduled_sampling_params.min_ratio=0.0",
            "model.scheduled_sampling_params.decay_type=linear",
            "model.scheduled_sampling_params.decay_rate=0.10",
            "model.scheduled_sampling_params.start_decay_epoch=0",
            "model.loss_config.type=regime_asymmetric_huber",
            "+model.loss_config.moderate_pollution_threshold=15.0",
            "+model.loss_config.high_pollution_threshold=35.0",
            "+model.loss_config.moderate_weight=1.5",
            "+model.loss_config.high_weight=3.0",
            "+model.loss_config.high_underestimate_factor=2.5",
            "+model.loss_config.huber_delta=1.0",
        ],
    },
]

TRACKED_KEYS = [
    "train/loss",
    "train/mae",
    "val/loss",
    "val/mae",
    "val/rmse",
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

    import torch
    from torch.serialization import add_safe_globals

    add_safe_globals([DictConfig, ListConfig])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return int(ckpt.get("epoch")) if "epoch" in ckpt else None


def _walk_artifacts(client: MlflowClient, run_id: str, path: str = "") -> list[str]:
    found: list[str] = []
    entries = client.list_artifacts(run_id, path)
    for entry in entries:
        found.append(entry.path)
        if entry.is_dir:
            found.extend(_walk_artifacts(client, run_id, entry.path))
    return found


def _summarize_artifacts(client: MlflowClient, run_id: str) -> dict[str, object]:
    all_paths = _walk_artifacts(client, run_id)
    plot_paths = [p for p in all_paths if p.startswith("plots/")]
    test_output_paths = [p for p in all_paths if p.startswith("test_outputs/")]
    return {
        "artifact_count_total": len(all_paths),
        "artifact_count_plots": len(plot_paths),
        "artifact_count_test_outputs": len(test_output_paths),
        "artifact_examples": all_paths[:12],
    }


def _summarize_run(client: MlflowClient, run_id: str) -> dict:
    summary: dict[str, float | int | None | object] = {
        "best_checkpoint_epoch": _read_best_checkpoint_epoch(run_id),
        **_summarize_artifacts(client, run_id),
    }
    for key in TRACKED_KEYS:
        rows = _metric_history_map(client, run_id, key)
        if not rows:
            continue
        mode = "max" if key == "train/teacher_forcing_ratio" else "min"
        best = _best_from_history(rows, mode=mode)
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
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    rows: list[dict] = []
    for spec in ABLATIONS:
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
                "scheduled_sampling_enabled": bool(cfg.model.scheduled_sampling_params.enabled),
                "schedule_direction": str(cfg.model.scheduled_sampling_params.get("direction", "decrease")),
                "schedule_type": str(cfg.model.scheduled_sampling_params.decay_type),
                "schedule_initial_ratio": float(cfg.model.scheduled_sampling_params.initial_ratio),
                "schedule_min_ratio": float(cfg.model.scheduled_sampling_params.min_ratio),
                "schedule_max_ratio": float(cfg.model.scheduled_sampling_params.get("max_ratio", 1.0)),
                "schedule_decay_rate": float(cfg.model.scheduled_sampling_params.decay_rate),
                "schedule_start_epoch": int(cfg.model.scheduled_sampling_params.start_decay_epoch),
                "loss_type": str(cfg.model.loss_config.type),
                **metrics,
                **summary,
            }
            rows.append(row)
            print(json.dumps(row, indent=2, default=float), flush=True)

    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "itfp_peak_loss_ablation_summary.csv"
    json_path = OUTPUT_DIR / "itfp_peak_loss_ablation_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved summary to {csv_path}", flush=True)
    print(f"Saved summary to {json_path}", flush=True)


if __name__ == "__main__":
    main()
