from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import mlflow
import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, ListConfig, OmegaConf

from pipelines.utils.naming import generate_run_name
from scripts.run_quick_experiment import prepare_dataset_simple
from src.training.trainer import run_final_model_training


CONFIGS_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "peak_error_balance_ablation_corrected"
EXPERIMENT_NAME = "Seq2SeqAttention_PeakErrorBalance_Ablation_Corrected_2026_04_13"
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
    "training.patience_final=4",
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
    "model.lr=0.0016",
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
    "+log_target=true",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

ABLATIONS = [
    {
        "name": "regime_log_global",
        "overrides": [],
    },
    {
        "name": "softer_peak_log_global",
        "overrides": [
            "model.loss_config.moderate_weight=1.25",
            "model.loss_config.high_weight=2.5",
            "model.loss_config.high_underestimate_factor=2.0",
        ],
    },
    {
        "name": "regime_log_station_mean",
        "overrides": [
            "training.monitor_metric_final=val/selection_score_station_mean",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "softer_peak_log_station_mean",
        "overrides": [
            "training.monitor_metric_final=val/selection_score_station_mean",
            "training.monitor_mode_final=min",
            "model.loss_config.moderate_weight=1.25",
            "model.loss_config.high_weight=2.5",
            "model.loss_config.high_underestimate_factor=2.0",
        ],
    },
    {
        "name": "softer_peak_log_station_mean_roll_stride2",
        "overrides": [
            "training.monitor_metric_final=val/selection_score_station_mean",
            "training.monitor_mode_final=min",
            "model.loss_config.moderate_weight=1.25",
            "model.loss_config.high_weight=2.5",
            "model.loss_config.high_underestimate_factor=2.0",
            "+feature_set.use_rolling_stats=true",
            "+feature_set.rolling_windows=[3,6,12,24]",
            "dataset.train_window_stride=2",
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
    "val/selection_score_station_mean",
    "val/selection_score_station_max",
    "val/Cascata_selection_score",
    "val/Piratininga_selection_score",
    "val/Cascata_mae",
    "val/Piratininga_mae",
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


def _dataset_cache_key(cfg: DictConfig) -> str:
    relevant = {
        "data_source": OmegaConf.to_container(cfg.data_source, resolve=True),
        "imputation": OmegaConf.to_container(cfg.imputation, resolve=True),
        "feature_set": OmegaConf.to_container(cfg.feature_set, resolve=True),
        "log_target": bool(cfg.get("log_target", False)),
    }
    return json.dumps(relevant, sort_keys=True, default=str)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    selected_names = {
        name.strip()
        for name in os.environ.get("ABLATION_NAMES", "").split(",")
        if name.strip()
    }

    json_path = OUTPUT_DIR / "peak_error_balance_ablation_summary.json"
    existing_rows: list[dict] = []
    if json_path.exists():
        try:
            existing_rows = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_rows = []

    rows: list[dict] = list(existing_rows)
    dataset_cache: dict[str, str] = {}
    for spec in ABLATIONS:
        if selected_names and spec["name"] not in selected_names:
            continue
        run_name = spec["name"]
        overrides = [*BASE_OVERRIDES, *spec["overrides"]]
        print(f"\n=== {run_name} ===", flush=True)
        cfg = _compose_cfg(overrides)
        data_key = _dataset_cache_key(cfg)
        dataset_path = dataset_cache.get(data_key)
        if dataset_path is None:
            dataset_path = str(prepare_dataset_simple(cfg))
            dataset_cache[data_key] = dataset_path
        print(f"dataset={dataset_path}", flush=True)

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            metrics = run_final_model_training(
                cfg=cfg,
                dataset_path=dataset_path,
                best_params={},
                parent_run_id=run_id,
            )
            summary = _summarize_run(client, run_id)
            row = {
                "name": run_name,
                "run_id": run_id,
                "dataset_path": dataset_path,
                "log_target": bool(cfg.get("log_target", False)),
                "lr": float(cfg.model.lr),
                "monitor_metric_final": str(cfg.training.get("monitor_metric_final", "val/selection_score")),
                "scheduled_sampling_enabled": bool(cfg.model.scheduled_sampling_params.enabled),
                "schedule_direction": str(cfg.model.scheduled_sampling_params.get("direction", "decrease")),
                "schedule_type": str(cfg.model.scheduled_sampling_params.decay_type),
                "schedule_initial_ratio": float(cfg.model.scheduled_sampling_params.initial_ratio),
                "schedule_min_ratio": float(cfg.model.scheduled_sampling_params.min_ratio),
                "schedule_max_ratio": float(cfg.model.scheduled_sampling_params.get("max_ratio", 1.0)),
                "schedule_decay_rate": float(cfg.model.scheduled_sampling_params.decay_rate),
                "schedule_start_epoch": int(cfg.model.scheduled_sampling_params.start_decay_epoch),
                "loss_type": str(cfg.model.loss_config.type),
                "moderate_weight": float(cfg.model.loss_config.moderate_weight),
                "high_weight": float(cfg.model.loss_config.high_weight),
                "high_underestimate_factor": float(cfg.model.loss_config.high_underestimate_factor),
                "use_rolling_stats": bool(cfg.feature_set.get("use_rolling_stats", False)),
                "rolling_windows": list(cfg.feature_set.get("rolling_windows", [])),
                "train_window_stride": int(cfg.dataset.train_window_stride),
                **metrics,
                **summary,
            }
            rows = [r for r in rows if r.get("name") != run_name]
            rows.append(row)
            print(json.dumps(row, indent=2, default=float), flush=True)

    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "peak_error_balance_ablation_summary.csv"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved CSV summary to {csv_path}")
    print(f"Saved JSON summary to {json_path}")


if __name__ == "__main__":
    main()
