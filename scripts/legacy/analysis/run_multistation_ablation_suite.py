from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from pipelines.utils.naming import generate_run_name
from src.data.processing import add_multistation_context_features
from src.training.trainer import run_final_model_training


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "multistation_ablation"
EXPERIMENT_NAME = "Seq2SeqAttention_Multistation_Ablation_2026_04_12"
BASE_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_07fade7c4be3.parquet"
MULTISTATION_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_07fade7c4be3_multistation.parquet"
LOCAL_CASCATA_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_07fade7c4be3_cascata.parquet"
LOCAL_PIRATININGA_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_07fade7c4be3_piratininga.parquet"


BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "imputation=knn",
    "feature_set=fs_lag",
    "experiment=seq_len_24h",
    "period=consolidated",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "training.max_epochs_final=12",
    "training.patience_final=12",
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
    {"name": "baseline_global", "overrides": []},
    {
        "name": "monitor_station_mean",
        "overrides": [
            "training.monitor_metric_final=val/selection_score_station_mean",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "monitor_station_max",
        "overrides": [
            "training.monitor_metric_final=val/selection_score_station_max",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "multistation_context",
        "overrides": [
            "feature_set.use_multistation_context=true",
        ],
        "dataset_variant": "multistation",
    },
    {
        "name": "station_peak_sampler",
        "overrides": [
            "training.sampler.mode=station_peak_balanced",
            "training.sampler.peak_threshold=35.0",
        ],
    },
    {
        "name": "station_embedding4",
        "overrides": [
            "model.station_embedding_dim=4",
            "model.station_embedding_mode=replace",
        ],
    },
    {
        "name": "combined_monitor_mean_context_sampler",
        "overrides": [
            "training.monitor_metric_final=val/selection_score_station_mean",
            "training.monitor_mode_final=min",
            "feature_set.use_multistation_context=true",
            "training.sampler.mode=station_peak_balanced",
            "training.sampler.peak_threshold=35.0",
        ],
        "dataset_variant": "multistation",
    },
    {
        "name": "local_cascata_only",
        "overrides": [
            "data_source.estacoes=[Cascata]",
        ],
        "dataset_variant": "cascata",
    },
    {
        "name": "local_piratininga_only",
        "overrides": [
            "data_source.estacoes=[Piratininga]",
        ],
        "dataset_variant": "piratininga",
    },
]


def _compose_cfg(overrides: list[str]):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name="base_config", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = generate_run_name(cfg)
    OmegaConf.set_struct(cfg, True)
    return cfg


def _ensure_ablation_datasets() -> dict[str, str]:
    if not BASE_DATASET_PATH.exists():
        raise FileNotFoundError(f"Base dataset not found: {BASE_DATASET_PATH}")

    df_base = pd.read_parquet(BASE_DATASET_PATH)

    if not MULTISTATION_DATASET_PATH.exists():
        df_multi = add_multistation_context_features(df_base.copy(), "PM2.5")
        df_multi.to_parquet(MULTISTATION_DATASET_PATH, index=False)

    if not LOCAL_CASCATA_DATASET_PATH.exists():
        df_base[df_base["Estacao"] == "Cascata"].copy().to_parquet(LOCAL_CASCATA_DATASET_PATH, index=False)

    if not LOCAL_PIRATININGA_DATASET_PATH.exists():
        df_base[df_base["Estacao"] == "Piratininga"].copy().to_parquet(LOCAL_PIRATININGA_DATASET_PATH, index=False)

    return {
        "base": str(BASE_DATASET_PATH),
        "multistation": str(MULTISTATION_DATASET_PATH),
        "cascata": str(LOCAL_CASCATA_DATASET_PATH),
        "piratininga": str(LOCAL_PIRATININGA_DATASET_PATH),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    dataset_variants = _ensure_ablation_datasets()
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
        dataset_path = dataset_variants[spec.get("dataset_variant", "base")]
        print(f"dataset={dataset_path}", flush=True)

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            metrics = run_final_model_training(
                cfg=cfg,
                dataset_path=dataset_path,
                best_params={},
                parent_run_id=run_id,
            )
            row = {
                "name": run_name,
                "run_id": run_id,
                "dataset_path": dataset_path,
                "monitor_metric_final": str(cfg.training.get("monitor_metric_final", "val/selection_score")),
                "stations": ",".join(cfg.data_source.estacoes),
                **metrics,
            }
            rows.append(row)
            print(json.dumps(row, indent=2, default=float), flush=True)

    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "seq2seq_multistation_ablation_summary.csv"
    json_path = OUTPUT_DIR / "seq2seq_multistation_ablation_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved summary to {csv_path}", flush=True)
    print(f"Saved summary to {json_path}", flush=True)


if __name__ == "__main__":
    main()
