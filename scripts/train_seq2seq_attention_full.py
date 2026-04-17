from __future__ import annotations

import json
from pathlib import Path

import mlflow
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from pipelines.utils.naming import generate_run_name
from src.training.trainer import run_final_model_training


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATASET_PATH = PROJECT_ROOT / "data/processed/dataset_07fade7c4be3.parquet"
EXPERIMENT_NAME = "Seq2SeqAttention_FullTrain_Tuned_2026_04_12"
META_PATH = PROJECT_ROOT / "runtime/training_manual/seq2seq_attention_full_train_meta.json"


def main() -> None:
    overrides = [
        "imputation=knn",
        "training.max_epochs_final=12",
        "training.patience_final=12",
        "training.scheduler.enabled=true",
        "training.scheduler.warmup_epochs=1",
        "training.enable_rich_progress=false",
        "training.enable_lr_monitor=false",
        "training.log_attention=false",
        "baseline.enabled=false",
        "model.compile_model=false",
        "model.attention_conditioning=previous_state",
        "model.loss_config.type=default",
        f"mlflow.experiment_name={EXPERIMENT_NAME}",
    ]

    META_PATH.parent.mkdir(parents=True, exist_ok=True)

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name="base_config", overrides=overrides)

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = generate_run_name(cfg)
    OmegaConf.set_struct(cfg, True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    meta = {
        "experiment_name": EXPERIMENT_NAME,
        "dataset_path": str(DATASET_PATH),
        "run_name_tag": str(cfg.run_name_tag),
        "overrides": overrides,
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name=cfg.run_name_tag) as run:
        run_id = run.info.run_id
        meta["run_id"] = run_id
        META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"RUN_ID={run_id}", flush=True)
        print(f"RUN_NAME={cfg.run_name_tag}", flush=True)
        print(f"DATASET={DATASET_PATH}", flush=True)

        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=str(DATASET_PATH),
            best_params={},
            parent_run_id=run_id,
        )
        print("FINAL_METRICS=" + json.dumps(metrics, default=float), flush=True)


if __name__ == "__main__":
    main()
