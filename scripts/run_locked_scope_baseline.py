#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from pipelines.flows.baseline_flow import baseline_flow
from pipelines.flows.data_preparation import data_preparation_flow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run only the locked-scope baseline.")
    parser.add_argument(
        "config_name",
        nargs="?",
        default="thesis_pm25_cascata_48x24",
        help="Hydra config name under configs/.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        dest="overrides",
        help="Hydra override applied to the config. Can be repeated.",
    )
    return parser.parse_args()


def load_cfg(config_name: str, overrides: list[str] | None = None):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides or [])
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = f"baseline_only_{config_name}"
    OmegaConf.set_struct(cfg, True)
    return cfg


def main() -> None:
    args = parse_args()
    cfg = load_cfg(args.config_name, overrides=args.overrides)

    dataset_path = data_preparation_flow(cfg_full=cfg)
    client = MlflowClient()

    mlflow.set_experiment(cfg.mlflow.experiment_name)
    with mlflow.start_run(run_name=f"baseline_only_{args.config_name}") as run:
        result = baseline_flow(
            dataset_path=dataset_path,
            cfg_full=cfg,
            parent_run_id=run.info.run_id,
        )
        child_runs = client.search_runs(
            experiment_ids=[run.info.experiment_id],
            filter_string=(
                f"tags.mlflow.parentRunId = '{run.info.run_id}' "
                "and tags.model_type = 'xgboost_baseline'"
            ),
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )

    artifact_run_id = child_runs[0].info.run_id if child_runs else run.info.run_id

    print(f"config={args.config_name}")
    print(f"dataset_path={dataset_path}")
    print(f"parent_run_id={run.info.run_id}")
    print(f"run_id={artifact_run_id}")
    print(f"metrics={result}")


if __name__ == "__main__":
    main()
