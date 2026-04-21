#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from pipelines.flows.main_experiment import main_experiment_flow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single main experiment flow config.")
    parser.add_argument(
        "config_name",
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


def main() -> None:
    args = parse_args()
    main_experiment_flow(config_name=args.config_name, config_overrides=args.overrides)


if __name__ == "__main__":
    main()
