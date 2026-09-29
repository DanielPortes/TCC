from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.legacy.analysis.run_seq2seq_improvement_suite import (
    _analyze_test_outputs,
    _artifact_cache_dir,
    _artifact_test_outputs_dir,
    _best_checkpoint_epoch,
    _write_json,
)
from scripts.legacy.analysis.run_seq2seq_root_cause_ablation import _amplitude_analysis
from scripts.run_quick_experiment import prepare_dataset_simple
from src.training.trainer import run_final_model_training


CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_pm25_cmd_sapo_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_horizon_ablation_20260508"
EXPERIMENT_NAME = "Seq2Seq_Horizon_Ablation_2026_05_08"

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
    "training.log_test_artifacts=true",
    "training.log_test_artifacts_max_rows=2000000",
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

MODEL_STACK = [
    "model.residual_learning=true",
    "model.residual_baseline_mode=lag_ensemble",
    "model.residual_baseline_lags=[24,48]",
    "model.decoder_strategy=semi_direct",
    "model.horizon_embedding_dim=16",
    "model.use_input_attention_encoder=true",
    "model.input_attention_mode=contextual",
    "model.input_attention_hidden_dim=96",
    "model.input_attention_use_softmax=false",
    "model.use_decoder_exog_gate=false",
    "model.attention_conditioning=current_state",
    "model.attention_bias_mode=none",
    "model.attention_recency_strength=0.0",
    "model.attention_seasonal_strength=0.0",
    "model.attention_num_heads=1",
    "model.attention_score_type=additive",
    "model.attention_score_activation=softmax",
    "model.attention_temperature=1.0",
    "model.attention_group_mode=none",
    "model.attention_local_window=0",
    "model.attention_local_center=none",
    "model.attention_query_use_horizon=false",
    "model.attention_query_use_decoder_exog=false",
    "model.attention_guidance_weight=0.0",
    "model.aux_event.loss_weight=0.0",
    "model.loss_config.type=huber",
    "model.loss_config.huber_delta=1.0",
    "ignore_imputed_target_for_loss=true",
    "ignore_imputed_target_for_metrics=true",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "horizon_24_control",
        "out_seq_len": 24,
        "description": "Controle: tarefa original 48->24.",
    },
    {
        "name": "horizon_24_monitor_mae",
        "out_seq_len": 24,
        "description": "Diagnostico: 48->24 selecionando checkpoint por val/mae.",
        "overrides": [
            "training.monitor_metric_final=val/mae",
            "training.monitor_mode_final=min",
        ],
    },
    {
        "name": "horizon_12_only",
        "out_seq_len": 12,
        "description": "Ablacao: mesma entrada 48h, mas prevendo apenas 12h.",
    },
    {
        "name": "horizon_12_monitor_mae",
        "out_seq_len": 12,
        "description": "Diagnostico: 48->12 selecionando checkpoint por val/mae.",
        "overrides": [
            "training.monitor_metric_final=val/mae",
            "training.monitor_mode_final=min",
        ],
    },
]


def _compose_cfg(overrides: list[str], variant_name: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=[*BASE_OVERRIDES, *overrides])
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = variant_name
    OmegaConf.set_struct(cfg, True)
    return cfg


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


def _attention_analysis(test_outputs_dir: Path) -> dict[str, Any]:
    path = test_outputs_dir / "attention_diagnostics.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {f"diag_{key}": value for key, value in payload.items()}


def _safe_mean(values: pd.Series) -> float | None:
    if values.empty:
        return None
    return float(values.mean())


def _window_horizon_analysis(test_outputs_dir: Path, max_horizon: int = 12) -> dict[str, Any]:
    path = test_outputs_dir / "test_predictions_window_level.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if "horizon_step" not in df.columns:
        return {}
    df = df[df["horizon_step"].between(1, max_horizon)].copy()
    if df.empty:
        return {}

    error = df["y_pred"] - df["y_true"]
    abs_error = error.abs()
    squared_error = np.square(error)
    peak35_mask = df["y_true"] > 35.0
    peak50_mask = df["y_true"] > 50.0
    return {
        f"horizon_1_{max_horizon}_rows": int(len(df)),
        f"horizon_1_{max_horizon}_mae": float(abs_error.mean()),
        f"horizon_1_{max_horizon}_rmse": float(np.sqrt(squared_error.mean())),
        f"horizon_1_{max_horizon}_mbe": float(error.mean()),
        f"horizon_1_{max_horizon}_peak35_count": int(peak35_mask.sum()),
        f"horizon_1_{max_horizon}_peak35_mae": _safe_mean(abs_error[peak35_mask]),
        f"horizon_1_{max_horizon}_peak50_count": int(peak50_mask.sum()),
        f"horizon_1_{max_horizon}_peak50_mae": _safe_mean(abs_error[peak50_mask]),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_names = {
        name.strip()
        for name in os.environ.get("ABLATION_NAMES", "").split(",")
        if name.strip()
    }
    extra_overrides = [
        item.strip()
        for item in os.environ.get("EXTRA_OVERRIDES", "").split(";")
        if item.strip()
    ]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    rows_by_name = _load_existing_rows()
    ran_any = False
    for spec in VARIANTS:
        if selected_names and spec["name"] not in selected_names:
            continue
        ran_any = True
        run_name = spec["name"]
        out_seq_len = int(spec["out_seq_len"])
        overrides = [
            *MODEL_STACK,
            f"experiment.name=seq_len_48x{out_seq_len}_cmd_sapo_70_15_15",
            f"experiment.out_seq_len={out_seq_len}",
            *spec.get("overrides", []),
            *extra_overrides,
        ]
        cfg = _compose_cfg(overrides, run_name)
        dataset_path = str(prepare_dataset_simple(cfg))

        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        print(f"dataset={dataset_path}", flush=True)

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            metrics = run_final_model_training(
                cfg=cfg,
                dataset_path=dataset_path,
                best_params={},
                parent_run_id=run_id,
            )
            artifact_dir = _artifact_test_outputs_dir(
                client=client,
                run_id=run_id,
                dst_dir=_artifact_cache_dir(OUTPUT_DIR, run_name),
            )
            analysis = _analyze_test_outputs(artifact_dir)
            first12 = _window_horizon_analysis(artifact_dir, max_horizon=12)
            amplitude = _amplitude_analysis(artifact_dir)
            attention = _attention_analysis(artifact_dir)

            row = {
                "name": run_name,
                "description": spec["description"],
                "run_id": run_id,
                "dataset_path": dataset_path,
                "seed": int(cfg.seed),
                "in_seq_len": int(cfg.experiment.in_seq_len),
                "out_seq_len": out_seq_len,
                "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
                **metrics,
                **analysis,
                **first12,
                **amplitude,
                **attention,
            }
            rows_by_name[run_name] = row

            per_run_dir = OUTPUT_DIR / run_name
            per_run_dir.mkdir(parents=True, exist_ok=True)
            _write_json(per_run_dir / "summary.json", row)
            print(
                json.dumps(
                    {
                        "name": run_name,
                        "run_id": run_id,
                        "out_seq_len": row.get("out_seq_len"),
                        "overall_mae": row.get("test/overall_mae"),
                        "overall_rmse": row.get("test/overall_rmse"),
                        "overall_r2": row.get("test/overall_r2"),
                        "first12_mae": row.get("horizon_1_12_mae"),
                        "first12_rmse": row.get("horizon_1_12_rmse"),
                        "h1_mae": row.get("horizon_1_mae"),
                        "h12_mae": row.get("horizon_12_mae"),
                        "h24_mae": row.get("horizon_24_mae"),
                    },
                    indent=2,
                    default=float,
                ),
                flush=True,
            )

        rows = list(rows_by_name.values())
        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT_DIR / "seq2seq_horizon_ablation_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_horizon_ablation_summary.json", rows)

    if not ran_any:
        raise SystemExit("No variants selected for execution.")
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_horizon_ablation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
