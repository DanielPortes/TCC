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
from scripts.run_quick_experiment import prepare_dataset_simple
from src.training.trainer import run_final_model_training


CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_pm25_cmd_sapo_48x24_seq2seq_70_15_15"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_root_cause_ablation_20260508"
EXPERIMENT_NAME = "Seq2Seq_Root_Cause_Ablation_2026_05_08"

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

PEAK_LOSS_OVERRIDES = [
    "model.loss_config.type=regime_asymmetric_huber",
    "model.loss_config.moderate_pollution_threshold=15.0",
    "model.loss_config.high_pollution_threshold=35.0",
    "model.loss_config.moderate_weight=1.35",
    "model.loss_config.high_weight=2.75",
    "model.loss_config.high_underestimate_factor=2.25",
    "model.loss_config.huber_delta=1.0",
    "model.loss_config.future_severity_boost=0.75",
    "model.loss_config.future_severity_start=25.0",
    "model.loss_config.future_severity_end=35.0",
    "model.loss_config.future_severity_power=1.0",
    "training.sampler.mode=station_future_regime_balanced",
    "+training.sampler.severity_thresholds=[12.0,25.0,35.0]",
]

SEMI_DIRECT_PERSISTENCE = [
    "model.residual_learning=true",
    "model.residual_baseline_mode=persistence",
    "model.decoder_strategy=semi_direct",
    "model.horizon_embedding_dim=16",
]

SEMI_DIRECT_SEASONAL = [
    "model.residual_learning=true",
    "model.residual_baseline_mode=seasonal_lag",
    "model.residual_baseline_lag=24",
    "model.decoder_strategy=semi_direct",
    "model.horizon_embedding_dim=16",
]

ALL_STRICT_CAUSAL_FUTURE = [
    "model.decoder_exog_allowlist_prefixes=null",
    "model.decoder_exog_allowlist_exact=null",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "control_current",
        "description": "Controle: seq2seq_attention atual, autoregressivo, sem residual explicito.",
        "overrides": [],
    },
    {
        "name": "all_strict_causal_future",
        "description": "Libera todas as covariaveis futuras estritamente causais ja presentes no dataset.",
        "overrides": ALL_STRICT_CAUSAL_FUTURE,
    },
    {
        "name": "semi_direct_persistence_residual",
        "description": "Remove propagacao autoregressiva e aprende correcao sobre persistencia causal.",
        "overrides": SEMI_DIRECT_PERSISTENCE,
    },
    {
        "name": "semi_direct_seasonal_residual",
        "description": "Aprende correcao sobre baseline sazonal t-24 alinhada por horizonte.",
        "overrides": SEMI_DIRECT_SEASONAL,
    },
    {
        "name": "input_attention_encoder",
        "description": "Liga selecao contextual de variaveis no encoder.",
        "overrides": [
            "model.use_input_attention_encoder=true",
            "model.input_attention_hidden_dim=96",
        ],
    },
    {
        "name": "peak_loss_sampler",
        "description": "Aumenta pressao sobre janelas com eventos e subestimacao de pico.",
        "overrides": PEAK_LOSS_OVERRIDES,
    },
    {
        "name": "full_root_cause_stack",
        "description": "Combina futuro causal amplo, residual sazonal, semi-direct, atencao de variaveis e loss/sampler de pico.",
        "overrides": [
            *ALL_STRICT_CAUSAL_FUTURE,
            *SEMI_DIRECT_SEASONAL,
            "model.use_input_attention_encoder=true",
            "model.input_attention_hidden_dim=96",
            "model.attention_bias_mode=recency",
            "model.attention_recency_strength=0.5",
            "model.use_decoder_exog_gate=true",
            *PEAK_LOSS_OVERRIDES,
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


def _amplitude_analysis(test_outputs_dir: Path) -> dict[str, Any]:
    path = test_outputs_dir / "test_predictions_window_level.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path).dropna(subset=["y_true", "y_pred"]).copy()
    if df.empty:
        return {}
    y_true = df["y_true"].to_numpy(dtype=float)
    y_pred = df["y_pred"].to_numpy(dtype=float)
    err = y_pred - y_true
    true_std = float(np.std(y_true))
    pred_std = float(np.std(y_pred))
    true_diff_std = float(np.std(np.diff(y_true))) if len(y_true) > 1 else float("nan")
    pred_diff_std = float(np.std(np.diff(y_pred))) if len(y_pred) > 1 else float("nan")
    return {
        "pred_std": pred_std,
        "true_std": true_std,
        "std_ratio": pred_std / true_std if true_std > 0 else None,
        "diff_std_ratio": pred_diff_std / true_diff_std if true_diff_std > 0 else None,
        "pred_p95": float(np.percentile(y_pred, 95)),
        "true_p95": float(np.percentile(y_true, 95)),
        "pred_p99": float(np.percentile(y_pred, 99)),
        "true_p99": float(np.percentile(y_true, 99)),
        "under_rate": float(np.mean(err < 0.0)),
    }


def _prepare_root_dataset_for_cfg(cfg) -> str:
    return str(prepare_dataset_simple(cfg))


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
        cfg = _compose_cfg([*spec["overrides"], *extra_overrides], run_name)
        dataset_path = _prepare_root_dataset_for_cfg(cfg)

        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        print(f"dataset={dataset_path}", flush=True)
        if extra_overrides:
            print(f"extra_overrides={extra_overrides}", flush=True)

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
            amplitude = _amplitude_analysis(artifact_dir)

            sampler_cfg = cfg.training.get("sampler", {}) or {}
            row = {
                "name": run_name,
                "description": spec["description"],
                "run_id": run_id,
                "dataset_path": dataset_path,
                "seed": int(cfg.seed),
                "train_window_stride": int(cfg.dataset.train_window_stride),
                "loss_type": str(cfg.model.loss_config.type),
                "sampler_mode": str(sampler_cfg.get("mode", "uniform")),
                "decoder_strategy": str(cfg.model.decoder_strategy),
                "residual_learning": bool(cfg.model.residual_learning),
                "residual_baseline_mode": str(cfg.model.residual_baseline_mode),
                "residual_baseline_lag": int(cfg.model.residual_baseline_lag),
                "horizon_embedding_dim": int(cfg.model.horizon_embedding_dim),
                "use_input_attention_encoder": bool(cfg.model.use_input_attention_encoder),
                "use_decoder_exog_gate": bool(cfg.model.use_decoder_exog_gate),
                "attention_bias_mode": str(cfg.model.attention_bias_mode),
                "attention_recency_strength": float(cfg.model.attention_recency_strength),
                "decoder_allowlist": (
                    "all_strict_causal"
                    if cfg.model.get("decoder_exog_allowlist_prefixes") is None
                    and cfg.model.get("decoder_exog_allowlist_exact") is None
                    else "configured_allowlist"
                ),
                "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
                **metrics,
                **analysis,
                **amplitude,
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
                        "mae": row.get("test/overall_mae"),
                        "rmse": row.get("test/overall_rmse"),
                        "peak35_mae": row.get("peak35_mae_recomputed"),
                        "peak35_mbe": row.get("peak35_mbe_recomputed"),
                        "h1_mae": row.get("horizon_1_mae"),
                        "h24_mae": row.get("horizon_24_mae"),
                        "std_ratio": row.get("std_ratio"),
                        "pred_p95": row.get("pred_p95"),
                        "true_p95": row.get("true_p95"),
                    },
                    indent=2,
                    default=float,
                ),
                flush=True,
            )

        rows = list(rows_by_name.values())
        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT_DIR / "seq2seq_root_cause_ablation_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_root_cause_ablation_summary.json", rows)

    if not ran_any:
        raise SystemExit("No variants selected for execution.")
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_root_cause_ablation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
