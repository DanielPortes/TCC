from __future__ import annotations

import json
import os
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
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_guided_attention_ablation_20260508"
EXPERIMENT_NAME = "Seq2Seq_Guided_Attention_Ablation_2026_05_08"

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
    "model.aux_event.loss_weight=0.0",
    "model.loss_config.type=huber",
    "model.loss_config.huber_delta=1.0",
    "ignore_imputed_target_for_loss=true",
    "ignore_imputed_target_for_metrics=true",
]

GUIDANCE_MIXTURE = [
    "model.attention_guidance_mode=recency_lag_mixture",
    "model.attention_guidance_recency_weight=1.0",
    "model.attention_guidance_lag24_weight=1.0",
    "model.attention_guidance_lag48_weight=1.0",
    "model.attention_guidance_recency_tau=6.0",
    "model.attention_guidance_lag_width=2.0",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "guided_control_no_loss",
        "family": "control",
        "description": "Controle A/B: stack recomendado sem guided attention loss.",
        "overrides": [
            *MODEL_STACK,
            "model.attention_guidance_weight=0.0",
            "model.attention_guidance_mode=none",
        ],
    },
    {
        "name": "guided_kl_w001",
        "family": "guided_kl",
        "description": "Guided attention KL fraco para mistura recencia + lag24 + lag48.",
        "overrides": [
            *MODEL_STACK,
            *GUIDANCE_MIXTURE,
            "model.attention_guidance_loss=kl",
            "model.attention_guidance_weight=0.01",
        ],
    },
    {
        "name": "guided_kl_w003",
        "family": "guided_kl",
        "description": "Guided attention KL moderado para mistura recencia + lag24 + lag48.",
        "overrides": [
            *MODEL_STACK,
            *GUIDANCE_MIXTURE,
            "model.attention_guidance_loss=kl",
            "model.attention_guidance_weight=0.03",
        ],
    },
    {
        "name": "guided_kl_w010",
        "family": "guided_kl",
        "description": "Guided attention KL forte para mistura recencia + lag24 + lag48.",
        "overrides": [
            *MODEL_STACK,
            *GUIDANCE_MIXTURE,
            "model.attention_guidance_loss=kl",
            "model.attention_guidance_weight=0.10",
        ],
    },
    {
        "name": "guided_mse_w010",
        "family": "guided_mse",
        "description": "Guided attention MSE forte para mistura recencia + lag24 + lag48.",
        "overrides": [
            *MODEL_STACK,
            *GUIDANCE_MIXTURE,
            "model.attention_guidance_loss=mse",
            "model.attention_guidance_weight=0.10",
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


def _prepare_dataset_for_cfg(cfg) -> str:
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
        dataset_path = _prepare_dataset_for_cfg(cfg)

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
            amplitude = _amplitude_analysis(artifact_dir)
            attention = _attention_analysis(artifact_dir)

            row = {
                "name": run_name,
                "family": spec["family"],
                "description": spec["description"],
                "run_id": run_id,
                "dataset_path": dataset_path,
                "seed": int(cfg.seed),
                "train_window_stride": int(cfg.dataset.train_window_stride),
                "decoder_strategy": str(cfg.model.decoder_strategy),
                "residual_baseline_mode": str(cfg.model.residual_baseline_mode),
                "residual_baseline_lags": list(cfg.model.get("residual_baseline_lags", [])),
                "attention_guidance_weight": float(cfg.model.attention_guidance_weight),
                "attention_guidance_mode": str(cfg.model.attention_guidance_mode),
                "attention_guidance_loss": str(cfg.model.attention_guidance_loss),
                "attention_guidance_recency_weight": float(cfg.model.attention_guidance_recency_weight),
                "attention_guidance_lag24_weight": float(cfg.model.attention_guidance_lag24_weight),
                "attention_guidance_lag48_weight": float(cfg.model.attention_guidance_lag48_weight),
                "attention_guidance_recency_tau": float(cfg.model.attention_guidance_recency_tau),
                "attention_guidance_lag_width": float(cfg.model.attention_guidance_lag_width),
                "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
                **metrics,
                **analysis,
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
                        "mae": row.get("test/overall_mae"),
                        "rmse": row.get("test/overall_rmse"),
                        "peak35_mae": row.get("peak35_mae_recomputed"),
                        "h1_mae": row.get("horizon_1_mae"),
                        "h24_mae": row.get("horizon_24_mae"),
                        "attn_entropy": row.get("diag_attention_entropy_norm"),
                        "attn_last": row.get("diag_attention_last_step_mass"),
                        "attn_lag24": row.get("diag_attention_lag24_aligned_mass"),
                        "attn_lag48": row.get("diag_attention_lag48_aligned_mass"),
                    },
                    indent=2,
                    default=float,
                ),
                flush=True,
            )

        rows = list(rows_by_name.values())
        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT_DIR / "seq2seq_guided_attention_ablation_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_guided_attention_ablation_summary.json", rows)

    if not ran_any:
        raise SystemExit("No variants selected for execution.")
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_guided_attention_ablation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
