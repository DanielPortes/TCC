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
    CONFIG_NAME,
    CONFIGS_DIR,
    _analyze_test_outputs,
    _artifact_cache_dir,
    _artifact_test_outputs_dir,
    _best_checkpoint_epoch,
    _prepare_dataset_for_cfg,
    _write_json,
)
from src.training.trainer import run_final_model_training

OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_open_hypotheses_2026_04_21"
EXPERIMENT_NAME = "Seq2Seq_Open_Hypotheses_2026_04_21"

BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    "training.max_epochs_final=96",
    "training.patience_final=24",
    "training.accumulate_grad_batches=2",
    "training.dataset_device=cuda",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_learning_curves=false",
    "training.log_test_artifacts=true",
    "training.log_test_artifacts_max_rows=2000000",
    "training.monitor_metric_final=val/selection_score",
    "training.monitor_mode_final=min",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=5",
    "dataset.train_window_stride=4",
    "dataset.eval_window_stride=1",
    "model.attention_conditioning=previous_state",
    "model.decoder_exog_allowlist_prefixes=null",
    "model.decoder_exog_allowlist_exact=null",
    "data_source.disable_cache=false",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "control_best_regime_rerun",
        "description": "Controle da melhor configuracao atual: stride4, full future e attention previous_state.",
        "overrides": [],
    },
    {
        "name": "decoder_exog_gate_on",
        "description": "Liga feature gate no decoder agora que o bloco futuro completo esta disponivel.",
        "overrides": [
            "model.use_decoder_exog_gate=true",
        ],
    },
    {
        "name": "input_feeding_off",
        "description": "Remove input feeding para reduzir acoplamento autoregressivo do decoder.",
        "overrides": [
            "model.use_input_feeding=false",
        ],
    },
    {
        "name": "smaller_capacity_96x1",
        "description": "Simplifica capacidade do seq2seq com menos camadas e menor estado oculto.",
        "overrides": [
            "model.hidden_dim_encoder=96",
            "model.hidden_dim_decoder=96",
            "model.num_layers=1",
        ],
    },
    {
        "name": "peak_loss_regime",
        "description": "Troca a loss para regime_asymmetric_huber, priorizando erros de pico e subestimacao.",
        "overrides": [
            "model.loss_config.type=regime_asymmetric_huber",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.moderate_weight=1.5",
            "model.loss_config.high_weight=3.0",
            "model.loss_config.high_underestimate_factor=2.5",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    {
        "name": "peak_loss_regime_boosted",
        "description": "Mantem regime_asymmetric_huber e adiciona reweighting por severidade da janela futura.",
        "overrides": [
            "model.loss_config.type=regime_asymmetric_huber",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.moderate_weight=1.5",
            "model.loss_config.high_weight=3.5",
            "model.loss_config.high_underestimate_factor=3.0",
            "model.loss_config.huber_delta=1.0",
            "model.loss_config.future_severity_boost=1.5",
            "model.loss_config.future_severity_start=25.0",
            "model.loss_config.future_severity_end=50.0",
            "model.loss_config.future_severity_power=1.5",
        ],
    },
    {
        "name": "recency_biased_attention",
        "description": "Mantem decoder atual, mas adiciona viés de recencia na distribuicao de atencao.",
        "overrides": [
            "model.attention_bias_mode=recency",
            "model.attention_recency_strength=0.75",
        ],
    },
    {
        "name": "semi_direct_decoder",
        "description": "Remove realimentacao das previsoes: decoder usa ancora causal fixa em todos os horizontes.",
        "overrides": [
            "model.decoder_strategy=semi_direct",
        ],
    },
    {
        "name": "semi_direct_horizon_embedding",
        "description": "Semi-direct com embedding de horizonte para recuperar identidade temporal sem autoregressao.",
        "overrides": [
            "model.decoder_strategy=semi_direct",
            "model.horizon_embedding_dim=16",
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
    run_name_suffix = str(os.environ.get("RUN_NAME_SUFFIX", "") or "")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    rows_by_name = _load_existing_rows()
    ran_any = False

    for spec in VARIANTS:
        if selected_names and spec["name"] not in selected_names:
            continue
        ran_any = True

        run_name = f"{spec['name']}{run_name_suffix}"
        cfg = _compose_cfg([*spec["overrides"], *extra_overrides], run_name)
        dataset_path = _prepare_dataset_for_cfg(cfg)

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

            test_outputs_dir = _artifact_test_outputs_dir(
                client=client,
                run_id=run_id,
                dst_dir=_artifact_cache_dir(OUTPUT_DIR, run_name),
            )
            analysis = _analyze_test_outputs(test_outputs_dir)

            row = {
                "name": run_name,
                "base_name": spec["name"],
                "description": spec["description"],
                "run_id": run_id,
                "dataset_path": dataset_path,
                "seed": int(cfg.seed),
                "loss_type": str(cfg.model.loss_config.type),
                "train_window_stride": int(cfg.dataset.train_window_stride),
                "attention_conditioning": str(cfg.model.attention_conditioning),
                "attention_bias_mode": str(cfg.model.get("attention_bias_mode", "none")),
                "attention_recency_strength": float(cfg.model.get("attention_recency_strength", 0.0) or 0.0),
                "decoder_strategy": str(cfg.model.get("decoder_strategy", "autoregressive")),
                "horizon_embedding_dim": int(cfg.model.get("horizon_embedding_dim", 0) or 0),
                "hidden_dim_encoder": int(cfg.model.hidden_dim_encoder),
                "hidden_dim_decoder": int(cfg.model.hidden_dim_decoder),
                "num_layers": int(cfg.model.num_layers),
                "use_input_feeding": bool(cfg.model.use_input_feeding),
                "use_decoder_exog_gate": bool(cfg.model.use_decoder_exog_gate),
                "best_checkpoint_epoch": _best_checkpoint_epoch(run_id, experiment_name=EXPERIMENT_NAME),
                **metrics,
                **analysis,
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
                        "overall_mae": row.get("test/overall_mae"),
                        "overall_rmse": row.get("test/overall_rmse"),
                        "overall_r2": row.get("test/overall_r2"),
                        "peak35_mae": row.get("peak35_mae_recomputed"),
                        "peak35_mbe": row.get("peak35_mbe_recomputed"),
                        "h1_mae": row.get("horizon_1_mae"),
                        "h24_mae": row.get("horizon_24_mae"),
                        "h24_over_h1": row.get("horizon_last_over_h1"),
                    },
                    indent=2,
                    default=float,
                ),
                flush=True,
            )

        rows = list(rows_by_name.values())
        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT_DIR / "seq2seq_open_hypotheses_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_open_hypotheses_summary.json", rows)

    if not ran_any:
        raise SystemExit("No variants selected for execution.")

    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_open_hypotheses_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
