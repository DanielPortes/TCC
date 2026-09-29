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
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_attention_alignment_ablation_20260508"
EXPERIMENT_NAME = "Seq2Seq_Attention_Alignment_Ablation_2026_05_08"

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

PERSISTENCE_BASE = [
    "model.residual_learning=true",
    "model.residual_baseline_mode=persistence",
    "model.decoder_strategy=semi_direct",
    "model.horizon_embedding_dim=16",
    "model.use_input_attention_encoder=false",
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
    "model.input_attention_mode=contextual",
]

PERSISTENCE_INPUT_ATTENTION_SIGMOID = [
    *PERSISTENCE_BASE,
    "model.use_input_attention_encoder=true",
    "model.input_attention_hidden_dim=96",
    "model.input_attention_use_softmax=false",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "persistence_control_current_state",
        "description": "Controle novo: semi-direct + residual sobre persistencia, atencao temporal padrao.",
        "overrides": PERSISTENCE_BASE,
    },
    {
        "name": "persistence_previous_state_query",
        "description": "Usa o estado anterior como query e injeta contexto antes do passo LSTM do decoder.",
        "overrides": [
            *PERSISTENCE_BASE,
            "model.attention_conditioning=previous_state",
        ],
    },
    {
        "name": "persistence_recency_bias",
        "description": "Adiciona prior suave para timesteps recentes do encoder.",
        "overrides": [
            *PERSISTENCE_BASE,
            "model.attention_bias_mode=recency",
            "model.attention_recency_strength=0.5",
        ],
    },
    {
        "name": "persistence_seasonal_lag24_bias",
        "description": "Adiciona prior explicito para o timestep de mesma hora no dia anterior por horizonte.",
        "overrides": [
            *PERSISTENCE_BASE,
            "model.attention_bias_mode=seasonal_lag",
            "model.attention_seasonal_lag=24",
            "model.attention_seasonal_strength=2.0",
            "model.attention_seasonal_width=2.0",
        ],
    },
    {
        "name": "persistence_seasonal_lag24_bias_soft",
        "description": "Adiciona prior lag24 bem suave e largo para testar alinhamento horario sem forcar o contexto.",
        "overrides": [
            *PERSISTENCE_BASE,
            "model.attention_bias_mode=seasonal_lag",
            "model.attention_seasonal_lag=24",
            "model.attention_seasonal_strength=0.25",
            "model.attention_seasonal_width=4.0",
        ],
    },
    {
        "name": "persistence_recency_plus_lag24_bias",
        "description": "Combina prior de recencia e prior sazonal lag24.",
        "overrides": [
            *PERSISTENCE_BASE,
            "model.attention_bias_mode=recency_seasonal_lag",
            "model.attention_recency_strength=0.3",
            "model.attention_seasonal_lag=24",
            "model.attention_seasonal_strength=1.5",
            "model.attention_seasonal_width=2.0",
        ],
    },
    {
        "name": "persistence_input_attention_softmax",
        "description": "Liga input-attention por feature com normalizacao softmax.",
        "overrides": [
            *PERSISTENCE_BASE,
            "model.use_input_attention_encoder=true",
            "model.input_attention_hidden_dim=96",
            "model.input_attention_use_softmax=true",
            "model.input_attention_temperature=1.0",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid",
        "description": "Liga input-attention por feature com gates sigmoid independentes.",
        "overrides": PERSISTENCE_INPUT_ATTENTION_SIGMOID,
    },
    {
        "name": "persistence_input_attention_sigmoid_multihead4",
        "description": "Troca a atencao temporal single-head por multi-head com 4 cabecas.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_num_heads=4",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_temporal_sigmoid",
        "description": "Troca softmax temporal por gates sigmoid independentes nos timesteps.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_score_activation=sigmoid",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_luong_dot",
        "description": "Troca a atencao aditiva por Luong dot attention.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_score_type=dot",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_luong_general",
        "description": "Troca a atencao aditiva por Luong general attention.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_score_type=general",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_luong_local_lag24",
        "description": "Usa Luong general attention com janela local formal centrada no lag24 alinhado ao horizonte.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_score_type=general",
            "model.attention_local_center=seasonal_lag",
            "model.attention_local_window=3",
            "model.attention_seasonal_lag=24",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_luong_dot_local_lag24",
        "description": "Usa Luong dot attention com janela local formal centrada no lag24 alinhado ao horizonte.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_score_type=dot",
            "model.attention_local_center=seasonal_lag",
            "model.attention_local_window=3",
            "model.attention_seasonal_lag=24",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_lag_groups",
        "description": "Troca atencao timestep-a-timestep por atencao em grupos de lags.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_query_horizon_exog",
        "description": "Condiciona explicitamente a query da atencao por horizonte e covariaveis futuras horarias.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_recency",
        "description": "Combina gate sigmoid de features com prior suave de recencia na atencao temporal.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_bias_mode=recency",
            "model.attention_recency_strength=0.5",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_lag24_soft",
        "description": "Combina gate sigmoid de features com prior lag24 suave na atencao temporal.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.attention_bias_mode=seasonal_lag",
            "model.attention_seasonal_lag=24",
            "model.attention_seasonal_strength=0.25",
            "model.attention_seasonal_width=4.0",
        ],
    },
    {
        "name": "persistence_input_attention_sigmoid_lag_ensemble_residual",
        "description": "Aprende residuo sobre baseline causal explicito: media de persistencia, lag24 e lag48.",
        "overrides": [
            *PERSISTENCE_INPUT_ATTENTION_SIGMOID,
            "model.residual_baseline_mode=lag_ensemble",
            "model.residual_baseline_lags=[24,48]",
        ],
    },
    {
        "name": "persistence_darnn_faithful_dual_stage",
        "description": "Usa input attention fiel ao DA-RNN e a atencao temporal aditiva do seq2seq.",
        "overrides": [
            *PERSISTENCE_BASE,
            "model.use_input_attention_encoder=true",
            "model.input_attention_mode=darnn",
            "model.input_attention_hidden_dim=96",
            "model.input_attention_use_softmax=true",
            "model.encoder_seq_len=48",
            "model.attention_score_type=additive",
        ],
    },
    {
        "name": "persistence_no_input_feeding",
        "description": "Remove input-feeding do vetor atencional anterior no decoder.",
        "overrides": [
            *PERSISTENCE_BASE,
            "model.use_input_feeding=false",
        ],
    },
    {
        "name": "persistence_decoder_exog_gate_sigmoid",
        "description": "Aplica gate sigmoid independente nas covariaveis futuras conhecidas do decoder.",
        "overrides": [
            *PERSISTENCE_BASE,
            "model.use_decoder_exog_gate=true",
            "model.decoder_exog_gate_use_softmax=false",
            "model.decoder_exog_gate_hidden_dim=64",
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
            attention = _attention_analysis(artifact_dir)

            row = {
                "name": run_name,
                "description": spec["description"],
                "run_id": run_id,
                "dataset_path": dataset_path,
                "seed": int(cfg.seed),
                "train_window_stride": int(cfg.dataset.train_window_stride),
                "decoder_strategy": str(cfg.model.decoder_strategy),
                "residual_learning": bool(cfg.model.residual_learning),
                "residual_baseline_mode": str(cfg.model.residual_baseline_mode),
                "residual_baseline_lags": list(cfg.model.get("residual_baseline_lags", [])),
                "horizon_embedding_dim": int(cfg.model.horizon_embedding_dim),
                "use_input_attention_encoder": bool(cfg.model.use_input_attention_encoder),
                "input_attention_mode": str(cfg.model.input_attention_mode),
                "input_attention_use_softmax": bool(cfg.model.input_attention_use_softmax),
                "use_input_feeding": bool(cfg.model.use_input_feeding),
                "use_decoder_exog_gate": bool(cfg.model.use_decoder_exog_gate),
                "decoder_exog_gate_use_softmax": bool(cfg.model.decoder_exog_gate_use_softmax),
                "attention_conditioning": str(cfg.model.attention_conditioning),
                "attention_bias_mode": str(cfg.model.attention_bias_mode),
                "attention_recency_strength": float(cfg.model.attention_recency_strength),
                "attention_seasonal_lag": int(cfg.model.attention_seasonal_lag),
                "attention_seasonal_strength": float(cfg.model.attention_seasonal_strength),
                "attention_seasonal_width": float(cfg.model.attention_seasonal_width),
                "attention_num_heads": int(cfg.model.attention_num_heads),
                "attention_score_type": str(cfg.model.attention_score_type),
                "attention_score_activation": str(cfg.model.attention_score_activation),
                "attention_temperature": float(cfg.model.attention_temperature),
                "attention_group_mode": str(cfg.model.attention_group_mode),
                "attention_local_window": int(cfg.model.attention_local_window),
                "attention_local_center": str(cfg.model.attention_local_center),
                "attention_query_use_horizon": bool(cfg.model.attention_query_use_horizon),
                "attention_query_use_decoder_exog": bool(cfg.model.attention_query_use_decoder_exog),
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
                        "std_ratio": row.get("std_ratio"),
                        "attn_entropy": row.get("diag_attention_entropy_norm"),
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
        df.to_csv(OUTPUT_DIR / "seq2seq_attention_alignment_ablation_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_attention_alignment_ablation_summary.json", rows)

    if not ran_any:
        raise SystemExit("No variants selected for execution.")
    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_attention_alignment_ablation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
