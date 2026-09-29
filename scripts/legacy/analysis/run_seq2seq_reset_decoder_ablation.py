from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.legacy.analysis.run_sapo_final_pre_delivery_suite as final_suite  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_reset_decoder_ablation_20260510"
EXPERIMENT_NAME = "Seq2Seq_Reset_Decoder_Ablation_2026_05_10"
FINAL_MAX_EPOCHS = int(os.environ.get("RESET_DECODER_FINAL_MAX_EPOCHS", "48") or 48)

BASE_SEQ2SEQ_STACK = [
    *final_suite.SEQ2SEQ_STACK,
    "model.decoder_exog_allowlist_prefixes=[sin_,cos_]",
    "model.decoder_exog_allowlist_exact=[PM10_proxy_exante,PM10_trend_exante]",
    "model.aux_event.loss_weight=0.0",
    "model.reset_decoder_state_each_step=true",
]

HUBER_HPO_PARAMS: dict[str, Any] = {
    "lr": 0.005,
    "weight_decay": 5e-6,
    "dropout": 0.2,
    "hidden_dim_encoder": 96,
    "hidden_dim_decoder": 96,
    "num_layers": 1,
    "input_attention_hidden_dim": 128,
    "horizon_embedding_dim": 8,
    "loss_huber_delta": 1.0,
}

WEIGHTED_L1_HPO_PARAMS: dict[str, Any] = {
    "lr": 0.005,
    "weight_decay": 0,
    "dropout": 0.15,
    "hidden_dim_encoder": 96,
    "hidden_dim_decoder": 96,
    "num_layers": 2,
    "input_attention_hidden_dim": 96,
    "horizon_embedding_dim": 8,
    "loss_moderate_weight": 1.05,
    "loss_high_weight": 1.20,
    "loss_high_underestimate_factor": 1.25,
}

WEIGHTED_L1_CV_PARAMS: dict[str, Any] = {
    "lr": 0.007,
    "weight_decay": 1e-6,
    "dropout": 0.3,
    "hidden_dim_encoder": 96,
    "hidden_dim_decoder": 96,
    "num_layers": 1,
    "input_attention_hidden_dim": 96,
    "horizon_embedding_dim": 24,
    "loss_moderate_weight": 1.20,
    "loss_high_weight": 1.10,
    "loss_high_underestimate_factor": 1.50,
}

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "reset_huber_hpo",
        "description": "HPO Huber anterior, mas com decoder semi-direto sem carryover entre horizontes.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    {
        "name": "reset_huber_query_exog",
        "description": "reset_huber_hpo com a consulta da atencao condicionada tambem por horizonte e exogenas futuras.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    {
        "name": "reset_weighted_l1_hpo",
        "description": "Weighted L1 HPO anterior com decoder resetado por horizonte.",
        "params": WEIGHTED_L1_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    {
        "name": "reset_weighted_l1_query_exog",
        "description": "Weighted L1 HPO com reset e consulta de atencao usando horizonte/exogenas.",
        "params": WEIGHTED_L1_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    {
        "name": "reset_weighted_l1_cv_query_exog",
        "description": "Params CV-HPO de weighted L1 com reset e consulta horizonte/exogenas.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def _load_existing_rows() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not OUTPUT_DIR.exists():
        return rows
    for path in OUTPUT_DIR.glob("*/summary.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        name = str(payload.get("name", "")).strip()
        if name:
            rows[name] = payload
    return rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_suite.OUTPUT_DIR = OUTPUT_DIR
    final_suite.EXPERIMENT_NAME = EXPERIMENT_NAME
    final_suite.FINAL_MAX_EPOCHS = FINAL_MAX_EPOCHS

    selected_names = {
        item.strip()
        for item in os.environ.get("RESET_DECODER_NAMES", "").split(",")
        if item.strip()
    }
    force = os.environ.get("FORCE_RESET_DECODER", "0") == "1"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    datasets = final_suite._prepare_datasets()
    dataset_path, dataset_summary = datasets["clean_pm10_decoder_proxy"]
    _write_json(OUTPUT_DIR / "dataset_summary.json", dataset_summary)

    rows_by_name = _load_existing_rows()
    for spec in VARIANTS:
        name = spec["name"]
        if selected_names and name not in selected_names:
            continue
        if not force and name in rows_by_name:
            print(f"Skipping existing {name}", flush=True)
            continue
        print(f"\n=== {name} ===", flush=True)
        print(spec["description"], flush=True)
        row = final_suite._run_dl_fixed(
            client=client,
            name=name,
            model_name="seq2seq_attention",
            best_params=spec["params"],
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
            seed=42,
            final_max_epochs=FINAL_MAX_EPOCHS,
            extra_overrides=list(spec["overrides"]),
        )
        row["description"] = spec["description"]
        rows_by_name[name] = row
        _write_json(OUTPUT_DIR / name / "summary.json", row)
        print(
            json.dumps(
                {
                    "name": row["name"],
                    "run_id": row["run_id"],
                    "mae": row.get("test/overall_mae"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                    "peak35_mbe": row.get("peak35_mbe_recomputed"),
                    "h1": row.get("test/horizon_1_mae"),
                    "h24": row.get("test/horizon_24_mae"),
                    "pred_p99": row.get("pred_p99"),
                },
                indent=2,
                default=float,
            ),
            flush=True,
        )

    rows = list(rows_by_name.values())
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(OUTPUT_DIR / "seq2seq_reset_decoder_ablation_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_reset_decoder_ablation_summary.json", rows)
        display_cols = [
            "name",
            "test/overall_mae",
            "peak35_mae_recomputed",
            "peak35_mbe_recomputed",
            "test/horizon_1_mae",
            "test/horizon_24_mae",
            "pred_p99",
            "run_id",
        ]
        print(
            df[[col for col in display_cols if col in df.columns]]
            .sort_values("test/overall_mae")
            .to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
