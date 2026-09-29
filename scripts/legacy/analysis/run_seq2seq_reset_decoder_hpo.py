from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.legacy.analysis.run_sapo_final_pre_delivery_suite as final_suite  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_reset_decoder_hpo_20260510"
EXPERIMENT_NAME = "Seq2Seq_Reset_Decoder_HPO_2026_05_10"
HPO_TRIALS = int(os.environ.get("RESET_DECODER_HPO_TRIALS", "20") or 20)
HPO_MAX_EPOCHS = int(os.environ.get("RESET_DECODER_HPO_MAX_EPOCHS", "14") or 14)
FINAL_MAX_EPOCHS = int(os.environ.get("RESET_DECODER_HPO_FINAL_MAX_EPOCHS", "54") or 54)
CV_N_SPLITS = int(os.environ.get("RESET_DECODER_HPO_CV_SPLITS", "1") or 1)

RESET_STACK = [
    *final_suite.SEQ2SEQ_STACK,
    "model.decoder_exog_allowlist_prefixes=[sin_,cos_]",
    "model.decoder_exog_allowlist_exact=[PM10_proxy_exante,PM10_trend_exante]",
    "model.aux_event.loss_weight=0.0",
    "model.reset_decoder_state_each_step=true",
    "model.loss_config.type=huber",
    "model.loss_config.huber_delta=1.0",
    "training.monitor_metric_hpo=val/mae",
    "training.monitor_mode_hpo=min",
    "training.monitor_metric_final=val/mae",
    "training.monitor_mode_final=min",
]

SEARCH_SPACE: dict[str, str] = {
    "model.lr": "choice(0.0025,0.0035,0.005,0.007,0.010)",
    "model.weight_decay": "choice(0,0.0000001,0.0000005,0.000001,0.000005,0.00001,0.00005)",
    "model.dropout": "choice(0.05,0.10,0.15,0.20,0.25,0.30)",
    "model.hidden_dim_encoder": "choice(96,128,160,192,256)",
    "model.hidden_dim_decoder": "choice(64,96,128,160)",
    "model.num_layers": "choice(1,2)",
    "model.input_attention_hidden_dim": "choice(64,96,128,160)",
    "model.horizon_embedding_dim": "choice(0,8,16,24,32)",
    "model.attention_num_heads": "choice(1,2,4)",
    "model.attention_query_use_horizon": "choice(0,1)",
    "model.attention_query_use_decoder_exog": "choice(0,1)",
    "model.loss_config.type": "choice(huber,weighted_l1)",
    "model.loss_config.huber_delta": "choice(0.5,0.75,1.0,1.5,2.0)",
    "model.loss_config.moderate_weight": "choice(1.0,1.05,1.10,1.15,1.20)",
    "model.loss_config.high_weight": "choice(1.0,1.10,1.20,1.35,1.50)",
    "model.loss_config.high_underestimate_factor": "choice(1.0,1.10,1.25,1.50)",
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def _load_existing_summary() -> list[dict[str, Any]]:
    path = OUTPUT_DIR / "seq2seq_reset_decoder_hpo_summary.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return payload if isinstance(payload, list) else []


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_suite.OUTPUT_DIR = OUTPUT_DIR
    final_suite.EXPERIMENT_NAME = EXPERIMENT_NAME
    final_suite.CV_HPO_DL_TRIALS = HPO_TRIALS
    final_suite.CV_HPO_MAX_EPOCHS = HPO_MAX_EPOCHS
    final_suite.CV_N_SPLITS = CV_N_SPLITS
    final_suite.CV_VAL_SIZE_RATIO = 0.15
    final_suite.CV_MIN_TRAIN_SIZE_RATIO = 0.5

    force = os.environ.get("FORCE_RESET_DECODER_HPO", "0") == "1"
    rows = [] if force else _load_existing_summary()
    if rows and not force:
        print("Existing HPO summary found; set FORCE_RESET_DECODER_HPO=1 to rerun.", flush=True)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
        return

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    datasets = final_suite._prepare_datasets()
    dataset_path, dataset_summary = datasets["clean_pm10_decoder_proxy"]
    _write_json(OUTPUT_DIR / "dataset_summary.json", dataset_summary)

    cfg = final_suite._compose_cfg(
        "reset_decoder_hpo_mae",
        "seq2seq_attention",
        seed=42,
        final_max_epochs=FINAL_MAX_EPOCHS,
        dataset_variant=str(dataset_summary["dataset_variant"]),
        extra_overrides=RESET_STACK,
    )
    cfg = final_suite._with_cv_hpo(
        cfg,
        "reset_decoder_hpo_mae",
        SEARCH_SPACE,
        HPO_TRIALS,
        HPO_MAX_EPOCHS,
    )
    OmegaConf.set_struct(cfg, False)
    cfg.optimization.min_completed_trials = min(max(6, HPO_TRIALS // 3), HPO_TRIALS)
    OmegaConf.set_struct(cfg, True)

    with mlflow.start_run(run_name="reset_decoder_hpo_mae") as run:
        mlflow.set_tags(
            {
                "suite": "seq2seq_reset_decoder_hpo",
                "feature_contract": dataset_summary["dataset_variant"],
                "model_family": "seq2seq_attention",
                "validation": f"ratio_cv_{CV_N_SPLITS}",
            }
        )
        best_params = final_suite.run_optuna_study(cfg, dataset_path, run.info.run_id)
        metrics = final_suite.run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=best_params,
            parent_run_id=run.info.run_id,
        )
        artifact_dir = final_suite._copy_or_download_outputs(
            client,
            run.info.run_id,
            "reset_decoder_hpo_mae",
        )
        row = {
            "name": "reset_decoder_hpo_mae",
            "kind": "hpo",
            "model": "seq2seq_attention",
            "run_id": run.info.run_id,
            "hpo_trials": HPO_TRIALS,
            "hpo_max_epochs": HPO_MAX_EPOCHS,
            "cv_n_splits": CV_N_SPLITS,
            "final_max_epochs": FINAL_MAX_EPOCHS,
            "best_params": best_params,
            "best_params_json": json.dumps(best_params, sort_keys=True, default=float),
            "best_checkpoint_epoch": final_suite._best_checkpoint_epoch(
                run.info.run_id,
                experiment_name=EXPERIMENT_NAME,
            ),
            **dataset_summary,
            **final_suite._compact_metrics(metrics),
            **final_suite._analyze_test_outputs(artifact_dir),
            **final_suite._amplitude_analysis(artifact_dir),
            **final_suite._target_truth_analysis(dataset_path, artifact_dir),
            **final_suite._dataset_quality_summary(dataset_path),
            **final_suite._prediction_metric_block(artifact_dir, "test"),
        }

    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "seq2seq_reset_decoder_hpo_summary.csv", index=False)
    _write_json(OUTPUT_DIR / "seq2seq_reset_decoder_hpo_summary.json", rows)
    print(
        df[
            [
                "name",
                "test/overall_mae",
                "peak35_mae_recomputed",
                "peak35_mbe_recomputed",
                "test/horizon_1_mae",
                "test/horizon_24_mae",
                "pred_p99",
                "best_params_json",
                "run_id",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
