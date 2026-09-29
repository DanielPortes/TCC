from __future__ import annotations

import json
import os
import shutil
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

from scripts.legacy.analysis.run_sapo_clean_pm10_hpo_all_models import (  # noqa: E402
    CONFIG_NAME,
    CONFIGS_DIR,
    PM10_DECODER_EXACT,
    SEQ2SEQ_STACK,
    _prepare_clean_pm10_dataset,
)
from scripts.legacy.analysis.run_seq2seq_amplitude_behavior_ablation import (  # noqa: E402
    _load_predictions,
    _metric_block,
)
from scripts.run_quick_experiment import prepare_dataset_simple  # noqa: E402
from src.training.trainer import run_final_model_training, run_optuna_study  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_weighted_l1_final_ablation_20260509"
EXPERIMENT_NAME = "Seq2Seq_Weighted_L1_Final_Ablation_2026_05_09"

FINAL_MAX_EPOCHS = int(os.environ.get("FINAL_MAX_EPOCHS", "48") or 48)
REFINED_HPO_TRIALS = int(os.environ.get("REFINED_HPO_TRIALS", "14") or 14)
REFINED_HPO_MAX_EPOCHS = int(os.environ.get("REFINED_HPO_MAX_EPOCHS", "16") or 16)

BEST_WEIGHTED_L1_PARAMS: dict[str, Any] = {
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

BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "optimization.max_epochs=0",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    f"training.max_epochs_final={FINAL_MAX_EPOCHS}",
    "training.patience_final=10",
    "training.patience_hpo=5",
    "training.n_splits_validation=1",
    "training.cv_val_size_ratio=0.15",
    "training.hpo_fold_specific_imputation=false",
    "training.accumulate_grad_batches=1",
    "training.dataset_device=auto",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_learning_curves=false",
    "training.log_test_artifacts=true",
    "training.log_test_artifacts_max_rows=2000000",
    "training.monitor_metric_hpo=val/mae",
    "training.monitor_mode_hpo=min",
    "training.monitor_metric_final=val/mae",
    "training.monitor_mode_final=min",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=3",
    "training.compile_for_hpo=false",
    "dataset.train_window_stride=4",
    "dataset.eval_window_stride=1",
    "model.compile_model=false",
    "data_source.disable_cache=false",
    "ignore_imputed_target_for_loss=true",
    "ignore_imputed_target_for_metrics=true",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

WEIGHTED_L1_CONTRACT = [
    *SEQ2SEQ_STACK,
    "model.decoder_exog_allowlist_prefixes=[sin_,cos_]",
    "model.decoder_exog_allowlist_exact=[PM10_proxy_exante,PM10_trend_exante]",
    "model.aux_event.loss_weight=0.0",
    "model.loss_config.type=weighted_l1",
    "model.loss_config.moderate_pollution_threshold=15.0",
    "model.loss_config.high_pollution_threshold=35.0",
]

REFINED_SEARCH_SPACE: dict[str, str] = {
    "model.lr": "choice(0.0035,0.0045,0.005,0.006)",
    "model.weight_decay": "choice(0,0.000001,0.000005)",
    "model.dropout": "choice(0.10,0.15,0.20)",
    "model.hidden_dim_encoder": "choice(96,128)",
    "model.hidden_dim_decoder": "choice(96,128)",
    "model.num_layers": "choice(1,2)",
    "model.input_attention_hidden_dim": "choice(96,128)",
    "model.horizon_embedding_dim": "choice(8,16)",
    "model.loss_config.moderate_weight": "choice(1.00,1.05,1.10)",
    "model.loss_config.high_weight": "choice(1.10,1.20,1.30)",
    "model.loss_config.high_underestimate_factor": "choice(1.15,1.25,1.35)",
}

FIXED_VARIANTS: list[dict[str, Any]] = [
    {
        "name": "seed_7",
        "description": "Mesmo melhor weighted_l1_hpo_mae, mudando apenas seed para testar robustez.",
        "overrides": ["seed=7"],
    },
    {
        "name": "seed_21",
        "description": "Mesmo melhor weighted_l1_hpo_mae, mudando apenas seed para testar robustez.",
        "overrides": ["seed=21"],
    },
    {
        "name": "seed_123",
        "description": "Mesmo melhor weighted_l1_hpo_mae, mudando apenas seed para testar robustez.",
        "overrides": ["seed=123"],
    },
    {
        "name": "lag24_only",
        "description": "Mantem residual semi-direct, mas usa apenas lag24 no baseline residual.",
        "overrides": ["model.residual_baseline_lags=[24]"],
    },
    {
        "name": "lag48_only",
        "description": "Mantem residual semi-direct, mas usa apenas lag48 no baseline residual.",
        "overrides": ["model.residual_baseline_lags=[48]"],
    },
    {
        "name": "lag1_24_48",
        "description": "Adiciona lag1 ao baseline residual junto de lag24/lag48.",
        "overrides": ["model.residual_baseline_lags=[1,24,48]"],
    },
    {
        "name": "lag24_48_observed_mask",
        "description": "Usa lag24/lag48 apenas quando o alvo do encoder foi observado; senão cai para persistencia.",
        "overrides": ["model.residual_baseline_use_observed_mask=true"],
    },
]

HPO_VARIANTS: list[dict[str, Any]] = [
    {
        "name": "weighted_l1_refined_hpo_mae",
        "description": "HPO refinado em torno do melhor weighted_l1_hpo_mae, monitorando val/mae.",
        "overrides": [],
    }
]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def _compose_cfg(run_name: str, overrides: list[str], *, hpo: bool = False):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=[*BASE_OVERRIDES, *WEIGHTED_L1_CONTRACT, *overrides])

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = run_name
    cfg.model.decoder_exog_allowlist_exact = list(PM10_DECODER_EXACT)
    cfg.model.decoder_exog_allowlist_prefixes = ["sin_", "cos_"]
    if hpo:
        cfg.optimization.n_trials = REFINED_HPO_TRIALS
        cfg.optimization.max_epochs = REFINED_HPO_MAX_EPOCHS
        cfg.optimization.min_completed_trials = min(6, REFINED_HPO_TRIALS)
        cfg.optimization.study_name_suffix = run_name
        cfg.hydra = {"sweeper": {"params": REFINED_SEARCH_SPACE}}
    OmegaConf.set_struct(cfg, True)
    return cfg


def _prepare_dataset() -> tuple[str, dict[str, Any]]:
    cfg = _compose_cfg("weighted_l1_final_ablation_dataset_base", [])
    base_dataset_path = str(prepare_dataset_simple(cfg))
    return _prepare_clean_pm10_dataset(base_dataset_path)


def _download_outputs(client: MlflowClient, run_id: str, run_name: str, artifact_path: str) -> Path:
    dst_dir = OUTPUT_DIR / "artifacts" / run_name / artifact_path
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    return Path(client.download_artifacts(run_id, artifact_path, str(dst_dir)))


def _best_checkpoint_epoch(run_id: str) -> int | None:
    ckpt_path = PROJECT_ROOT / "runtime" / "training" / EXPERIMENT_NAME / run_id / "checkpoints" / "best_model.ckpt"
    if not ckpt_path.exists():
        return None
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch")
    return int(epoch) if epoch is not None else None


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


def _reference_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    summary_paths = [
        PROJECT_ROOT
        / "runtime"
        / "reports"
        / "seq2seq_weighted_l1_hpo_20260509"
        / "seq2seq_weighted_l1_hpo_summary.csv",
        PROJECT_ROOT
        / "runtime"
        / "reports"
        / "seq2seq_amplitude_behavior_ablation_20260509"
        / "seq2seq_amplitude_behavior_ablation_summary.csv",
    ]
    wanted = {
        "weighted_l1_hpo_mae",
        "weighted_l1_tiny",
        "weighted_l1_medium",
        "weighted_l1_light",
        "lstm_direct_clean_pm10_hpo",
        "xgboost_clean_pm10_hpo",
        "reference_seq2seq_attention_hpo_mae",
    }
    for path in summary_paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        keep = df[df["name"].isin(wanted)].copy()
        keep["kind"] = keep.get("kind", "reference")
        rows.extend(keep.to_dict("records"))
    by_name = {str(row["name"]): row for row in rows if str(row.get("name", "")).strip()}
    return list(by_name.values())


def _row_from_run(
    *,
    client: MlflowClient,
    run_id: str,
    run_name: str,
    kind: str,
    description: str,
    dataset_path: str,
    dataset_summary: dict[str, Any],
    best_params: dict[str, Any],
    metrics: dict[str, Any],
    cfg,
) -> dict[str, Any]:
    test_dir = _download_outputs(client, run_id, run_name, "test_outputs")
    window, timeline = _load_predictions(test_dir)
    return {
        "name": run_name,
        "kind": kind,
        "description": description,
        "run_id": run_id,
        "dataset_path": dataset_path,
        "seed": int(cfg.seed),
        "monitor_metric_final": str(cfg.training.monitor_metric_final),
        "residual_baseline_lags": list(cfg.model.get("residual_baseline_lags", [])),
        "residual_baseline_use_observed_mask": bool(cfg.model.get("residual_baseline_use_observed_mask", False)),
        "best_checkpoint_epoch": _best_checkpoint_epoch(run_id),
        "best_params": best_params,
        "best_params_json": json.dumps(best_params, sort_keys=True, default=float),
        **dataset_summary,
        **metrics,
        **_metric_block(window, timeline),
    }


def _run_fixed_variant(
    *,
    client: MlflowClient,
    spec: dict[str, Any],
    dataset_path: str,
    dataset_summary: dict[str, Any],
) -> dict[str, Any]:
    run_name = f"weighted_l1_{spec['name']}"
    cfg = _compose_cfg(run_name, list(spec.get("overrides", [])))
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        mlflow.set_tag("feature_contract", "clean_pm10_decoder_proxy")
        mlflow.set_tag("ablation_goal", "weighted_l1_final_fixed")
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=BEST_WEIGHTED_L1_PARAMS,
            parent_run_id=run_id,
        )
    return _row_from_run(
        client=client,
        run_id=run_id,
        run_name=run_name,
        kind="fixed_ablation",
        description=str(spec["description"]),
        dataset_path=dataset_path,
        dataset_summary=dataset_summary,
        best_params=BEST_WEIGHTED_L1_PARAMS,
        metrics=metrics,
        cfg=cfg,
    )


def _run_hpo_variant(
    *,
    client: MlflowClient,
    spec: dict[str, Any],
    dataset_path: str,
    dataset_summary: dict[str, Any],
) -> dict[str, Any]:
    run_name = str(spec["name"])
    cfg = _compose_cfg(run_name, list(spec.get("overrides", [])), hpo=True)
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        mlflow.set_tag("feature_contract", "clean_pm10_decoder_proxy")
        mlflow.set_tag("ablation_goal", "weighted_l1_refined_hpo")
        best_params = run_optuna_study(cfg, dataset_path, run_id)
        metrics = run_final_model_training(
            cfg=cfg,
            dataset_path=dataset_path,
            best_params=best_params,
            parent_run_id=run_id,
        )
    row = _row_from_run(
        client=client,
        run_id=run_id,
        run_name=run_name,
        kind="refined_hpo",
        description=str(spec["description"]),
        dataset_path=dataset_path,
        dataset_summary=dataset_summary,
        best_params=best_params,
        metrics=metrics,
        cfg=cfg,
    )
    row["hpo_trials"] = REFINED_HPO_TRIALS
    row["hpo_max_epochs"] = REFINED_HPO_MAX_EPOCHS
    return row


def _prediction_paths() -> dict[str, Path]:
    return {
        "weighted_l1_hpo_mae": PROJECT_ROOT
        / "runtime"
        / "reports"
        / "seq2seq_weighted_l1_hpo_20260509"
        / "artifacts"
        / "weighted_l1_hpo_mae"
        / "test_outputs"
        / "test_outputs",
        "weighted_l1_tiny": PROJECT_ROOT
        / "runtime"
        / "reports"
        / "seq2seq_amplitude_behavior_ablation_20260509"
        / "artifacts"
        / "weighted_l1_tiny"
        / "test"
        / "test_outputs",
        "weighted_l1_medium": PROJECT_ROOT
        / "runtime"
        / "reports"
        / "seq2seq_amplitude_behavior_ablation_20260509"
        / "artifacts"
        / "weighted_l1_medium"
        / "test"
        / "test_outputs",
        "weighted_l1_light": PROJECT_ROOT
        / "runtime"
        / "reports"
        / "seq2seq_amplitude_behavior_ablation_20260509"
        / "artifacts"
        / "weighted_l1_light"
        / "test"
        / "test_outputs",
    }


def _blend_rows() -> list[dict[str, Any]]:
    paths = {name: path for name, path in _prediction_paths().items() if path.exists()}
    if "weighted_l1_hpo_mae" not in paths:
        return []

    loaded: dict[str, tuple[pd.DataFrame, pd.DataFrame | None]] = {
        name: _load_predictions(path) for name, path in paths.items()
    }

    blend_specs = [
        ("blend_hpo80_tiny20", {"weighted_l1_hpo_mae": 0.80, "weighted_l1_tiny": 0.20}),
        ("blend_hpo70_tiny30", {"weighted_l1_hpo_mae": 0.70, "weighted_l1_tiny": 0.30}),
        ("blend_hpo70_medium30", {"weighted_l1_hpo_mae": 0.70, "weighted_l1_medium": 0.30}),
        ("blend_hpo80_light20", {"weighted_l1_hpo_mae": 0.80, "weighted_l1_light": 0.20}),
    ]

    rows: list[dict[str, Any]] = []
    window_keys = ["sample_idx", "horizon_step", "datetime", "station"]
    timeline_keys = ["datetime", "station"]

    for name, weights in blend_specs:
        if any(model_name not in loaded for model_name in weights):
            continue
        base_window = loaded["weighted_l1_hpo_mae"][0][window_keys + ["y_true"]].copy()
        pred = np.zeros(len(base_window), dtype=float)
        ok = True
        for model_name, weight in weights.items():
            window = loaded[model_name][0][window_keys + ["y_pred"]].copy()
            merged = base_window[window_keys].merge(window, on=window_keys, how="left", validate="one_to_one")
            if merged["y_pred"].isna().any():
                ok = False
                break
            pred += float(weight) * merged["y_pred"].to_numpy(dtype=float)
        if not ok:
            continue
        blended_window = base_window.copy()
        blended_window["y_pred"] = pred

        blended_timeline = None
        hpo_timeline = loaded["weighted_l1_hpo_mae"][1]
        if hpo_timeline is not None:
            base_timeline = hpo_timeline[timeline_keys + ["y_true"]].copy()
            pred_t = np.zeros(len(base_timeline), dtype=float)
            ok_t = True
            for model_name, weight in weights.items():
                timeline = loaded[model_name][1]
                if timeline is None:
                    ok_t = False
                    break
                timeline_pred = timeline[timeline_keys + ["y_pred"]].copy()
                merged_t = base_timeline[timeline_keys].merge(
                    timeline_pred,
                    on=timeline_keys,
                    how="left",
                    validate="one_to_one",
                )
                if merged_t["y_pred"].isna().any():
                    ok_t = False
                    break
                pred_t += float(weight) * merged_t["y_pred"].to_numpy(dtype=float)
            if ok_t:
                blended_timeline = base_timeline.copy()
                blended_timeline["y_pred"] = pred_t

        rows.append(
            {
                "name": name,
                "kind": "prediction_blend",
                "description": json.dumps(weights, sort_keys=True),
                "run_id": "",
                "best_params_json": "",
                **_metric_block(blended_window, blended_timeline),
            }
        )

    return rows


def _save_summary(rows_by_name: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = list(rows_by_name.values())
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "seq2seq_weighted_l1_final_ablation_summary.csv", index=False)
    _write_json(OUTPUT_DIR / "seq2seq_weighted_l1_final_ablation_summary.json", rows)
    return df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_names = {
        item.strip()
        for item in os.environ.get("FINAL_ABLATION_NAMES", "").split(",")
        if item.strip()
    }
    force = os.environ.get("FORCE_FINAL_ABLATION", "0") == "1"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    dataset_path, dataset_summary = _prepare_dataset()
    _write_json(OUTPUT_DIR / "dataset_summary.json", dataset_summary)
    print(json.dumps(dataset_summary, indent=2, default=float), flush=True)

    rows_by_name = _load_existing_rows()
    for row in _reference_rows():
        name = str(row.get("name", "")).strip()
        if name:
            rows_by_name[name] = row

    for row in _blend_rows():
        rows_by_name[row["name"]] = row

    for spec in FIXED_VARIANTS:
        run_name = f"weighted_l1_{spec['name']}"
        if selected_names and run_name not in selected_names and spec["name"] not in selected_names:
            continue
        if not force and run_name in rows_by_name:
            print(f"Skipping existing {run_name}", flush=True)
            continue
        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        row = _run_fixed_variant(
            client=client,
            spec=spec,
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
        )
        rows_by_name[run_name] = row
        _write_json(OUTPUT_DIR / run_name / "summary.json", row)
        print(
            json.dumps(
                {
                    "name": row["name"],
                    "run_id": row["run_id"],
                    "mae": row.get("test/overall_mae"),
                    "rmse": row.get("test/overall_rmse"),
                    "r2": row.get("test/overall_r2"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                    "peak35_mbe": row.get("peak35_mbe_recomputed"),
                    "std_ratio": row.get("std_ratio"),
                    "pred_p99": row.get("pred_p99"),
                    "true_p99": row.get("true_p99"),
                },
                indent=2,
                default=float,
            ),
            flush=True,
        )
        _save_summary(rows_by_name)

    for spec in HPO_VARIANTS:
        run_name = str(spec["name"])
        if selected_names and run_name not in selected_names:
            continue
        if not force and run_name in rows_by_name:
            print(f"Skipping existing {run_name}", flush=True)
            continue
        print(f"\n=== {run_name} ===", flush=True)
        print(spec["description"], flush=True)
        row = _run_hpo_variant(
            client=client,
            spec=spec,
            dataset_path=dataset_path,
            dataset_summary=dataset_summary,
        )
        rows_by_name[run_name] = row
        _write_json(OUTPUT_DIR / run_name / "summary.json", row)
        _write_json(OUTPUT_DIR / run_name / "best_params.json", row.get("best_params", {}))
        print(
            json.dumps(
                {
                    "name": row["name"],
                    "run_id": row["run_id"],
                    "mae": row.get("test/overall_mae"),
                    "rmse": row.get("test/overall_rmse"),
                    "r2": row.get("test/overall_r2"),
                    "peak35_mae": row.get("peak35_mae_recomputed"),
                    "peak35_mbe": row.get("peak35_mbe_recomputed"),
                    "std_ratio": row.get("std_ratio"),
                    "pred_p99": row.get("pred_p99"),
                    "true_p99": row.get("true_p99"),
                    "best_params": row.get("best_params"),
                },
                indent=2,
                default=float,
            ),
            flush=True,
        )
        _save_summary(rows_by_name)

    df = _save_summary(rows_by_name)
    columns = [
        "name",
        "kind",
        "test/overall_mae",
        "test/overall_rmse",
        "test/overall_r2",
        "peak35_mae_recomputed",
        "peak35_mbe_recomputed",
        "std_ratio",
        "timeline_diff_std_ratio",
        "pred_p99",
        "true_p99",
        "test/horizon_1_mae",
        "test/horizon_24_mae",
        "run_id",
    ]
    existing = [col for col in columns if col in df.columns]
    print("\nSaved summary:", OUTPUT_DIR / "seq2seq_weighted_l1_final_ablation_summary.csv", flush=True)
    print(df[existing].sort_values("test/overall_mae").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
