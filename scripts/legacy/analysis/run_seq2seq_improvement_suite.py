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

from scripts.run_quick_experiment import prepare_dataset_simple
from src.training.trainer import run_final_model_training

CONFIGS_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_improvement_suite_2026_04_21"
EXPERIMENT_NAME = "Seq2Seq_Improvement_Suite_2026_04_21"
CONFIG_NAME = "thesis_pm25_cascata_48x24_comparable"

BASE_OVERRIDES = [
    "model=seq2seq_attention",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "training.batch_size_train=2048",
    "training.batch_size_val=4096",
    "training.batch_size_test=4096",
    "training.max_epochs_final=24",
    "training.patience_final=6",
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
    "data_source.disable_cache=false",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "control_simple",
        "description": "Seq2seq simples atual, com decoder future allowlist e stride 1.",
        "overrides": [],
    },
    {
        "name": "stride4_simple",
        "description": "Mesmo modelo simples, mas reduzindo redundancia com train_window_stride=4.",
        "overrides": [
            "dataset.train_window_stride=4",
        ],
    },
    {
        "name": "stride4_simple_budget_matched",
        "description": "Stride=4 com orcamento de treino compensado para manter numero de updates parecido.",
        "overrides": [
            "dataset.train_window_stride=4",
            "training.max_epochs_final=96",
            "training.patience_final=24",
        ],
    },
    {
        "name": "full_future_simple",
        "description": "Mesmo modelo simples, mas liberando todo known_future causal no decoder.",
        "overrides": [],
        "use_full_decoder_exog": True,
    },
    {
        "name": "stride4_full_future_budget_matched",
        "description": "Combina stride=4 com decoder de future exogs completo e treino budget-matched.",
        "overrides": [
            "dataset.train_window_stride=4",
            "training.max_epochs_final=96",
            "training.patience_final=24",
        ],
        "use_full_decoder_exog": True,
    },
    {
        "name": "stride4_full_future_prev_state_budget_matched",
        "description": "Mesmo melhor input regime, mas mudando atencao para previous_state.",
        "overrides": [
            "dataset.train_window_stride=4",
            "model.attention_conditioning=previous_state",
            "training.max_epochs_final=96",
            "training.patience_final=24",
        ],
        "use_full_decoder_exog": True,
    },
]


def _compose_cfg(overrides: list[str], variant_name: str, use_full_decoder_exog: bool = False):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=[*BASE_OVERRIDES, *overrides])

    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = variant_name
    if use_full_decoder_exog:
        cfg.model.decoder_exog_allowlist_prefixes = None
        cfg.model.decoder_exog_allowlist_exact = None
    OmegaConf.set_struct(cfg, True)
    return cfg


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (float, np.floating, int, np.integer)):
        return float(value)
    return float(value)


def _mean_or_none(series: pd.Series) -> float | None:
    if series.empty:
        return None
    return float(series.mean())


def _mae_or_none(errors: pd.Series) -> float | None:
    if errors.empty:
        return None
    return float(errors.abs().mean())


def _analyze_test_outputs(test_outputs_dir: Path) -> dict[str, Any]:
    window_level_path = test_outputs_dir / "test_predictions_window_level.csv"
    if not window_level_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {window_level_path}")

    candidate_per_horizon = sorted(test_outputs_dir.glob("per_horizon_metrics*.csv"))
    if not candidate_per_horizon:
        raise FileNotFoundError(f"Missing per-horizon file under: {test_outputs_dir}")
    per_horizon_path = next(
        (path for path in candidate_per_horizon if "cascata" in path.stem.lower()),
        candidate_per_horizon[0],
    )

    df = pd.read_csv(window_level_path)
    df["error"] = df["y_pred"] - df["y_true"]
    df["abs_error"] = df["error"].abs()

    per_horizon = pd.read_csv(per_horizon_path)
    horizon_lookup = {
        int(row["horizon_step"]): row
        for _, row in per_horizon.iterrows()
    }

    low_mask = df["y_true"] <= 15.0
    moderate_mask = (df["y_true"] > 15.0) & (df["y_true"] <= 35.0)
    peak35_mask = df["y_true"] > 35.0
    peak50_mask = df["y_true"] > 50.0

    analysis = {
        "rows": int(len(df)),
        "unique_datetimes": int(df["datetime"].nunique()) if "datetime" in df.columns else None,
        "overall_pred_mean": _mean_or_none(df["y_pred"]),
        "overall_true_mean": _mean_or_none(df["y_true"]),
        "overall_mbe_recomputed": _mean_or_none(df["error"]),
        "low_rate": float(low_mask.mean()),
        "moderate_rate": float(moderate_mask.mean()),
        "peak35_rate": float(peak35_mask.mean()),
        "peak50_rate": float(peak50_mask.mean()),
        "low_mae": _mae_or_none(df.loc[low_mask, "error"]),
        "low_mbe": _mean_or_none(df.loc[low_mask, "error"]),
        "moderate_mae": _mae_or_none(df.loc[moderate_mask, "error"]),
        "moderate_mbe": _mean_or_none(df.loc[moderate_mask, "error"]),
        "peak35_count": int(peak35_mask.sum()),
        "peak35_mae_recomputed": _mae_or_none(df.loc[peak35_mask, "error"]),
        "peak35_mbe_recomputed": _mean_or_none(df.loc[peak35_mask, "error"]),
        "peak35_true_mean": _mean_or_none(df.loc[peak35_mask, "y_true"]),
        "peak35_pred_mean": _mean_or_none(df.loc[peak35_mask, "y_pred"]),
        "peak35_underprediction_rate": _mean_or_none((df.loc[peak35_mask, "error"] < 0).astype(float)),
        "peak50_count": int(peak50_mask.sum()),
        "peak50_mae_recomputed": _mae_or_none(df.loc[peak50_mask, "error"]),
        "peak50_mbe_recomputed": _mean_or_none(df.loc[peak50_mask, "error"]),
        "peak50_true_mean": _mean_or_none(df.loc[peak50_mask, "y_true"]),
        "peak50_pred_mean": _mean_or_none(df.loc[peak50_mask, "y_pred"]),
        "peak50_underprediction_rate": _mean_or_none((df.loc[peak50_mask, "error"] < 0).astype(float)),
        "horizon_1_mae": _safe_float(horizon_lookup.get(1, {}).get("mae")) if 1 in horizon_lookup else None,
        "horizon_6_mae": _safe_float(horizon_lookup.get(6, {}).get("mae")) if 6 in horizon_lookup else None,
        "horizon_12_mae": _safe_float(horizon_lookup.get(12, {}).get("mae")) if 12 in horizon_lookup else None,
        "horizon_24_mae": _safe_float(horizon_lookup.get(24, {}).get("mae")) if 24 in horizon_lookup else None,
        "horizon_1_rmse": _safe_float(horizon_lookup.get(1, {}).get("rmse")) if 1 in horizon_lookup else None,
        "horizon_24_rmse": _safe_float(horizon_lookup.get(24, {}).get("rmse")) if 24 in horizon_lookup else None,
    }

    if analysis["horizon_1_mae"] and analysis["horizon_24_mae"]:
        analysis["horizon_last_over_h1"] = float(analysis["horizon_24_mae"] / analysis["horizon_1_mae"])
        analysis["horizon_24_minus_h1"] = float(analysis["horizon_24_mae"] - analysis["horizon_1_mae"])
    else:
        analysis["horizon_last_over_h1"] = None
        analysis["horizon_24_minus_h1"] = None

    return analysis


def _artifact_test_outputs_dir(client: MlflowClient, run_id: str, dst_dir: Path) -> Path:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    local_path = client.download_artifacts(run_id, "test_outputs", str(dst_dir))
    return Path(local_path)


def _artifact_cache_dir(output_dir: Path, run_name: str) -> Path:
    return output_dir / "artifacts" / run_name


def _prepare_dataset_for_cfg(cfg) -> str:
    dataset_path = Path(prepare_dataset_simple(cfg))
    selected_stations = sorted(str(st) for st in (cfg.data_source.get("estacoes") or []))
    if not selected_stations:
        return str(dataset_path)

    df = pd.read_parquet(dataset_path)
    if "Estacao" not in df.columns:
        return str(dataset_path)

    present_stations = sorted(str(st) for st in df["Estacao"].dropna().unique())
    if set(present_stations) == set(selected_stations):
        return str(dataset_path)

    filtered = df[df["Estacao"].astype(str).isin(selected_stations)].copy()
    if filtered.empty:
        raise ValueError(
            f"Dataset {dataset_path} does not contain requested stations {selected_stations}. "
            f"Present: {present_stations}"
        )

    station_tag = "_".join(st.lower().replace(" ", "_") for st in selected_stations)
    filtered_path = dataset_path.with_name(f"{dataset_path.stem}__stations_{station_tag}{dataset_path.suffix}")
    filtered.to_parquet(filtered_path, index=False)
    return str(filtered_path)


def _best_checkpoint_epoch(run_id: str, experiment_name: str = EXPERIMENT_NAME) -> int | None:
    ckpt_path = PROJECT_ROOT / "runtime" / "training" / experiment_name / run_id / "checkpoints" / "best_model.ckpt"
    if not ckpt_path.exists():
        return None
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch")
    if epoch is None:
        return None
    return int(epoch)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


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

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    rows_by_name = _load_existing_rows()
    ran_any = False

    for spec in VARIANTS:
        if selected_names and spec["name"] not in selected_names:
            continue
        ran_any = True

        cfg = _compose_cfg(
            overrides=spec["overrides"],
            variant_name=spec["name"],
            use_full_decoder_exog=bool(spec.get("use_full_decoder_exog", False)),
        )
        dataset_path = _prepare_dataset_for_cfg(cfg)

        print(f"\n=== {spec['name']} ===", flush=True)
        print(spec["description"], flush=True)
        print(f"dataset={dataset_path}", flush=True)

        with mlflow.start_run(run_name=spec["name"]) as run:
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
                dst_dir=OUTPUT_DIR / "artifacts" / spec["name"],
            )
            analysis = _analyze_test_outputs(test_outputs_dir)

            row = {
                "name": spec["name"],
                "description": spec["description"],
                "run_id": run_id,
                "dataset_path": dataset_path,
                "train_window_stride": int(cfg.dataset.train_window_stride),
                "decoder_exog_mode": str(cfg.model.decoder_exog_mode),
                "decoder_allowlist": "all_known_future"
                if spec.get("use_full_decoder_exog", False)
                else "restricted_allowlist",
                "attention_conditioning": str(cfg.model.attention_conditioning),
                "use_input_feeding": bool(cfg.model.use_input_feeding),
                "use_decoder_exog_gate": bool(cfg.model.use_decoder_exog_gate),
                "use_input_attention_encoder": bool(cfg.model.use_input_attention_encoder),
                "residual_learning": bool(cfg.model.residual_learning),
                "best_checkpoint_epoch": _best_checkpoint_epoch(run_id),
                **metrics,
                **analysis,
            }
            rows_by_name[spec["name"]] = row

            per_run_dir = OUTPUT_DIR / spec["name"]
            per_run_dir.mkdir(parents=True, exist_ok=True)
            _write_json(per_run_dir / "summary.json", row)
            print(
                json.dumps(
                    {
                        "name": spec["name"],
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
        df.to_csv(OUTPUT_DIR / "seq2seq_improvement_suite_summary.csv", index=False)
        _write_json(OUTPUT_DIR / "seq2seq_improvement_suite_summary.json", rows)

    if not ran_any:
        raise SystemExit("No variants selected for execution.")

    print(f"\nSaved summary to {OUTPUT_DIR / 'seq2seq_improvement_suite_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
