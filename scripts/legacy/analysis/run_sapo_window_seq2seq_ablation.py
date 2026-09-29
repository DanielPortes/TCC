from __future__ import annotations

import argparse
import json
import math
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
import scripts.legacy.analysis.run_seq2seq_reset_parallel_candidate as reset_candidates  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "sapo_window_seq2seq_ablation_20260522"
EXPERIMENT_NAME = "Sapo_Window_Seq2Seq_Ablation_2026_05_22"
DATASET_PATH = (
    PROJECT_ROOT
    / "runtime"
    / "reports"
    / "sapo_final_pre_delivery_suite_20260510"
    / "datasets"
    / "clean_pm10_decoder_proxy.parquet"
)

LSTM_DIRECT_CV_PARAMS: dict[str, Any] = {
    "dropout": 0.2,
    "hidden_dim": 256,
    "loss_huber_delta": 2.0,
    "lr": 0.007,
    "num_layers": 3,
    "pooling": "mean",
    "weight_decay": 5e-5,
}

WEIGHTED_L1_CV_PARAMS: dict[str, Any] = {
    "dropout": 0.3,
    "hidden_dim_decoder": 96,
    "hidden_dim_encoder": 96,
    "horizon_embedding_dim": 24,
    "input_attention_hidden_dim": 96,
    "loss_high_underestimate_factor": 1.5,
    "loss_high_weight": 1.1,
    "loss_moderate_weight": 1.2,
    "lr": 0.007,
    "num_layers": 1,
    "weight_decay": 1e-6,
}

NEW_SEQ2SEQ_VARIANT = "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_mw105"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _tracking_uri(output_dir: Path, case: str) -> str:
    db_dir = output_dir / "mlflow_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_dir / f'{case}.db'}"


def _dataset_summary(dataset_path: Path) -> dict[str, Any]:
    return final_suite._dataset_summary(str(dataset_path), "clean_pm10_decoder_proxy")


def _case_spec(case: str) -> dict[str, Any]:
    common = {
        "decoder_exact": list(final_suite.PM10_DECODER_EXACT),
        "dataset_variant": "clean_pm10_decoder_proxy",
    }
    if case.startswith("lstm_direct_"):
        return {
            **common,
            "model_name": "lstm_direct",
            "params": LSTM_DIRECT_CV_PARAMS,
            "overrides": ["model.use_known_future_inputs=true"],
            "description": "LSTM direta CV-HPO final usada como controle de impacto da janela.",
        }
    if case.startswith("weighted_l1_"):
        return {
            **common,
            "model_name": "seq2seq_attention",
            "params": WEIGHTED_L1_CV_PARAMS,
            "overrides": list(final_suite.WEIGHTED_L1_OVERRIDES),
            "description": "Seq2Seq attention weighted_l1 antigo da suite final.",
        }
    if case.startswith("new_seq2seq_"):
        variant = reset_candidates.VARIANTS[NEW_SEQ2SEQ_VARIANT]
        return {
            **common,
            "model_name": "seq2seq_attention",
            "params": dict(variant["params"]),
            "overrides": list(variant["overrides"]),
            "description": variant["description"],
            "candidate_variant": NEW_SEQ2SEQ_VARIANT,
        }
    raise ValueError(f"Unknown case {case!r}.")


def _lookback_from_case(case: str) -> int:
    try:
        suffix = case.rsplit("_", 1)[1]
        return int(suffix.replace("h", ""))
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Case must end in _24 or _48, got {case!r}.") from exc


def run_case(case: str, *, seed: int, max_epochs: int, force: bool) -> dict[str, Any]:
    os.environ.setdefault("TCC_SKIP_PLOT_PNG_EXPORT", "1")

    output_dir = OUTPUT_DIR.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    final_suite.OUTPUT_DIR = output_dir
    final_suite.EXPERIMENT_NAME = EXPERIMENT_NAME
    final_suite.FINAL_MAX_EPOCHS = int(max_epochs)

    summary_path = output_dir / case / f"seed_{seed}_summary.json"
    if summary_path.exists() and not force:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    lookback = _lookback_from_case(case)
    spec = _case_spec(case)
    dataset_summary = _dataset_summary(DATASET_PATH)
    _write_json(output_dir / "dataset_summary.json", dataset_summary)

    run_name = f"{case}_seed_{seed}"
    extra_overrides = [
        *spec["overrides"],
        f"experiment.in_seq_len={lookback}",
        "experiment.out_seq_len=24",
        f"experiment.name=seq_len_{lookback}x24_cmd_sapo_ablation",
    ]
    uri = _tracking_uri(output_dir, case)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=uri)

    row = final_suite._run_dl_fixed(
        client=client,
        name=case,
        model_name=spec["model_name"],
        best_params=dict(spec["params"]),
        dataset_path=str(DATASET_PATH),
        dataset_summary=dataset_summary,
        seed=int(seed),
        final_max_epochs=int(max_epochs),
        decoder_exact=list(spec["decoder_exact"]),
        extra_overrides=extra_overrides,
    )
    row["case"] = case
    row["lookback_h"] = lookback
    row["description"] = spec["description"]
    row["candidate_variant"] = spec.get("candidate_variant")
    row["tracking_uri"] = uri
    _write_json(summary_path, row)
    _write_json(output_dir / f"{run_name}.json", row)
    return row


def _compact(row: dict[str, Any]) -> dict[str, Any]:
    def f(key: str) -> float | None:
        value = row.get(key)
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        return out if math.isfinite(out) else None

    return {
        "case": row.get("case") or row.get("base_name"),
        "name": row.get("name"),
        "seed": row.get("seed"),
        "lookback_h": row.get("lookback_h"),
        "mae": f("test/overall_mae"),
        "rmse": f("test/overall_rmse"),
        "r2": f("test/overall_r2"),
        "mbe": f("test/overall_mbe"),
        "h1_mae": f("test/horizon_1_mae"),
        "h24_mae": f("test/horizon_24_mae"),
        "peak35_mae": f("peak35_mae_recomputed"),
        "peak35_mbe": f("peak35_mbe_recomputed"),
        "peak35_under_rate": f("peak35_underprediction_rate"),
        "peak50_mae": f("peak50_mae_recomputed"),
        "pred_p99": f("pred_p99"),
        "true_p99": f("true_p99"),
        "std_ratio": f("std_ratio"),
        "best_checkpoint_epoch": f("best_checkpoint_epoch"),
        "description": row.get("description"),
        "candidate_variant": row.get("candidate_variant"),
    }


def collect(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(output_dir.glob("*/seed_*_summary.json")):
        rows.append(_compact(json.loads(path.read_text(encoding="utf-8"))))
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["case", "seed"]).reset_index(drop=True)
        df.to_csv(output_dir / "ablation_summary.csv", index=False)
        _write_json(output_dir / "ablation_summary.json", df.to_dict(orient="records"))
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()

    if args.collect:
        df = collect()
        print(df.to_string(index=False) if not df.empty else "no rows")
        return
    if not args.case:
        raise SystemExit("--case is required unless --collect is used")
    row = run_case(args.case, seed=args.seed, max_epochs=args.max_epochs, force=args.force)
    print(json.dumps(_compact(row), indent=2, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
