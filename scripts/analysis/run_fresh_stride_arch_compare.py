from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import mlflow
import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf

from src.training.trainer import run_final_model_training


CONFIGS_DIR = PROJECT_ROOT / "configs"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_ffe7d98c72f9__stations_cascata.parquet"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "fresh_stride_arch_compare_2026_04_24"
TRACKING_URI = f"file://{(PROJECT_ROOT / 'runtime' / 'mlflow_fresh_stride_arch_compare').resolve()}"
EXPERIMENT_NAME = "Fresh_Stride_Arch_Compare_2026_04_24"


COMMON_OVERRIDES = [
    "data_source.estacoes=[Cascata]",
    "data_source.target_col=PM2.5",
    "feature_set=fs_lag",
    "imputation=linear",
    "experiment=seq_len_24h",
    "period=consolidated",
    "baseline.enabled=false",
    "optimization.n_trials=0",
    "training.dataset_device=cpu",
    "training.precision=32-true",
    "training.num_workers=0",
    "training.batch_size_train=512",
    "training.batch_size_val=2048",
    "training.batch_size_test=2048",
    "training.patience_final=999",
    "training.scheduler.enabled=true",
    "training.scheduler.warmup_epochs=1",
    "training.enable_rich_progress=false",
    "training.enable_lr_monitor=false",
    "training.log_attention=false",
    "training.log_learning_curves=false",
    "training.log_test_artifacts=false",
    "training.log_train_metrics=true",
    "model.compile_model=false",
    f"mlflow.experiment_name={EXPERIMENT_NAME}",
]


RUNS = [
    {
        "name": "seq2seq_attention_stride1",
        "architecture": "seq2seq_attention_fair",
        "stride": 1,
        "epochs": 8,
        "overrides": [
            "model=seq2seq_attention_fair",
            "model.hidden_dim_encoder=96",
            "model.hidden_dim_decoder=96",
            "model.num_layers=1",
            "model.dropout=0.15",
            "model.lr=0.0008",
            "model.decoder_exog_allowlist_prefixes=null",
            "model.decoder_exog_allowlist_exact=null",
            "model.attention_conditioning=previous_state",
            "dataset.train_window_stride=1",
        ],
        "best_params": {
            "hidden_dim_encoder": 96,
            "hidden_dim_decoder": 96,
            "num_layers": 1,
            "dropout": 0.15,
            "lr": 0.0008,
        },
    },
    {
        "name": "seq2seq_attention_stride4_budget_matched",
        "architecture": "seq2seq_attention_fair",
        "stride": 4,
        "epochs": 32,
        "overrides": [
            "model=seq2seq_attention_fair",
            "model.hidden_dim_encoder=96",
            "model.hidden_dim_decoder=96",
            "model.num_layers=1",
            "model.dropout=0.15",
            "model.lr=0.0008",
            "model.decoder_exog_allowlist_prefixes=null",
            "model.decoder_exog_allowlist_exact=null",
            "model.attention_conditioning=previous_state",
            "dataset.train_window_stride=4",
        ],
        "best_params": {
            "hidden_dim_encoder": 96,
            "hidden_dim_decoder": 96,
            "num_layers": 1,
            "dropout": 0.15,
            "lr": 0.0008,
        },
    },
    {
        "name": "seq2seq_attention_stride2_budget_matched",
        "architecture": "seq2seq_attention_fair",
        "stride": 2,
        "epochs": 16,
        "overrides": [
            "model=seq2seq_attention_fair",
            "model.hidden_dim_encoder=96",
            "model.hidden_dim_decoder=96",
            "model.num_layers=1",
            "model.dropout=0.15",
            "model.lr=0.0008",
            "model.decoder_exog_allowlist_prefixes=null",
            "model.decoder_exog_allowlist_exact=null",
            "model.attention_conditioning=previous_state",
            "dataset.train_window_stride=2",
        ],
        "best_params": {
            "hidden_dim_encoder": 96,
            "hidden_dim_decoder": 96,
            "num_layers": 1,
            "dropout": 0.15,
            "lr": 0.0008,
        },
    },
    {
        "name": "lstm_direct_stride1",
        "architecture": "lstm_direct_fair",
        "stride": 1,
        "epochs": 8,
        "overrides": [
            "model=lstm_direct_fair",
            "model.hidden_dim=128",
            "model.num_layers=1",
            "model.dropout=0.10",
            "model.lr=0.0012",
            "model.use_known_future_inputs=true",
            "dataset.train_window_stride=1",
        ],
        "best_params": {
            "hidden_dim": 128,
            "num_layers": 1,
            "dropout": 0.10,
            "lr": 0.0012,
        },
    },
    {
        "name": "lstm_direct_stride2_budget_matched",
        "architecture": "lstm_direct_fair",
        "stride": 2,
        "epochs": 16,
        "overrides": [
            "model=lstm_direct_fair",
            "model.hidden_dim=128",
            "model.num_layers=1",
            "model.dropout=0.10",
            "model.lr=0.0012",
            "model.use_known_future_inputs=true",
            "dataset.train_window_stride=2",
        ],
        "best_params": {
            "hidden_dim": 128,
            "num_layers": 1,
            "dropout": 0.10,
            "lr": 0.0012,
        },
    },
    {
        "name": "lstm_direct_stride4_budget_matched",
        "architecture": "lstm_direct_fair",
        "stride": 4,
        "epochs": 32,
        "overrides": [
            "model=lstm_direct_fair",
            "model.hidden_dim=128",
            "model.num_layers=1",
            "model.dropout=0.10",
            "model.lr=0.0012",
            "model.use_known_future_inputs=true",
            "dataset.train_window_stride=4",
        ],
        "best_params": {
            "hidden_dim": 128,
            "num_layers": 1,
            "dropout": 0.10,
            "lr": 0.0012,
        },
    },
]


def _compose_cfg(spec: dict[str, Any]) -> DictConfig:
    overrides = [
        *COMMON_OVERRIDES,
        *spec["overrides"],
        f"training.max_epochs_final={spec['epochs']}",
        f"+run_name_tag={spec['name']}",
    ]
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name="base_config", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.run_name_tag = spec["name"]
    OmegaConf.set_struct(cfg, True)
    return cfg


def _metric_history(client: MlflowClient, run_id: str, key: str) -> list[dict[str, float | int]]:
    rows = [{"step": int(m.step), "value": float(m.value)} for m in client.get_metric_history(run_id, key)]
    rows.sort(key=lambda row: row["step"])
    return rows


def _summarize_histories(client: MlflowClient, run_id: str) -> dict[str, float | int]:
    summary: dict[str, float | int] = {}
    for key in ("train/loss", "train/mae", "val/loss", "val/mae", "val/rmse", "val/selection_score"):
        rows = _metric_history(client, run_id, key)
        if not rows:
            continue
        safe_key = key.replace("/", "__")
        summary[f"{safe_key}__final"] = float(rows[-1]["value"])
        summary[f"{safe_key}__final_step"] = int(rows[-1]["step"])
        best = min(rows, key=lambda row: (row["value"], row["step"]))
        summary[f"{safe_key}__best"] = float(best["value"])
        summary[f"{safe_key}__best_step"] = int(best["step"])
    return summary


def _count_train_windows(stride: int) -> dict[str, int | float]:
    df = pd.read_parquet(DATASET_PATH)
    df["Data e Hora"] = pd.to_datetime(df["Data e Hora"])
    df = df[(df["Estacao"] == "Cascata") & (df["Data e Hora"].dt.year.isin([2016, 2017, 2018]))]
    df = df.sort_values("Data e Hora").reset_index(drop=True)
    total_window = 72
    in_seq_len = 48
    out_seq_len = 24
    dates = df["Data e Hora"].to_numpy(dtype="datetime64[ns]").astype("int64")
    starts = pd.Series(range(max(0, len(df) - total_window + 1)), dtype="int64").to_numpy()
    if starts.size:
        expected = (total_window - 1) * 3600 * 1_000_000_000
        starts = starts[(dates[starts + total_window - 1] - dates[starts]) == expected]
        starts = starts[::stride]
    miss = df["PM2.5__miss"].to_numpy(dtype=float) >= 0.5
    observed_counts = []
    for start in starts:
        future = slice(start + in_seq_len, start + in_seq_len + out_seq_len)
        observed_counts.append(int((~miss[future]).sum()))
    return {
        "train_windows": int(len(observed_counts)),
        "train_useful_windows": int(sum(count > 0 for count in observed_counts)),
        "train_all_observed_windows": int(sum(count == out_seq_len for count in observed_counts)),
        "train_observed_target_steps": int(sum(observed_counts)),
        "train_equiv_full_windows": round(float(sum(observed_counts)) / out_seq_len, 2),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset fixo nao encontrado: {DATASET_PATH}")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    selected = {
        name.strip()
        for name in os.environ.get("RUN_NAMES", "").split(",")
        if name.strip()
    }
    summary_path = OUTPUT_DIR / "summary.json"
    existing: list[dict[str, Any]] = []
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    completed = {row.get("name") for row in existing if row.get("status") == "completed"}
    rows = list(existing)

    for spec in RUNS:
        if selected and spec["name"] not in selected:
            continue
        if spec["name"] in completed:
            print(f"=== {spec['name']} ja concluido; pulando ===", flush=True)
            continue

        print(f"\n=== {spec['name']} ===", flush=True)
        cfg = _compose_cfg(spec)
        with mlflow.start_run(run_name=spec["name"]) as run:
            run_id = run.info.run_id
            mlflow.log_params(
                {
                    "fresh_compare": True,
                    "architecture": spec["architecture"],
                    "train_window_stride": spec["stride"],
                    "max_epochs_final": spec["epochs"],
                    "dataset_path": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
                    "budget_match_note": "stride4 uses 4x epochs vs stride1",
                }
            )
            metrics = run_final_model_training(
                cfg,
                str(DATASET_PATH),
                dict(spec["best_params"]),
                run_id,
            )

        row: dict[str, Any] = {
            "status": "completed",
            "name": spec["name"],
            "run_id": run_id,
            "architecture": spec["architecture"],
            "train_window_stride": spec["stride"],
            "max_epochs_final": spec["epochs"],
            **_count_train_windows(int(spec["stride"])),
            **{key: float(value) for key, value in metrics.items() if isinstance(value, float)},
            **_summarize_histories(client, run_id),
        }
        rows.append(row)
        summary_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / "summary.csv", index=False)
        print(json.dumps(row, indent=2, ensure_ascii=False), flush=True)

    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "summary.csv", index=False)
    print(f"\nResumo salvo em: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
