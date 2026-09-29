from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.legacy.analysis.run_sapo_clean_pm10_hpo_all_models as clean_hpo  # noqa: E402
import scripts.legacy.analysis.run_sapo_final_pre_delivery_suite as final_suite  # noqa: E402
import scripts.legacy.analysis.run_seq2seq_reset_parallel_candidate as reset_candidates  # noqa: E402


OUTPUT_DIR = Path(
    os.environ.get(
        "SAPO_FINAL_NEW_SEQ2SEQ_OUTPUT_DIR",
        PROJECT_ROOT / "runtime" / "reports" / "sapo_final_new_seq2seq_suite_20260522",
    )
)
EXPERIMENT_NAME = "Sapo_Final_New_Seq2Seq_Suite_2026_05_22"
DATASET_PATH = (
    PROJECT_ROOT
    / "runtime"
    / "reports"
    / "sapo_final_pre_delivery_suite_20260510"
    / "datasets"
    / "clean_pm10_decoder_proxy.parquet"
)
PRE_DELIVERY_CV_SUMMARY = (
    PROJECT_ROOT / "runtime" / "reports" / "sapo_final_pre_delivery_suite_20260510" / "cv_hpo_summary.csv"
)
OLD_ALL_MODELS_DIR = PROJECT_ROOT / "runtime" / "reports" / "sapo_clean_pm10_hpo_all_models_20260509"

NEW_SEQ2SEQ_VARIANT = "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_mw105"
DEFAULT_SEEDS = [42, 7, 21, 123]
DEFAULT_CASES = [
    "lstm_direct",
    "lstm_recursive",
    "seq2seq_basic",
    "seq2seq_attention_canonical",
    "seq2seq_attention_new",
    "xgboost",
]
EXCLUSIVE_GPU_CASE_PREFIXES = ("seq2seq",)
WINDOW_OVERRIDES = [
    "experiment.in_seq_len=48",
    "experiment.out_seq_len=24",
    "experiment.name=seq_len_48x24_cmd_sapo_final_new_seq2seq",
]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _json_params(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return {}
    try:
        payload = json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, dict) else {}


def _summary_params(path: Path, fallback: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return dict(fallback)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return _json_params(payload.get("best_params_json")) or _json_params(payload.get("best_params")) or dict(fallback)


def _pre_delivery_params(name: str, fallback: dict[str, Any]) -> dict[str, Any]:
    if not PRE_DELIVERY_CV_SUMMARY.exists():
        return dict(fallback)
    df = pd.read_csv(PRE_DELIVERY_CV_SUMMARY)
    matched = df[df["name"].astype(str) == name]
    if matched.empty:
        return dict(fallback)
    row = matched.iloc[0].to_dict()
    return _json_params(row.get("best_params_json")) or _json_params(row.get("best_params")) or dict(fallback)


def _clean_hpo_variant(name: str) -> dict[str, Any]:
    for spec in clean_hpo.DL_VARIANTS:
        if spec["name"] == name:
            return spec
    raise KeyError(f"Missing clean HPO variant {name!r}.")


def _model_specs() -> dict[str, dict[str, Any]]:
    basic_variant = _clean_hpo_variant("seq2seq_basic_clean_pm10_hpo")
    attention_variant = _clean_hpo_variant("seq2seq_attention_clean_pm10_hpo")
    new_variant = reset_candidates.VARIANTS[NEW_SEQ2SEQ_VARIANT]
    return {
        "lstm_direct": {
            "name": "lstm_direct_clean_pm10_final",
            "display_name": "LSTM direct",
            "kind": "dl",
            "model_name": "lstm_direct",
            "params": _pre_delivery_params("cv_hpo_lstm_direct_clean_pm10", final_suite.LSTM_DIRECT_PARAMS),
            "final_max_epochs": int(os.environ.get("FINAL_MAX_EPOCHS", "36") or 36),
            "extra_overrides": [],
            "params_source": "sapo_final_pre_delivery_suite_20260510/cv_hpo_summary.csv",
        },
        "lstm_recursive": {
            "name": "lstm_recursive_clean_pm10_final",
            "display_name": "LSTM recursive",
            "kind": "dl",
            "model_name": "lstm_recursive",
            "params": _pre_delivery_params("cv_hpo_lstm_recursive_clean_pm10", final_suite.LSTM_RECURSIVE_PARAMS),
            "final_max_epochs": int(os.environ.get("FINAL_MAX_EPOCHS", "36") or 36),
            "extra_overrides": [],
            "params_source": "sapo_final_pre_delivery_suite_20260510/cv_hpo_summary.csv",
        },
        "seq2seq_basic": {
            "name": "seq2seq_basic_clean_pm10_final",
            "display_name": "Seq2Seq basic",
            "kind": "dl",
            "model_name": "seq2seq_basic",
            "params": _summary_params(
                OLD_ALL_MODELS_DIR / "seq2seq_basic_clean_pm10_hpo" / "summary.json",
                {},
            ),
            "final_max_epochs": int(os.environ.get("FINAL_MAX_EPOCHS", "36") or 36),
            "extra_overrides": list(basic_variant["overrides"]),
            "params_source": "sapo_clean_pm10_hpo_all_models_20260509/seq2seq_basic_clean_pm10_hpo",
        },
        "seq2seq_attention_canonical": {
            "name": "seq2seq_attention_canonical_clean_pm10_final",
            "display_name": "Seq2Seq attention canonical",
            "kind": "dl",
            "model_name": "seq2seq_attention",
            "params": _summary_params(
                OLD_ALL_MODELS_DIR / "seq2seq_attention_clean_pm10_hpo" / "summary.json",
                {},
            ),
            "final_max_epochs": int(os.environ.get("FINAL_MAX_EPOCHS", "36") or 36),
            "extra_overrides": list(attention_variant["overrides"]),
            "params_source": "sapo_clean_pm10_hpo_all_models_20260509/seq2seq_attention_clean_pm10_hpo",
        },
        "seq2seq_attention_new": {
            "name": "seq2seq_attention_new_clean_pm10_final",
            "display_name": "Seq2Seq attention new",
            "kind": "dl",
            "model_name": "seq2seq_attention",
            "params": dict(new_variant["params"]),
            "final_max_epochs": int(os.environ.get("NEW_SEQ2SEQ_FINAL_MAX_EPOCHS", "48") or 48),
            "extra_overrides": list(new_variant["overrides"]),
            "params_source": f"run_seq2seq_reset_parallel_candidate.py:{NEW_SEQ2SEQ_VARIANT}",
            "candidate_variant": NEW_SEQ2SEQ_VARIANT,
            "description": new_variant["description"],
        },
        "xgboost": {
            "name": "xgboost_clean_pm10_final",
            "display_name": "XGBoost multi-output",
            "kind": "xgboost",
            "model_name": "xgboost_multi_output_tree",
            "params": _pre_delivery_params("cv_hpo_xgboost_clean_pm10", final_suite.XGB_PARAMS),
            "final_max_epochs": None,
            "extra_overrides": [],
            "params_source": "sapo_final_pre_delivery_suite_20260510/cv_hpo_summary.csv",
        },
    }


def _tracking_uri(case: str, seed: int) -> str:
    db_dir = OUTPUT_DIR / "mlflow_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_dir / f'{case}_seed_{seed}.db'}"


def _dataset_summary() -> dict[str, Any]:
    return final_suite._dataset_summary(str(DATASET_PATH), "clean_pm10_decoder_proxy")


def _summary_path(case: str, seed: int) -> Path:
    return OUTPUT_DIR / case / f"seed_{seed}_summary.json"


def run_case(case: str, *, seed: int, force: bool = False) -> dict[str, Any]:
    specs = _model_specs()
    if case not in specs:
        raise ValueError(f"Unknown case {case!r}. Options: {', '.join(specs)}")
    summary_path = _summary_path(case, seed)
    if summary_path.exists() and not force:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    os.environ.setdefault("TCC_SKIP_PLOT_PNG_EXPORT", "1")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_suite.OUTPUT_DIR = OUTPUT_DIR
    final_suite.EXPERIMENT_NAME = EXPERIMENT_NAME

    spec = specs[case]
    dataset_summary = _dataset_summary()
    _write_json(OUTPUT_DIR / "datasets" / "clean_pm10_decoder_proxy_summary.json", dataset_summary)

    if spec["kind"] == "xgboost":
        row = final_suite._run_xgb_fixed(
            name=spec["name"],
            dataset_path=str(DATASET_PATH),
            dataset_summary=dataset_summary,
            seed=int(seed),
            decoder_exact=list(final_suite.PM10_DECODER_EXACT),
            params=dict(spec["params"]),
        )
    else:
        mlflow.set_tracking_uri(_tracking_uri(case, seed))
        mlflow.set_experiment(EXPERIMENT_NAME)
        client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
        extra_overrides = [*spec["extra_overrides"], *WINDOW_OVERRIDES]
        row = final_suite._run_dl_fixed(
            client=client,
            name=spec["name"],
            model_name=spec["model_name"],
            best_params=dict(spec["params"]),
            dataset_path=str(DATASET_PATH),
            dataset_summary=dataset_summary,
            seed=int(seed),
            final_max_epochs=int(spec["final_max_epochs"]),
            decoder_exact=list(final_suite.PM10_DECODER_EXACT),
            extra_overrides=extra_overrides,
        )

    row.update(
        {
            "case": case,
            "display_name": spec["display_name"],
            "suite": "sapo_final_new_seq2seq",
            "lookback_h": 48,
            "horizon_h": 24,
            "params_source": spec["params_source"],
            "candidate_variant": spec.get("candidate_variant"),
            "description": spec.get("description"),
            "tracking_uri": _tracking_uri(case, seed) if spec["kind"] == "dl" else None,
        }
    )
    _write_json(summary_path, row)
    _write_json(OUTPUT_DIR / f"{case}_seed_{seed}.json", row)
    print(json.dumps(_compact(row), indent=2, ensure_ascii=False, default=str), flush=True)
    return row


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _compact(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "case": row.get("case"),
        "name": row.get("name"),
        "display_name": row.get("display_name"),
        "model": row.get("model"),
        "seed": row.get("seed"),
        "lookback_h": row.get("lookback_h"),
        "horizon_h": row.get("horizon_h"),
        "mae": _safe_float(row.get("test/overall_mae")),
        "rmse": _safe_float(row.get("test/overall_rmse")),
        "mape": _safe_float(row.get("test/overall_mape")),
        "r2": _safe_float(row.get("test/overall_r2")),
        "mbe": _safe_float(row.get("test/overall_mbe")),
        "h1_mae": _safe_float(row.get("test/horizon_1_mae")),
        "h24_mae": _safe_float(row.get("test/horizon_24_mae")),
        "peak35_mae": _safe_float(row.get("peak35_mae_recomputed")),
        "peak35_mbe": _safe_float(row.get("peak35_mbe_recomputed")),
        "peak35_under_rate": _safe_float(row.get("peak35_underprediction_rate")),
        "peak50_mae": _safe_float(row.get("peak50_mae_recomputed")),
        "pred_p99": _safe_float(row.get("pred_p99")),
        "true_p99": _safe_float(row.get("true_p99")),
        "std_ratio": _safe_float(row.get("std_ratio")),
        "best_checkpoint_epoch": _safe_float(row.get("best_checkpoint_epoch")),
        "final_max_epochs": _safe_float(row.get("final_max_epochs")),
        "candidate_variant": row.get("candidate_variant"),
        "params_source": row.get("params_source"),
    }


def collect() -> pd.DataFrame:
    rows = []
    full_rows = []
    for path in sorted(OUTPUT_DIR.glob("*/seed_*_summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        full_rows.append(payload)
        rows.append(_compact(payload))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["case", "seed"]).reset_index(drop=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(full_rows).to_csv(OUTPUT_DIR / "final_model_runs.csv", index=False)
    _write_json(OUTPUT_DIR / "final_model_runs.json", full_rows)
    df.to_csv(OUTPUT_DIR / "final_model_runs_compact.csv", index=False)
    _write_json(OUTPUT_DIR / "final_model_runs_compact.json", df.to_dict(orient="records"))

    metrics = [
        "mae",
        "rmse",
        "mape",
        "r2",
        "mbe",
        "h1_mae",
        "h24_mae",
        "peak35_mae",
        "peak35_mbe",
        "peak35_under_rate",
        "peak50_mae",
        "pred_p99",
        "std_ratio",
    ]
    agg_rows = []
    for (case, display_name), group in df.groupby(["case", "display_name"], dropna=False):
        out: dict[str, Any] = {"case": case, "display_name": display_name, "n": int(len(group))}
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            out[f"{metric}_mean"] = float(values.mean())
            out[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            out[f"{metric}_min"] = float(values.min())
            out[f"{metric}_max"] = float(values.max())
        agg_rows.append(out)
    agg = pd.DataFrame(agg_rows).sort_values("mae_mean", na_position="last").reset_index(drop=True)
    agg.to_csv(OUTPUT_DIR / "final_model_aggregate.csv", index=False)
    _write_json(OUTPUT_DIR / "final_model_aggregate.json", agg.to_dict(orient="records"))

    seed42 = df[df["seed"] == 42].sort_values("mae").reset_index(drop=True)
    seed42.to_csv(OUTPUT_DIR / "final_model_seed42_ranking.csv", index=False)
    _write_json(OUTPUT_DIR / "final_model_seed42_ranking.json", seed42.to_dict(orient="records"))
    return df


def run_naive_baselines() -> list[dict[str, Any]]:
    final_suite.OUTPUT_DIR = OUTPUT_DIR
    final_suite.EXPERIMENT_NAME = EXPERIMENT_NAME
    rows = final_suite.run_naive_baselines(str(DATASET_PATH))
    enriched = []
    for row in rows:
        out_dir = OUTPUT_DIR / "artifacts" / str(row["name"]) / "test_outputs"
        extras: dict[str, Any] = {}
        for analyzer in (
            final_suite._analyze_test_outputs,
            final_suite._amplitude_analysis,
            lambda path: final_suite._prediction_metric_block(path, "test"),
        ):
            try:
                extras.update(analyzer(out_dir))
            except FileNotFoundError:
                continue
        enriched.append({**row, **extras})
    pd.DataFrame(enriched).to_csv(OUTPUT_DIR / "naive_baselines.csv", index=False)
    _write_json(OUTPUT_DIR / "naive_baselines.json", enriched)
    return enriched


def run_event_level_analysis() -> None:
    final_suite.OUTPUT_DIR = OUTPUT_DIR
    seed42_names = [f"{spec['name']}_seed_42" for spec in _model_specs().values()]
    model_names = [*seed42_names, "naive_persistence_t", "naive_seasonal_t_minus_24"]
    events_df, event_rows_df = final_suite.run_event_level_analysis(model_names)
    events_df.to_csv(OUTPUT_DIR / "event_level_observed_events.csv", index=False)
    event_rows_df.to_csv(OUTPUT_DIR / "event_level_model_metrics.csv", index=False)
    if not event_rows_df.empty:
        event_summary = (
            event_rows_df.groupby("model", as_index=False)
            .agg(
                events=("event_id", "nunique"),
                event_mae_mean=("event_mae", "mean"),
                event_mbe_mean=("event_mbe", "mean"),
                event_under_rate_mean=("event_under_rate", "mean"),
                peak_error_at_observed_peak_mean=("peak_error_at_observed_peak", "mean"),
                pred_peak_lag_hours_mean=("pred_peak_lag_hours", "mean"),
            )
            .sort_values("event_mae_mean")
        )
        event_summary.to_csv(OUTPUT_DIR / "event_level_model_summary.csv", index=False)


def _parse_csv_list(raw: str, default: list[str]) -> list[str]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or list(default)


def _parse_seed_list(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _tail(path: Path, lines: int = 80) -> str:
    if not path.exists():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def _is_exclusive_gpu_case(case: str) -> bool:
    return case.startswith(EXCLUSIVE_GPU_CASE_PREFIXES)


def _can_start_case(case: str, running: list[dict[str, Any]]) -> bool:
    active_cases = {str(item["case"]) for item in running}
    if case in active_cases:
        return False
    active_exclusive = any(_is_exclusive_gpu_case(str(item["case"])) for item in running)
    if active_exclusive:
        return False
    if _is_exclusive_gpu_case(case) and running:
        return False
    return True


def run_all(cases: list[str], seeds: list[int], *, max_parallel: int, force: bool) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logs_dir = OUTPUT_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    commands: list[tuple[str, int, list[str], Path]] = []
    for seed in seeds:
        for case in cases:
            if _summary_path(case, seed).exists() and not force:
                print(f"Skipping existing {case} seed {seed}", flush=True)
                continue
            log_path = logs_dir / f"{case}_seed_{seed}.log"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--case", case, "--seed", str(seed)]
            if force:
                cmd.append("--force")
            commands.append((case, seed, cmd, log_path))

    running: list[dict[str, Any]] = []
    pending = list(commands)
    last_heartbeat = 0.0
    env = os.environ.copy()
    env.setdefault("TCC_SKIP_PLOT_PNG_EXPORT", "1")
    env["PYTHONUNBUFFERED"] = "1"

    while pending or running:
        while pending and len(running) < max_parallel:
            next_pos = next((idx for idx, item in enumerate(pending) if _can_start_case(item[0], running)), None)
            if next_pos is None:
                break
            case, seed, cmd, log_path = pending.pop(next_pos)
            log_fh = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
            running.append(
                {
                    "case": case,
                    "seed": seed,
                    "cmd": cmd,
                    "log_path": log_path,
                    "log_fh": log_fh,
                    "proc": proc,
                    "start": time.monotonic(),
                }
            )
            print(f"Started {case} seed {seed}; log={log_path}", flush=True)

        now = time.monotonic()
        if running and now - last_heartbeat >= 30:
            active = ", ".join(
                f"{item['case']}[{item['seed']}] {int(now - item['start'])}s" for item in running
            )
            print(f"Active: {active}", flush=True)
            last_heartbeat = now

        finished: list[dict[str, Any]] = []
        for item in running:
            code = item["proc"].poll()
            if code is None:
                continue
            item["returncode"] = int(code)
            item["log_fh"].close()
            finished.append(item)

        for item in finished:
            running.remove(item)
            elapsed = int(time.monotonic() - item["start"])
            if item["returncode"] != 0:
                for active in running:
                    active["proc"].terminate()
                    active["log_fh"].close()
                print(f"FAILED {item['case']} seed {item['seed']} after {elapsed}s", flush=True)
                print(_tail(item["log_path"]), flush=True)
                raise SystemExit(item["returncode"])
            print(f"Finished {item['case']} seed {item['seed']} in {elapsed}s", flush=True)

        if not finished:
            time.sleep(2)

    print("Running naive baselines...", flush=True)
    run_naive_baselines()
    print("Collecting model summaries...", flush=True)
    collect()
    print("Running event-level peak analysis...", flush=True)
    run_event_level_analysis()
    print(f"Saved final suite to {OUTPUT_DIR}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--run-naive", action="store_true")
    parser.add_argument("--event-analysis", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--cases", default=",".join(DEFAULT_CASES))
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    specs = _model_specs()
    if args.list:
        print(json.dumps({case: {k: v for k, v in spec.items() if k != "params"} for case, spec in specs.items()}, indent=2, default=str))
        return
    if args.collect:
        df = collect()
        print(df.to_string(index=False) if not df.empty else "no rows")
        return
    if args.run_naive:
        print(json.dumps(run_naive_baselines(), indent=2, ensure_ascii=False, default=str))
        return
    if args.event_analysis:
        run_event_level_analysis()
        return
    if args.run_all:
        cases = _parse_csv_list(args.cases, DEFAULT_CASES)
        unknown = [case for case in cases if case not in specs]
        if unknown:
            raise SystemExit(f"Unknown cases: {', '.join(unknown)}")
        run_all(
            cases,
            _parse_seed_list(args.seeds),
            max_parallel=max(1, int(args.max_parallel)),
            force=bool(args.force),
        )
        return
    if not args.case:
        raise SystemExit("--case is required unless --run-all, --collect, --run-naive, --event-analysis, or --list is used")
    run_case(args.case, seed=args.seed, force=bool(args.force))


if __name__ == "__main__":
    main()
