from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATION_RUNNER = PROJECT_ROOT / "scripts" / "legacy" / "analysis" / "run_station_lstm_seq2seq_feature_transfer.py"
OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_r2_dataset_grid_20260510"
STATION_OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "station_lstm_seq2seq_feature_transfer_20260510"


HOURLY_STATIONS = [
    "ibirite_cascata",
    "belo_horizonte_puc_sao_gabriel",
    "congonhas_matriz",
]
DAILY_STATIONS = [
    "cmd_sapo",
    "ibirite_cascata",
    "belo_horizonte_puc_sao_gabriel",
    "congonhas_matriz",
]
FEATURE_SETS = ["pm10", "top_corr"]
MODELS = ["seq2seq_huber_r2", "seq2seq_winner"]
PREV_STATE_FEATURE_SETS = ["top_corr", "all_context"]


def _job_name(job: dict[str, Any]) -> str:
    return (
        f"{job['station']}_{job['granularity']}_{job['feature_set']}_{job['model']}"
        f"_mon_rmse_{job['in_seq_len']}x{job['out_seq_len']}"
    )


def _build_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    if args.include_hourly:
        for station in HOURLY_STATIONS:
            for feature_set in FEATURE_SETS:
                for model in MODELS:
                    jobs.append(
                        {
                            "station": station,
                            "granularity": "hourly",
                            "feature_set": feature_set,
                            "model": model,
                            "in_seq_len": 48,
                            "out_seq_len": 24,
                            "max_epochs": args.max_epochs_hourly,
                        }
                    )
    if args.include_daily:
        for station in DAILY_STATIONS:
            for feature_set in FEATURE_SETS:
                for model in MODELS:
                    jobs.append(
                        {
                            "station": station,
                            "granularity": "daily",
                            "feature_set": feature_set,
                            "model": model,
                            "in_seq_len": args.daily_in_seq_len,
                            "out_seq_len": args.daily_out_seq_len,
                            "max_epochs": args.max_epochs_daily,
                        }
                    )
    if args.include_prev_state_wave:
        for station in HOURLY_STATIONS:
            for feature_set in PREV_STATE_FEATURE_SETS:
                jobs.append(
                    {
                        "station": station,
                        "granularity": "hourly",
                        "feature_set": feature_set,
                        "model": "seq2seq_prev_state_full_exog",
                        "in_seq_len": 48,
                        "out_seq_len": 24,
                        "max_epochs": args.max_epochs_prev_state,
                    }
                )
    if args.only:
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        jobs = [job for job in jobs if _job_name(job) in wanted]
    return jobs


def _command_for(job: dict[str, Any], force: bool) -> list[str]:
    cmd = [
        sys.executable,
        str(STATION_RUNNER),
        "--station",
        job["station"],
        "--granularity",
        job["granularity"],
        "--feature-set",
        job["feature_set"],
        "--model",
        job["model"],
        "--monitor",
        "rmse",
        "--top-k",
        "4",
        "--max-epochs-seq2seq",
        str(job["max_epochs"]),
    ]
    if job["granularity"] == "daily":
        cmd.extend(
            [
                "--daily-in-seq-len",
                str(job["in_seq_len"]),
                "--daily-out-seq-len",
                str(job["out_seq_len"]),
            ]
        )
    if force:
        cmd.append("--force")
    return cmd


def _run_jobs(jobs: Iterable[dict[str, Any]], *, max_parallel: int, force: bool) -> list[dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = OUTPUT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    queue = list(jobs)
    running: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    while queue or running:
        while queue and len(running) < max_parallel:
            job = queue.pop(0)
            name = _job_name(job)
            log_path = log_dir / f"{name}.log"
            log_handle = log_path.open("w", encoding="utf-8")
            cmd = _command_for(job, force=force)
            print(f"[start] {name}", flush=True)
            proc = subprocess.Popen(
                cmd,
                cwd=PROJECT_ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                env={**os.environ, "TCC_SKIP_PLOT_PNG_EXPORT": "1"},
            )
            running.append(
                {
                    "job": job,
                    "name": name,
                    "process": proc,
                    "log_handle": log_handle,
                    "log_path": str(log_path),
                    "start_time": time.time(),
                }
            )

        time.sleep(5)
        still_running: list[dict[str, Any]] = []
        for item in running:
            proc: subprocess.Popen[str] = item["process"]
            code = proc.poll()
            if code is None:
                still_running.append(item)
                continue
            item["log_handle"].close()
            elapsed = time.time() - float(item["start_time"])
            status = "ok" if code == 0 else "failed"
            print(f"[{status}] {item['name']} code={code} elapsed={elapsed:.1f}s", flush=True)
            results.append(
                {
                    **item["job"],
                    "name": item["name"],
                    "returncode": int(code),
                    "elapsed_seconds": elapsed,
                    "log_path": item["log_path"],
                }
            )
        running = still_running

    return results


def _load_summaries(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in results:
        summary_path = STATION_OUTPUT_DIR / item["name"] / "summary.json"
        payload: dict[str, Any] = {}
        if summary_path.exists():
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}
        rows.append({**item, **payload, "summary_path": str(summary_path)})
    df = pd.DataFrame(rows)
    if not df.empty:
        sort_cols = [c for c in ["returncode", "test/overall_r2"] if c in df.columns]
        ascending = [True, False][: len(sort_cols)]
        if sort_cols:
            df = df.sort_values(sort_cols, ascending=ascending)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--max-epochs-hourly", type=int, default=28)
    parser.add_argument("--max-epochs-daily", type=int, default=36)
    parser.add_argument("--max-epochs-prev-state", type=int, default=96)
    parser.add_argument("--daily-in-seq-len", type=int, default=14)
    parser.add_argument("--daily-out-seq-len", type=int, default=7)
    parser.add_argument("--include-hourly", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-daily", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-prev-state-wave", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    jobs = _build_jobs(args)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "planned_jobs.json").write_text(
        json.dumps([{"name": _job_name(job), **job} for job in jobs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"planned_jobs={len(jobs)} max_parallel={args.max_parallel}", flush=True)
    results = _run_jobs(jobs, max_parallel=max(1, min(args.max_parallel, 2)), force=args.force)
    (OUTPUT_DIR / "job_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    df = _load_summaries(results)
    df.to_csv(OUTPUT_DIR / "seq2seq_r2_dataset_grid_summary.csv", index=False)
    if not df.empty:
        view_cols = [
            "name",
            "station_label",
            "granularity",
            "feature_set",
            "model",
            "test/overall_r2",
            "test/timeline_overall_r2",
            "test/overall_mae",
            "test/overall_rmse",
            "returncode",
        ]
        view_cols = [col for col in view_cols if col in df.columns]
        print(df[view_cols].head(30).to_string(index=False), flush=True)
    print(f"saved={OUTPUT_DIR / 'seq2seq_r2_dataset_grid_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
