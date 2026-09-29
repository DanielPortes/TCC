from __future__ import annotations

import argparse
import io
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import requests
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.legacy.analysis.run_sapo_final_pre_delivery_suite as final_suite  # noqa: E402
import scripts.legacy.analysis.run_seq2seq_reset_parallel_candidate as reset_candidates  # noqa: E402


OUTPUT_DIR = Path(
    os.environ.get(
        "SAPO_EXTERNAL_SEQ2SEQ_OUTPUT_DIR",
        PROJECT_ROOT / "runtime" / "reports" / "sapo_external_seq2seq_new_20260523",
    )
)
EXPERIMENT_NAME = "Sapo_External_Seq2Seq_New_2026_05_23"
BASE_DATASET_PATH = (
    PROJECT_ROOT
    / "runtime"
    / "reports"
    / "sapo_final_pre_delivery_suite_20260510"
    / "datasets"
    / "clean_pm10_decoder_proxy.parquet"
)
NEW_SEQ2SEQ_VARIANT = "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_mw105"
SAPO_LAT = -19.0047
SAPO_LON = -43.3953
DEFAULT_SEEDS = [42]
DEFAULT_CASES = ["power_known_future", "power_fire_encoder"]
POWER_PARAMETERS = [
    "T2M",
    "RH2M",
    "T2MDEW",
    "WS10M",
    "WD10M",
    "PRECTOTCORR",
    "PS",
    "ALLSKY_SFC_SW_DWN",
]
POWER_FEATURES = [
    "power_T2M",
    "power_RH2M",
    "power_T2MDEW",
    "power_WS10M",
    "power_PRECTOTCORR",
    "power_PS",
    "power_ALLSKY_SFC_SW_DWN",
    "power_WD10M_sin",
    "power_WD10M_cos",
]
FIRE_RADII_KM = [50, 100, 150, 200]
FIRE_FEATURE_SUFFIXES = ["lag1", "roll3_lag1", "roll5_lag1", "roll7_lag1"]
CONCURRENCY_OVERRIDES = [
    "training.batch_size_train=512",
    "training.batch_size_val=1024",
    "training.batch_size_test=1024",
    "training.accumulate_grad_batches=4",
    "training.dataset_device=cpu",
]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _tracking_uri(case: str, seed: int) -> str:
    db_dir = OUTPUT_DIR / "mlflow_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_dir / f'{case}_seed_{seed}.db'}"


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _download_power_hourly(force: bool = False) -> Path:
    out = OUTPUT_DIR / "external" / "nasa_power_sapo_2017_2020_hourly.csv"
    if out.exists() and not force:
        return out

    params = {
        "parameters": ",".join(POWER_PARAMETERS),
        "community": "RE",
        "longitude": SAPO_LON,
        "latitude": SAPO_LAT,
        "start": "20170101",
        "end": "20201231",
        "format": "JSON",
        "time-standard": "UTC",
    }
    response = requests.get(
        "https://power.larc.nasa.gov/api/temporal/hourly/point",
        params=params,
        timeout=180,
    )
    response.raise_for_status()
    payload = response.json()["properties"]["parameter"]
    keys = sorted(next(iter(payload.values())).keys())
    df = pd.DataFrame({"key": keys})
    df["DataHora_local"] = (
        pd.to_datetime(df["key"], format="%Y%m%d%H", utc=True)
        .dt.tz_convert("America/Sao_Paulo")
        .dt.tz_localize(None)
    )
    for name, values in payload.items():
        df[f"power_{name}"] = pd.to_numeric(df["key"].map(values), errors="coerce").replace(-999, np.nan)

    radians = np.deg2rad(df["power_WD10M"].astype(float))
    df["power_WD10M_sin"] = np.sin(radians)
    df["power_WD10M_cos"] = np.cos(radians)
    df = df.drop(columns=["key", "power_WD10M"])
    df = df.groupby("DataHora_local", as_index=False).mean(numeric_only=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def _haversine_km(lat: pd.Series, lon: pd.Series) -> pd.Series:
    radius_km = 6371.0
    phi1 = math.radians(SAPO_LAT)
    phi2 = np.deg2rad(lat.astype(float))
    dphi = np.deg2rad(lat.astype(float) - SAPO_LAT)
    dlambda = np.deg2rad(lon.astype(float) - SAPO_LON)
    a = np.sin(dphi / 2.0) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return pd.Series(2.0 * radius_km * np.arcsin(np.sqrt(a)), index=lat.index)


def _download_inpe_fires(force: bool = False) -> Path:
    out = OUTPUT_DIR / "external" / "inpe_focos_mg_sat_ref_2017_2020.csv"
    if out.exists() and not force:
        return out

    base_url = (
        "https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/"
        "EstadosBr_sat_ref/MG/focos_br_mg_ref_{}.zip"
    )
    rows = []
    for year in range(2017, 2021):
        response = requests.get(base_url.format(year), timeout=120)
        response.raise_for_status()
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        member = archive.namelist()[0]
        df_year = pd.read_csv(archive.open(member))
        df_year["lat"] = pd.to_numeric(df_year["lat"], errors="coerce")
        df_year["lon"] = pd.to_numeric(df_year["lon"], errors="coerce")
        df_year = df_year.dropna(subset=["lat", "lon", "data_pas"]).copy()
        df_year["distance_km"] = _haversine_km(df_year["lat"], df_year["lon"])
        df_year["date_local"] = (
            pd.to_datetime(df_year["data_pas"], errors="coerce", utc=True)
            .dt.tz_convert("America/Sao_Paulo")
            .dt.tz_localize(None)
            .dt.floor("D")
        )
        keep = ["data_pas", "date_local", "lat", "lon", "distance_km", "municipio", "bioma"]
        rows.append(df_year[[col for col in keep if col in df_year.columns]])

    fires = pd.concat(rows, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    fires.to_csv(out, index=False)
    return out


def _build_fire_features(fires_path: Path) -> pd.DataFrame:
    fires = pd.read_csv(fires_path, parse_dates=["date_local"])
    days = pd.DataFrame({"origin_date": pd.date_range("2017-01-01", "2020-12-31", freq="D")})
    for radius in FIRE_RADII_KM:
        count_col = f"fire_{radius}km"
        counts = (
            fires[fires["distance_km"] <= float(radius)]
            .groupby("date_local")
            .size()
            .rename(count_col)
            .reset_index()
            .rename(columns={"date_local": "origin_date"})
        )
        days = days.merge(counts, on="origin_date", how="left")
        days[count_col] = days[count_col].fillna(0.0)
        days[f"{count_col}_lag1"] = days[count_col].shift(1)
        days[f"{count_col}_roll3_lag1"] = days[count_col].rolling(3, min_periods=1).sum().shift(1)
        days[f"{count_col}_roll5_lag1"] = days[count_col].rolling(5, min_periods=1).sum().shift(1)
        days[f"{count_col}_roll7_lag1"] = days[count_col].rolling(7, min_periods=1).sum().shift(1)
    feature_cols = ["origin_date"] + [
        f"fire_{radius}km_{suffix}" for radius in FIRE_RADII_KM for suffix in FIRE_FEATURE_SUFFIXES
    ]
    return days[feature_cols].fillna(0.0)


def _dataset_summary(path: Path, variant: str) -> dict[str, Any]:
    return final_suite._dataset_summary(str(path), variant)


def _dataset_path(case: str) -> Path:
    return OUTPUT_DIR / "datasets" / f"{case}.parquet"


def prepare_datasets(force: bool = False) -> dict[str, dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    power_path = _download_power_hourly(force=force)
    fires_path = _download_inpe_fires(force=force)

    base = pd.read_parquet(BASE_DATASET_PATH).sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
    base["DataHora_local"] = base["Data e Hora"].dt.floor("h")
    power = pd.read_csv(power_path, parse_dates=["DataHora_local"])
    power = power.groupby("DataHora_local", as_index=False).mean(numeric_only=True)
    df = base.merge(power, on="DataHora_local", how="left")
    for col in POWER_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            df[col] = df[col].interpolate(limit_direction="both").ffill().bfill()

    fire_features = _build_fire_features(fires_path)
    df["origin_date"] = df["Data e Hora"].dt.floor("D")
    df = df.merge(fire_features, on="origin_date", how="left")
    fire_cols = [col for col in fire_features.columns if col != "origin_date"]
    for col in fire_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    base_cols = [col for col in base.columns if col != "DataHora_local"]
    datasets = {
        "power_known_future": base_cols + POWER_FEATURES,
        "power_fire_encoder": base_cols + POWER_FEATURES + fire_cols,
    }
    summaries: dict[str, dict[str, Any]] = {}
    for case, cols in datasets.items():
        out = _dataset_path(case)
        out.parent.mkdir(parents=True, exist_ok=True)
        materialized = df[cols].copy()
        materialized.to_parquet(out, index=False)
        summaries[case] = _dataset_summary(out, case)

    audit = {
        "base_dataset": str(BASE_DATASET_PATH),
        "power_cache": str(power_path),
        "fires_cache": str(fires_path),
        "power_features": POWER_FEATURES,
        "fire_features": fire_cols,
        "datasets": summaries,
    }
    _write_json(OUTPUT_DIR / "external_feature_audit.json", audit)
    return summaries


def _case_spec(case: str) -> dict[str, Any]:
    if case not in DEFAULT_CASES:
        raise ValueError(f"Unknown case {case!r}. Options: {', '.join(DEFAULT_CASES)}")
    variant = reset_candidates.VARIANTS[NEW_SEQ2SEQ_VARIANT]
    return {
        "model_name": "seq2seq_attention",
        "params": dict(variant["params"]),
        "overrides": list(variant["overrides"]),
        "decoder_exact": [*final_suite.PM10_DECODER_EXACT, *POWER_FEATURES],
        "description": variant["description"],
        "candidate_variant": NEW_SEQ2SEQ_VARIANT,
    }


def _summary_path(case: str, seed: int) -> Path:
    return OUTPUT_DIR / case / f"seed_{seed}_summary.json"


def run_case(case: str, *, seed: int, max_epochs: int, force: bool = False) -> dict[str, Any]:
    os.environ.setdefault("TCC_SKIP_PLOT_PNG_EXPORT", "1")
    summaries = prepare_datasets(force=False)
    summary_path = _summary_path(case, seed)
    if summary_path.exists() and not force:
        return _read_json(summary_path)

    final_suite.OUTPUT_DIR = OUTPUT_DIR
    final_suite.EXPERIMENT_NAME = EXPERIMENT_NAME
    spec = _case_spec(case)
    dataset_path = _dataset_path(case)
    dataset_summary = summaries[case]
    extra_overrides = [
        *spec["overrides"],
        *CONCURRENCY_OVERRIDES,
        "experiment.in_seq_len=48",
        "experiment.out_seq_len=24",
        f"experiment.name=seq_len_48x24_cmd_sapo_external_{case}",
    ]

    tracking_uri = _tracking_uri(case, seed)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=tracking_uri)
    row = final_suite._run_dl_fixed(
        client=client,
        name=f"seq2seq_attention_new_{case}",
        model_name=spec["model_name"],
        best_params=dict(spec["params"]),
        dataset_path=str(dataset_path),
        dataset_summary=dataset_summary,
        seed=int(seed),
        final_max_epochs=int(max_epochs),
        decoder_exact=list(spec["decoder_exact"]),
        extra_overrides=extra_overrides,
    )
    row.update(
        {
            "case": case,
            "display_name": f"New Seq2Seq + {case}",
            "suite": "sapo_external_seq2seq_new",
            "lookback_h": 48,
            "horizon_h": 24,
            "params_source": f"run_seq2seq_reset_parallel_candidate.py:{NEW_SEQ2SEQ_VARIANT}",
            "candidate_variant": spec["candidate_variant"],
            "description": spec["description"],
            "decoder_exact": list(spec["decoder_exact"]),
            "power_features": POWER_FEATURES,
            "tracking_uri": tracking_uri,
        }
    )
    _write_json(summary_path, row)
    _write_json(OUTPUT_DIR / f"{case}_seed_{seed}.json", row)
    print(json.dumps(_compact(row), indent=2, ensure_ascii=False, default=str), flush=True)
    return row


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
        "feature_rows": _safe_float(row.get("feature_rows")),
        "feature_numeric_count": _safe_float(row.get("feature_numeric_count")),
        "candidate_variant": row.get("candidate_variant"),
    }


def collect() -> pd.DataFrame:
    rows = []
    full_rows = []
    for path in sorted(OUTPUT_DIR.glob("*/seed_*_summary.json")):
        payload = _read_json(path)
        full_rows.append(payload)
        rows.append(_compact(payload))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["case", "seed"]).reset_index(drop=True)
    pd.DataFrame(full_rows).to_csv(OUTPUT_DIR / "external_seq2seq_runs.csv", index=False)
    _write_json(OUTPUT_DIR / "external_seq2seq_runs.json", full_rows)
    df.to_csv(OUTPUT_DIR / "external_seq2seq_runs_compact.csv", index=False)
    _write_json(OUTPUT_DIR / "external_seq2seq_runs_compact.json", df.to_dict(orient="records"))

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
    agg.to_csv(OUTPUT_DIR / "external_seq2seq_aggregate.csv", index=False)
    _write_json(OUTPUT_DIR / "external_seq2seq_aggregate.json", agg.to_dict(orient="records"))
    return df


def _parse_csv_list(raw: str, default: list[str]) -> list[str]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or list(default)


def _parse_seed_list(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _tail(path: Path, lines: int = 80) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def run_all(cases: list[str], seeds: list[int], *, max_parallel: int, max_epochs: int, force: bool) -> None:
    prepare_datasets(force=False)
    logs_dir = OUTPUT_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    commands: list[tuple[str, int, list[str], Path]] = []
    for seed in seeds:
        for case in cases:
            if _summary_path(case, seed).exists() and not force:
                print(f"Skipping existing {case} seed {seed}", flush=True)
                continue
            log_path = logs_dir / f"{case}_seed_{seed}.log"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--case",
                case,
                "--seed",
                str(seed),
                "--max-epochs",
                str(max_epochs),
            ]
            if force:
                cmd.append("--force")
            commands.append((case, seed, cmd, log_path))

    running: list[dict[str, Any]] = []
    pending = list(commands)
    env = os.environ.copy()
    env.setdefault("TCC_SKIP_PLOT_PNG_EXPORT", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONUNBUFFERED"] = "1"
    last_heartbeat = 0.0

    while pending or running:
        while pending and len(running) < max(1, int(max_parallel)):
            case, seed, cmd, log_path = pending.pop(0)
            log_fh = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
            running.append(
                {
                    "case": case,
                    "seed": seed,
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

        finished = []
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

    df = collect()
    print(df.to_string(index=False) if not df.empty else "no rows", flush=True)
    print(f"Saved external seq2seq suite to {OUTPUT_DIR}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=int(os.environ.get("NEW_SEQ2SEQ_FINAL_MAX_EPOCHS", "48")))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--cases", default=",".join(DEFAULT_CASES))
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        print(json.dumps({"cases": DEFAULT_CASES, "seeds": DEFAULT_SEEDS}, indent=2))
        return
    if args.prepare:
        print(json.dumps(prepare_datasets(force=bool(args.force)), indent=2, ensure_ascii=False, default=str))
        return
    if args.collect:
        df = collect()
        print(df.to_string(index=False) if not df.empty else "no rows")
        return
    if args.run_all:
        cases = _parse_csv_list(args.cases, DEFAULT_CASES)
        unknown = [case for case in cases if case not in DEFAULT_CASES]
        if unknown:
            raise SystemExit(f"Unknown cases: {', '.join(unknown)}")
        run_all(
            cases,
            _parse_seed_list(args.seeds),
            max_parallel=max(1, min(2, int(args.max_parallel))),
            max_epochs=int(args.max_epochs),
            force=bool(args.force),
        )
        return
    if not args.case:
        raise SystemExit("--case is required unless --prepare, --collect, --run-all, or --list is used")
    run_case(args.case, seed=int(args.seed), max_epochs=int(args.max_epochs), force=bool(args.force))


if __name__ == "__main__":
    main()
