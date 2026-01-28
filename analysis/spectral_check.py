import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq


def load_dataframe(file_path):
    print(f"Loading {file_path}...")
    try:
        return pd.read_parquet(file_path)
    except Exception:
        return pd.read_csv(file_path)


def pick_time_col(df, user_col=None):
    if user_col and user_col in df.columns:
        return user_col
    for candidate in ["Data e Hora", "data_hora", "datetime", "timestamp", "date"]:
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        if np.issubdtype(df[col].dtype, np.datetime64):
            return col
    return None


def infer_step_hours(dt_index):
    if len(dt_index) < 3:
        return 1.0
    dt_series = pd.Series(dt_index).dropna().sort_values().drop_duplicates()
    if len(dt_series) < 3:
        return 1.0
    deltas = dt_series.diff().dropna()
    hours = deltas.dt.total_seconds() / 3600.0
    if hours.empty:
        return 1.0
    return float(hours.median())


def to_offset(step_hours):
    if np.isclose(step_hours, 1.0, atol=0.05):
        return "h"
    freq = pd.tseries.frequencies.to_offset(pd.to_timedelta(step_hours, unit="h")).freqstr
    return freq.lower() if freq.endswith("H") else freq


def longest_nan_run(series):
    is_nan = series.isna().to_numpy()
    max_run = 0
    run = 0
    for val in is_nan:
        run = run + 1 if val else 0
        max_run = max(max_run, run)
    return int(max_run)


def acf_at_lag(values, lag):
    if lag <= 0 or lag >= len(values):
        return np.nan
    x1 = values[:-lag]
    x2 = values[lag:]
    mask = ~np.isnan(x1) & ~np.isnan(x2)
    if mask.sum() < 2:
        return np.nan
    return float(np.corrcoef(x1[mask], x2[mask])[0, 1])


def eval_naive_mae(values, horizon_steps):
    if horizon_steps <= 0 or horizon_steps >= len(values):
        return np.nan, 0
    actual = values[horizon_steps:]
    pred = values[:-horizon_steps]
    mask = ~np.isnan(actual) & ~np.isnan(pred)
    if mask.sum() == 0:
        return np.nan, 0
    return float(np.mean(np.abs(actual[mask] - pred[mask]))), int(mask.sum())


def eval_seasonal_naive(values, season_steps):
    if season_steps <= 0 or season_steps >= len(values):
        return np.nan, 0
    actual = values[season_steps:]
    pred = values[:-season_steps]
    mask = ~np.isnan(actual) & ~np.isnan(pred)
    if mask.sum() == 0:
        return np.nan, 0
    return float(np.mean(np.abs(actual[mask] - pred[mask]))), int(mask.sum())


def detrend_series(values, mode="linear"):
    if mode == "none":
        return values
    if mode == "mean":
        return values - np.nanmean(values)
    idx = np.arange(len(values))
    mask = ~np.isnan(values)
    if mask.sum() < 2:
        return values - np.nanmean(values)
    coef = np.polyfit(idx[mask], values[mask], deg=1)
    trend = np.polyval(coef, idx)
    return values - trend


def compute_spectrum(values, step_hours, top_k=10, detrend="linear"):
    values = np.asarray(values, dtype=float)
    values = detrend_series(values, mode=detrend)
    values = values - np.nanmean(values)
    n = len(values)
    window = np.hanning(n)
    yf = rfft(values * window)
    xf = rfftfreq(n, d=step_hours)
    power = np.abs(yf) ** 2
    total_power = np.sum(power)
    power_percent = 100 * power / total_power if total_power > 0 else np.zeros_like(power)
    indices = np.argsort(power)[::-1]

    rows = []
    cumulative = 0.0
    count = 0
    count_90 = None
    count_95 = None
    for idx in indices:
        freq = xf[idx]
        if freq == 0:
            continue
        count += 1
        p = power_percent[idx]
        cumulative += p
        period = 1.0 / freq if freq > 0 else np.inf
        if len(rows) < top_k:
            rows.append((period, freq, p, cumulative))
        if count_90 is None and cumulative >= 90:
            count_90 = count
        if count_95 is None and cumulative >= 95:
            count_95 = count
            break

    power_nonzero = power[power > 0]
    if power_nonzero.size > 0:
        flatness = float(np.exp(np.mean(np.log(power_nonzero))) / np.mean(power_nonzero))
    else:
        flatness = np.nan
    return {
        "rows": rows,
        "count_90": count_90,
        "count_95": count_95,
        "flatness": flatness,
    }


def print_basic_stats(series):
    values = series.values.astype(float)
    mean = np.nanmean(values)
    std = np.nanstd(values)
    p10, p50, p90 = np.nanpercentile(values, [10, 50, 90])
    print(f"PM2.5 stats -> mean: {mean:.2f}, std: {std:.2f}, p10: {p10:.2f}, p50: {p50:.2f}, p90: {p90:.2f}")
    return mean, std


def analyze_station(df, station, args, time_col, step_hours):
    print("\n" + "=" * 80)
    print(f"Station: {station}")

    data = df.copy()
    if "Estacao" in data.columns:
        data = data[data["Estacao"] == station].copy()
    data = data.sort_values(time_col)
    data[time_col] = pd.to_datetime(data[time_col], errors="coerce")
    data = data.dropna(subset=[time_col])

    series = data.set_index(time_col)[args.target].astype(float)
    series = series.sort_index()

    freq = args.freq or to_offset(step_hours)
    resampled = series.resample(freq).mean()

    missing_pct = float(resampled.isna().mean() * 100)
    max_gap = longest_nan_run(resampled)
    print(f"Period: {resampled.index.min()} -> {resampled.index.max()} | points: {len(resampled)} | freq: {freq}")
    print(f"Missing: {missing_pct:.2f}% | longest gap: {max_gap} steps")

    mean, std = print_basic_stats(resampled)

    if args.max_points and len(resampled) > args.max_points:
        resampled = resampled.iloc[-args.max_points:]
        print(f"Using last {args.max_points} points for spectral/baseline analysis.")

    filled = resampled.interpolate("linear").bfill().ffill()

    # ACF at selected lags
    print("\n--- Autocorrelation at key lags ---")
    acf_rows = []
    for lag_h in args.lags_hours:
        lag_steps = int(round(lag_h / step_hours))
        acf_val = acf_at_lag(filled.values, lag_steps)
        acf_rows.append((lag_h, lag_steps, acf_val))
        print(f"lag {lag_h:>4}h ({lag_steps:>3} steps): {acf_val: .3f}")

    # Spectrum
    spectrum = compute_spectrum(
        filled.values,
        step_hours=step_hours,
        top_k=args.top_k,
        detrend=args.detrend,
    )
    print("\n--- Top Dominant Cycles (FFT) ---")
    print(f"{'Period (h)':<15} {'Freq (1/h)':<15} {'Power (%)':<15} {'Cumulative (%)'}")
    print("-" * 60)
    for period, freq, p, cumulative in spectrum["rows"]:
        print(f"{period:<15.2f} {freq:<15.5f} {p:<15.2f} {cumulative:.2f}")
    if spectrum["count_90"] is not None:
        print(f"\n[INFO] 90% of variance captured with ~{spectrum['count_90']} frequency components.")
    if spectrum["count_95"] is not None:
        print(f"[INFO] 95% of variance captured with ~{spectrum['count_95']} frequency components.")
    print(f"[INFO] Spectral flatness: {spectrum['flatness']:.3f} (closer to 1 = noisier)")

    # Baselines
    baseline_mae_24 = np.nan
    if args.baseline:
        print("\n--- Simple Baselines (MAE) ---")
        for h in args.horizons:
            steps = int(round(h / step_hours))
            mae, n = eval_naive_mae(filled.values, steps)
            norm = mae / std if std > 0 else np.nan
            print(f"Persistence h+{h}h -> MAE: {mae:.3f} (n={n}, MAE/std={norm:.3f})")
            if np.isclose(h, 24.0, atol=0.1):
                baseline_mae_24 = mae
        for season in args.seasonal_hours:
            season_steps = int(round(season / step_hours))
            mae, n = eval_seasonal_naive(filled.values, season_steps)
            norm = mae / std if std > 0 else np.nan
            print(f"Seasonal naive ({season}h) -> MAE: {mae:.3f} (n={n}, MAE/std={norm:.3f})")

    # Guidance
    print("\n--- Forecasting Guidance ---")
    guidance = []
    if missing_pct > 5:
        guidance.append("Missingness > 5%: imputation strategy will strongly affect results.")
    if max_gap >= int(round(24 / step_hours)):
        guidance.append("Long gaps >= 24h: consider gap-aware splits or mask-aware models.")
    strong_daily = any(abs(val) >= 0.3 for lag_h, _, val in acf_rows if lag_h == 24)
    strong_weekly = any(abs(val) >= 0.3 for lag_h, _, val in acf_rows if lag_h == 168)
    if strong_daily:
        guidance.append("Strong daily seasonality: include 24h features or seasonal baseline.")
    if strong_weekly:
        guidance.append("Weekly seasonality present: include 168h harmonics or weekly lags.")
    if spectrum["flatness"] > 0.5:
        guidance.append("Spectrum is flat-ish: exogenous features (meteo) may be critical.")
    if spectrum["flatness"] <= 0.2:
        guidance.append("Energy concentrated: simpler models + seasonal features may work well.")
    if not guidance:
        guidance.append("Signal looks moderate; try baseline -> tuned seq2seq/xgboost in that order.")
    for line in guidance:
        print(f"- {line}")

    if args.plot:
        os.makedirs(args.out_dir, exist_ok=True)
        fig, ax = plt.subplots(2, 1, figsize=(11, 7))
        ax[0].plot(resampled.index, resampled.values, linewidth=0.6)
        ax[0].set_title(f"{station} PM2.5 (resampled)")
        ax[0].set_ylabel("PM2.5")

        periods = [row[0] for row in spectrum["rows"]]
        powers = [row[2] for row in spectrum["rows"]]
        ax[1].bar([str(round(p, 1)) for p in periods], powers)
        ax[1].set_title("Top Dominant Cycles (Power %)")
        ax[1].set_ylabel("Power (%)")
        ax[1].set_xlabel("Period (h)")
        fig.tight_layout()

        out_path = os.path.join(args.out_dir, f"spectral_{station}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[PLOT] Saved {out_path}")

    return {
        "station": station,
        "missing_pct": missing_pct,
        "max_gap": max_gap,
        "acf_24": next((val for lag_h, _, val in acf_rows if lag_h == 24), np.nan),
        "acf_168": next((val for lag_h, _, val in acf_rows if lag_h == 168), np.nan),
        "flatness": spectrum["flatness"],
        "baseline_mae_24": baseline_mae_24,
        "std": std,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="PM2.5 spectral + forecastability analysis")
    parser.add_argument("--file", type=str, default=None, help="Path to parquet/csv (default: latest processed parquet)")
    parser.add_argument("--station", type=str, default="all", help="Station name or 'all'")
    parser.add_argument("--target", type=str, default="PM2.5", help="Target column")
    parser.add_argument("--time-col", type=str, default=None, help="Datetime column")
    parser.add_argument("--freq", type=str, default=None, help="Resample frequency (e.g., H)")
    parser.add_argument("--horizons", type=str, default="6,12,24", help="Forecast horizons in hours")
    parser.add_argument("--seasonal-hours", type=str, default="24,168", help="Seasonal periods in hours")
    parser.add_argument("--lags-hours", type=str, default="6,12,24,168", help="ACF lags in hours")
    parser.add_argument("--baseline", action="store_true", help="Compute simple baselines")
    parser.add_argument("--plot", action="store_true", help="Save quick diagnostic plots")
    parser.add_argument("--out-dir", type=str, default="analysis/plots", help="Output dir for plots")
    parser.add_argument("--max-points", type=int, default=None, help="Use only last N points for analysis")
    parser.add_argument("--top-k", type=int, default=10, help="Top FFT components to show")
    parser.add_argument("--detrend", type=str, default="linear", choices=["none", "mean", "linear"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.freq and args.freq.upper() == "H":
        args.freq = "h"
    file_path = args.file
    if file_path is None:
        files = glob.glob("data/processed/*.parquet")
        if not files:
            print("No parquet found in data/processed.")
            sys.exit(1)
        file_path = max(files, key=os.path.getctime)

    df = load_dataframe(file_path)
    time_col = pick_time_col(df, args.time_col)
    if time_col is None:
        print("Datetime column not found. Use --time-col to specify.")
        sys.exit(1)
    if args.target not in df.columns:
        print(f"Target column '{args.target}' not found. Columns: {list(df.columns)}")
        sys.exit(1)

    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col])
    step_hours = infer_step_hours(df[time_col])
    print(f"Inferred step: ~{step_hours:.3f} hours")

    if "Estacao" in df.columns:
        all_stations = sorted(df["Estacao"].dropna().unique())
    else:
        all_stations = ["ALL"]

    if args.station.lower() == "all":
        stations = all_stations
    else:
        stations = [s.strip() for s in args.station.split(",") if s.strip()]

    args.horizons = [float(x) for x in args.horizons.split(",") if x.strip()]
    args.seasonal_hours = [float(x) for x in args.seasonal_hours.split(",") if x.strip()]
    args.lags_hours = [float(x) for x in args.lags_hours.split(",") if x.strip()]

    results = []
    for station in stations:
        if station not in all_stations and station != "ALL":
            print(f"Station '{station}' not found. Available: {all_stations}")
            continue
        result = analyze_station(df, station, args, time_col, step_hours)
        if result:
            results.append(result)

    if results:
        print("\n" + "=" * 80)
        print("Cross-Station Summary")
        for r in results:
            if r["std"] and not np.isnan(r["baseline_mae_24"]):
                mae_norm = r["baseline_mae_24"] / r["std"]
                mae_text = f"{mae_norm:.3f}"
            else:
                mae_text = "n/a (run --baseline)"
            print(
                f"{r['station']}: missing {r['missing_pct']:.2f}%, "
                f"flatness {r['flatness']:.3f}, "
                f"ACF24 {r['acf_24']:.3f}, ACF168 {r['acf_168']:.3f}, "
                f"baseline24 MAE/std {mae_text}"
            )

        print("\nEfficient next steps (practical path):")
        print("- Start with baseline (persistence + seasonal 24h) to set a floor.")
        print("- If ACF24 is strong, keep 24h harmonics/lags; if flatness > 0.5, lean on meteo features.")
        print("- Use the optimized ablation configs (fewer Optuna trials + early stopping) to iterate quickly.")
        print("- Promote the best model to full training only after it beats the baseline by a clear margin.")
