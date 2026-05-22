from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = (
    PROJECT_ROOT
    / "runtime"
    / "reports"
    / "sapo_final_pre_delivery_suite_20260510"
    / "datasets"
    / "clean_pm10_decoder_proxy.parquet"
)
DEFAULT_OFFICIAL_SUMMARY = (
    PROJECT_ROOT / "runtime" / "reports" / "sapo_final_pre_delivery_suite_20260510" / "cv_hpo_summary.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "sapo_input_window_analysis_20260522"

TARGET = "PM2.5"
TARGET_MISS = "PM2.5__miss"
PM10 = "PM10"
PM10_MISS = "PM10__miss"
HORIZON = 24
LOOKBACKS = [1, 3, 6, 12, 24, 48, 72, 168]
CONTRACT_LOOKBACKS = [24, 48, 72, 168]
SELECTED_ACF_LAGS = [1, 2, 3, 6, 12, 24, 36, 48, 72, 96, 168]


def _safe_float(value: object) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _corr(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 3:
        return float("nan")
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    observed_mask: np.ndarray,
    horizons: np.ndarray | None = None,
) -> dict[str, float | int]:
    finite = observed_mask & np.isfinite(y_true) & np.isfinite(y_pred)
    y = y_true[finite].astype(float)
    pred = y_pred[finite].astype(float)
    err = pred - y
    out: dict[str, float | int] = {
        "observed_point_count": int(finite.sum()),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mbe": float(np.mean(err)),
    }
    denom = float(np.sum((y - float(np.mean(y))) ** 2))
    out["r2"] = float(1.0 - np.sum(err**2) / denom) if denom > 0 else float("nan")
    pct_mask = np.abs(y) > 1e-9
    out["mape"] = float(np.mean(np.abs(err[pct_mask] / y[pct_mask])) * 100.0) if pct_mask.any() else float("nan")
    if horizons is not None:
        hz = horizons[finite]
        for h in (1, 6, 12, 24):
            h_mask = hz == h
            out[f"h{h}_mae"] = float(np.mean(np.abs(err[h_mask]))) if h_mask.any() else float("nan")
    return out


def _split_bounds(n_rows: int, val_ratio: float = 0.15, test_ratio: float = 0.15) -> tuple[int, int, int]:
    n_test = int(n_rows * test_ratio)
    n_val = int(n_rows * val_ratio)
    train_end = n_rows - n_val - n_test
    val_end = n_rows - n_test
    return train_end, val_end, n_rows


def _origins(split_start: int, split_end: int, max_lookback: int, horizon: int, stride: int = 1) -> np.ndarray:
    start = split_start + max_lookback - 1
    stop = split_end - horizon
    if stop <= start:
        return np.array([], dtype=np.int64)
    return np.arange(start, stop, stride, dtype=np.int64)


def _target_indices(origins: np.ndarray, horizon: int = HORIZON) -> tuple[np.ndarray, np.ndarray]:
    h = np.arange(1, horizon + 1, dtype=np.int64)
    idx = origins[:, None] + h[None, :]
    horizons = np.broadcast_to(h[None, :], idx.shape)
    return idx.reshape(-1), horizons.reshape(-1)


def _time_columns(df: pd.DataFrame) -> list[str]:
    prefixes = ("sin_", "cos_")
    exact = {"hour", "day_of_week", "month"}
    return [
        col
        for col in df.columns
        if col in exact or any(col.startswith(prefix) for prefix in prefixes)
    ]


def _load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["Data e Hora"] = pd.to_datetime(df["Data e Hora"])
    return df.sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)


def _autocorrelation(df: pd.DataFrame, max_lag: int = 168) -> pd.DataFrame:
    y = df[TARGET].to_numpy(dtype=float)
    y_obs = (df[TARGET_MISS].to_numpy(dtype=float) == 0.0) & np.isfinite(y)
    pm10 = df[PM10].to_numpy(dtype=float) if PM10 in df else None
    pm10_obs = (
        (df[PM10_MISS].to_numpy(dtype=float) == 0.0) & np.isfinite(pm10)
        if pm10 is not None and PM10_MISS in df
        else None
    )
    rows = []
    for lag in range(1, max_lag + 1):
        rows.append(
            {
                "lag_h": lag,
                "pm25_acf_observed": _corr(y[lag:], y[:-lag], y_obs[lag:] & y_obs[:-lag]),
                "pm25_pair_count": int((y_obs[lag:] & y_obs[:-lag]).sum()),
                "pm10_acf_observed": (
                    _corr(pm10[lag:], pm10[:-lag], pm10_obs[lag:] & pm10_obs[:-lag])
                    if pm10 is not None and pm10_obs is not None
                    else float("nan")
                ),
                "pm10_pair_count": (
                    int((pm10_obs[lag:] & pm10_obs[:-lag]).sum())
                    if pm10_obs is not None
                    else 0
                ),
            }
        )
    return pd.DataFrame(rows)


def _future_correlation_by_source_age(df: pd.DataFrame, max_age: int = 168) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = df[TARGET].to_numpy(dtype=float)
    obs = (df[TARGET_MISS].to_numpy(dtype=float) == 0.0) & np.isfinite(y)
    origins = np.arange(max_age, len(df) - HORIZON, dtype=np.int64)
    rows = []
    for age in range(0, max_age + 1):
        source_idx = origins - age
        corr_values = []
        pair_counts = []
        for h in range(1, HORIZON + 1):
            target_idx = origins + h
            mask = obs[source_idx] & obs[target_idx]
            corr_values.append(_corr(y[target_idx], y[source_idx], mask))
            pair_counts.append(int(mask.sum()))
        finite_corr = np.asarray([v for v in corr_values if math.isfinite(v)], dtype=float)
        rows.append(
            {
                "source_age_h": age,
                "mean_corr_h1_h24": float(np.mean(finite_corr)) if len(finite_corr) else float("nan"),
                "mean_abs_corr_h1_h24": float(np.mean(np.abs(finite_corr))) if len(finite_corr) else float("nan"),
                "max_corr": float(np.max(finite_corr)) if len(finite_corr) else float("nan"),
                "min_corr": float(np.min(finite_corr)) if len(finite_corr) else float("nan"),
                "mean_pair_count": float(np.mean(pair_counts)),
            }
        )
    corr_df = pd.DataFrame(rows)
    buckets = [
        ("0-5h", 0, 5),
        ("6-23h", 6, 23),
        ("24-47h", 24, 47),
        ("48-71h", 48, 71),
        ("72-167h", 72, 167),
        ("168h", 168, 168),
    ]
    bucket_rows = []
    for name, lo, hi in buckets:
        d = corr_df[(corr_df["source_age_h"] >= lo) & (corr_df["source_age_h"] <= hi)]
        bucket_rows.append(
            {
                "source_age_bucket": name,
                "start_age_h": lo,
                "end_age_h": hi,
                "mean_corr_h1_h24": float(d["mean_corr_h1_h24"].mean()),
                "mean_abs_corr_h1_h24": float(d["mean_abs_corr_h1_h24"].mean()),
            }
        )
    return corr_df, pd.DataFrame(bucket_rows)


def _evaluate_naive_baselines(df: pd.DataFrame, test_origins: np.ndarray) -> pd.DataFrame:
    y = df[TARGET].to_numpy(dtype=float)
    obs = df[TARGET_MISS].to_numpy(dtype=float) == 0.0
    target_idx, horizons = _target_indices(test_origins)
    y_true = y[target_idx]
    target_obs = obs[target_idx]

    rows = []

    def add_row(name: str, pred_matrix: np.ndarray) -> None:
        pred = pred_matrix.reshape(-1)
        rows.append({"name": name, **_metrics(y_true, pred, target_obs, horizons)})

    repeated_current = np.repeat(y[test_origins][:, None], HORIZON, axis=1)
    add_row("persistence_y_t", repeated_current)

    h = np.arange(1, HORIZON + 1, dtype=np.int64)
    lag24_idx = test_origins[:, None] + h[None, :] - 24
    lag48_idx = test_origins[:, None] + h[None, :] - 48
    lag72_idx = test_origins[:, None] + h[None, :] - 72
    add_row("seasonal_y_t_minus_24", y[lag24_idx])
    add_row("seasonal_y_t_minus_48", y[lag48_idx])
    add_row("seasonal_avg_24_48", (y[lag24_idx] + y[lag48_idx]) / 2.0)
    add_row("seasonal_avg_24_48_72", (y[lag24_idx] + y[lag48_idx] + y[lag72_idx]) / 3.0)

    for lookback in LOOKBACKS:
        history_idx = test_origins[:, None] - np.arange(lookback, dtype=np.int64)[None, :]
        mean_history = np.mean(y[history_idx], axis=1)
        add_row(f"moving_avg_{lookback}h", np.repeat(mean_history[:, None], HORIZON, axis=1))

    out = pd.DataFrame(rows)
    ref_mae = float(out.loc[out["name"] == "persistence_y_t", "mae"].iloc[0])
    out["skill_mae_vs_persistence"] = 1.0 - out["mae"] / ref_mae
    return out.sort_values("mae").reset_index(drop=True)


def _feature_matrix(
    df: pd.DataFrame,
    origins: np.ndarray,
    lookback: int,
    time_cols: list[str],
    variant: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    target_idx, horizons = _target_indices(origins)
    history_idx = origins[:, None] - np.arange(lookback, dtype=np.int64)[None, :]

    feature_names: list[str] = []
    y = df[TARGET].to_numpy(dtype=np.float32)
    y_miss = df[TARGET_MISS].to_numpy(dtype=np.float32)
    parts = [y[history_idx], y_miss[history_idx]]
    feature_names.extend([f"pm25_lag_{lag}h" for lag in range(lookback)])
    feature_names.extend([f"pm25_miss_lag_{lag}h" for lag in range(lookback)])

    if variant == "pm25_pm10_contract":
        pm10 = df[PM10].to_numpy(dtype=np.float32)
        pm10_miss = df[PM10_MISS].to_numpy(dtype=np.float32)
        parts.extend([pm10[history_idx], pm10_miss[history_idx]])
        feature_names.extend([f"pm10_lag_{lag}h" for lag in range(lookback)])
        feature_names.extend([f"pm10_miss_lag_{lag}h" for lag in range(lookback)])

    history = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    x_parts = [np.repeat(history, HORIZON, axis=0)]

    time_values = df[time_cols].to_numpy(dtype=np.float32)
    x_parts.append(time_values[target_idx])
    feature_names.extend([f"target_{col}" for col in time_cols])

    if variant == "pm25_pm10_contract":
        decoder_cols = [col for col in ["PM10_proxy_exante", "PM10_trend_exante"] if col in df.columns]
        decoder_values = df[decoder_cols].to_numpy(dtype=np.float32)
        x_parts.append(decoder_values[target_idx])
        feature_names.extend([f"target_{col}" for col in decoder_cols])

    h = horizons.astype(np.float32)
    horizon_features = np.column_stack(
        [
            h / float(HORIZON),
            np.sin(2.0 * np.pi * h / float(HORIZON)),
            np.cos(2.0 * np.pi * h / float(HORIZON)),
        ]
    ).astype(np.float32, copy=False)
    x_parts.append(horizon_features)
    feature_names.extend(["horizon_norm", "horizon_sin_24", "horizon_cos_24"])

    x = np.concatenate(x_parts, axis=1).astype(np.float32, copy=False)
    y_target = df[TARGET].to_numpy(dtype=np.float32)[target_idx]
    observed = df[TARGET_MISS].to_numpy(dtype=np.float32)[target_idx] == 0.0
    return x, y_target, observed, feature_names


def _fit_ridge_sweep(
    df: pd.DataFrame,
    train_origins: np.ndarray,
    test_origins: np.ndarray,
    time_cols: list[str],
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    coef_rows = []
    variants = [
        ("pm25_time", LOOKBACKS),
        ("pm25_pm10_contract", CONTRACT_LOOKBACKS),
    ]
    for variant, lookbacks in variants:
        for lookback in lookbacks:
            x_train, y_train, train_obs, feature_names = _feature_matrix(
                df, train_origins, lookback, time_cols, variant
            )
            x_test, y_test, test_obs, _ = _feature_matrix(df, test_origins, lookback, time_cols, variant)

            model = make_pipeline(
                StandardScaler(copy=False),
                Ridge(alpha=10.0, solver="lsqr", fit_intercept=True),
            )
            model.fit(x_train[train_obs], y_train[train_obs])
            pred = model.predict(x_test)
            _, horizons = _target_indices(test_origins)
            row = {
                "model": f"ridge_{variant}",
                "lookback_h": lookback,
                "train_stride": int(max(1, train_origins[1] - train_origins[0])) if len(train_origins) > 1 else 0,
                "train_observed_points": int(train_obs.sum()),
                "test_window_count": int(len(test_origins)),
                **_metrics(y_test, pred, test_obs, horizons),
            }
            rows.append(row)

            if variant == "pm25_time" and lookback == max(LOOKBACKS):
                ridge = model.named_steps["ridge"]
                for name, coef in zip(feature_names, ridge.coef_):
                    if name.startswith("pm25_lag_"):
                        coef_rows.append({"feature": name, "standardized_coef": float(coef)})

            del x_train, y_train, train_obs, x_test, y_test, test_obs, pred, model
            gc.collect()

    model_df = pd.DataFrame(rows).sort_values(["model", "lookback_h"]).reset_index(drop=True)
    coef_df = pd.DataFrame(coef_rows)
    if not coef_df.empty:
        coef_df["abs_standardized_coef"] = coef_df["standardized_coef"].abs()
        coef_df["lag_h"] = coef_df["feature"].str.extract(r"pm25_lag_(\d+)h").astype(int)
        coef_df = coef_df.sort_values("abs_standardized_coef", ascending=False).reset_index(drop=True)
        coef_df.to_csv(output_dir / "ridge_pm25_time_168h_lag_coefficients.csv", index=False)
    return model_df, coef_df


def _official_context(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out = {}
    name_map = {
        "cv_hpo_lstm_direct_clean_pm10": "official_lstm_direct_mae",
        "cv_hpo_xgboost_clean_pm10": "official_xgboost_mae",
        "cv_hpo_weighted_l1_clean_pm10": "official_weighted_l1_mae",
    }
    for source_name, key in name_map.items():
        row = df[df["name"] == source_name]
        if not row.empty:
            value = _safe_float(row["test/overall_mae"].iloc[0])
            if value is not None:
                out[key] = value
    return out


def _plot_outputs(acf_df: pd.DataFrame, naive_df: pd.DataFrame, model_df: pd.DataFrame, output_dir: Path) -> None:
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.plot(acf_df["lag_h"], acf_df["pm25_acf_observed"], color="#1f77b4", linewidth=1.8, label="PM2.5")
    for lag in (24, 48, 168):
        ax.axvline(lag, color="#666666", linewidth=0.8, linestyle="--")
        ax.text(lag + 1, 0.05, f"{lag}h", rotation=90, va="bottom", fontsize=8)
    ax.set_title("Autocorrelacao observada de PM2.5 em Sapo")
    ax.set_xlabel("Defasagem (h)")
    ax.set_ylabel("Correlacao")
    ax.grid(True, alpha=0.25)
    ax.set_ylim(-0.05, 1.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "sapo_pm25_autocorrelation.png", dpi=180)
    fig.savefig(fig_dir / "sapo_pm25_autocorrelation.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    mov = naive_df[naive_df["name"].str.startswith("moving_avg_")].copy()
    mov["lookback_h"] = mov["name"].str.extract(r"moving_avg_(\d+)h").astype(int)
    ax.plot(mov["lookback_h"], mov["mae"], marker="o", label="Media movel historica", color="#777777")
    for model_name, d in model_df.groupby("model"):
        label = "Ridge PM2.5+tempo" if model_name == "ridge_pm25_time" else "Ridge contrato PM10 causal"
        ax.plot(d["lookback_h"], d["mae"], marker="o", label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(LOOKBACKS)
    ax.set_xticklabels([str(v) for v in LOOKBACKS])
    ax.set_xlabel("Historico usado (h)")
    ax.set_ylabel("MAE no teste")
    ax.set_title("Efeito do tamanho da janela historica")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "sapo_lookback_mae.png", dpi=180)
    fig.savefig(fig_dir / "sapo_lookback_mae.pdf")
    plt.close(fig)


def _write_summary(
    output_dir: Path,
    df: pd.DataFrame,
    acf_df: pd.DataFrame,
    future_bucket_df: pd.DataFrame,
    naive_df: pd.DataFrame,
    model_df: pd.DataFrame,
    coef_df: pd.DataFrame,
    official: dict[str, float],
) -> None:
    selected_acf = acf_df[acf_df["lag_h"].isin(SELECTED_ACF_LAGS)].copy()
    best_naive = naive_df.iloc[0].to_dict()
    pm25_model = model_df[model_df["model"] == "ridge_pm25_time"].set_index("lookback_h")
    contract_model = model_df[model_df["model"] == "ridge_pm25_pm10_contract"].set_index("lookback_h")
    top_lags = coef_df.head(12).to_dict(orient="records") if not coef_df.empty else []

    def mae_at(table: pd.DataFrame, lookback: int) -> float:
        return float(table.loc[lookback, "mae"])

    summary = {
        "dataset_path": str(DEFAULT_DATASET),
        "rows": int(len(df)),
        "min_date": str(df["Data e Hora"].min()),
        "max_date": str(df["Data e Hora"].max()),
        "pm25_missing_pct": float(df[TARGET_MISS].mean() * 100.0),
        "selected_acf": selected_acf.to_dict(orient="records"),
        "future_correlation_buckets": future_bucket_df.to_dict(orient="records"),
        "best_naive": best_naive,
        "ridge_pm25_time_mae_24h": mae_at(pm25_model, 24),
        "ridge_pm25_time_mae_48h": mae_at(pm25_model, 48),
        "ridge_pm25_time_mae_168h": mae_at(pm25_model, 168),
        "ridge_contract_mae_24h": mae_at(contract_model, 24),
        "ridge_contract_mae_48h": mae_at(contract_model, 48),
        "ridge_contract_mae_168h": mae_at(contract_model, 168),
        "top_ridge_pm25_lags_168h": top_lags,
        **official,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    acf_lookup = selected_acf.set_index("lag_h")["pm25_acf_observed"].to_dict()
    pm25_delta_48_vs_24 = mae_at(pm25_model, 48) - mae_at(pm25_model, 24)
    pm25_delta_168_vs_48 = mae_at(pm25_model, 168) - mae_at(pm25_model, 48)
    contract_delta_48_vs_24 = mae_at(contract_model, 48) - mae_at(contract_model, 24)
    contract_delta_168_vs_48 = mae_at(contract_model, 168) - mae_at(contract_model, 48)

    lines = [
        "# Analise de janela de entrada em Sapo",
        "",
        "Esta analise usa o artefato final `clean_pm10_decoder_proxy` da suite de 2026-05-10 e avalia apenas alvos originalmente observados, conforme a mascara `PM2.5__miss`.",
        "",
        "## Principais numeros",
        "",
        f"- Periodo analisado: {df['Data e Hora'].min()} a {df['Data e Hora'].max()}, com {len(df):,} linhas horarias.",
        f"- Autocorrelacao observada de PM2.5: 1h={acf_lookup.get(1, float('nan')):.3f}, 24h={acf_lookup.get(24, float('nan')):.3f}, 48h={acf_lookup.get(48, float('nan')):.3f}, 168h={acf_lookup.get(168, float('nan')):.3f}.",
        f"- Melhor baseline simples nesta comparacao comum: `{best_naive['name']}`, MAE={best_naive['mae']:.4f}.",
        f"- Ridge PM2.5+tempo: 24h={mae_at(pm25_model, 24):.4f}, 48h={mae_at(pm25_model, 48):.4f}, 168h={mae_at(pm25_model, 168):.4f}.",
        f"- Ridge com PM10 causal do contrato: 24h={mae_at(contract_model, 24):.4f}, 48h={mae_at(contract_model, 48):.4f}, 168h={mae_at(contract_model, 168):.4f}.",
    ]
    if "official_lstm_direct_mae" in official:
        lines.append(f"- Referencia oficial LSTM direta 48->24: MAE={official['official_lstm_direct_mae']:.4f}.")
    lines.extend(
        [
            "",
            "## Leitura",
            "",
            "A serie tem persistencia horaria forte e repeticao diaria relevante. O ganho maior aparece ao sair de poucas horas para uma janela que cobre o ciclo diario completo. No modelo linear com apenas PM2.5 passado e tempo, 48h ficou "
            f"{pm25_delta_48_vs_24:.4f} MAE acima de 24h, e 168h ficou {pm25_delta_168_vs_48:.4f} MAE acima de 48h.",
            "",
            "Quando se adiciona o PM10 causal do contrato, a ampliacao da janela tambem nao melhorou de forma monotona: 48h ficou "
            f"{contract_delta_48_vs_24:.4f} MAE acima de 24h, e 168h ficou {contract_delta_168_vs_48:.4f} MAE acima de 48h.",
            "",
            "Conclusao pratica: 24 horas ja capturam a maior parte do sinal de persistencia diaria; 48 horas sao uma escolha defensavel porque permitem usar dois ciclos diarios e lags 24/48 no mesmo protocolo. Nesta evidencia simples, nao ha sinal forte de que uma janela semanal de 168 horas seja necessaria para obter boa previsao no protocolo final.",
            "",
            "## Texto curto para o TCC",
            "",
            "A escolha de 48 horas de entrada nao foi tratada apenas como uma convencao arbitraria. A analise de persistencia no artefato final de Sapo mostrou autocorrelacao elevada em uma hora e repeticao diaria ainda relevante em 24 horas, enquanto a informacao adicional depois de dois ciclos diarios apresentou ganho marginal menor em modelos tabulares leves. Em particular, uma janela de 24 horas ja captura a maior parte do padrao diario, mas a janela de 48 horas preserva dois ciclos completos e permite explorar defasagens de 24 e 48 horas sob o mesmo contrato causal. Assim, o protocolo 48 -> 24 foi mantido como compromisso entre disponibilidade informacional, custo computacional e comparabilidade entre arquiteturas; os resultados nao indicaram necessidade de ampliar a entrada para uma semana completa como configuracao principal.",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = _load_dataset(Path(args.dataset))
    train_end, val_end, n_rows = _split_bounds(len(df))
    max_lookback = max(LOOKBACKS)
    train_origins = _origins(0, train_end, max_lookback, HORIZON, stride=args.train_stride)
    test_origins = _origins(val_end, n_rows, max_lookback, HORIZON, stride=1)
    time_cols = _time_columns(df)

    acf_df = _autocorrelation(df, max_lag=max_lookback)
    acf_df.to_csv(output_dir / "autocorrelation_1h_168h.csv", index=False)
    acf_df[acf_df["lag_h"].isin(SELECTED_ACF_LAGS)].to_csv(
        output_dir / "autocorrelation_selected_lags.csv", index=False
    )

    future_corr_df, future_bucket_df = _future_correlation_by_source_age(df, max_age=max_lookback)
    future_corr_df.to_csv(output_dir / "future_correlation_by_source_age.csv", index=False)
    future_bucket_df.to_csv(output_dir / "future_correlation_age_buckets.csv", index=False)

    naive_df = _evaluate_naive_baselines(df, test_origins)
    naive_df.to_csv(output_dir / "naive_lookback_baselines.csv", index=False)

    model_df, coef_df = _fit_ridge_sweep(df, train_origins, test_origins, time_cols, output_dir)
    model_df.to_csv(output_dir / "ridge_lookback_sweep.csv", index=False)

    official = _official_context(Path(args.official_summary))
    _plot_outputs(acf_df, naive_df, model_df, output_dir)
    _write_summary(output_dir, df, acf_df, future_bucket_df, naive_df, model_df, coef_df, official)

    manifest = {
        "dataset": str(Path(args.dataset)),
        "output_dir": str(output_dir),
        "train_stride": int(args.train_stride),
        "train_rows_end_index": int(train_end),
        "val_rows_end_index": int(val_end),
        "test_rows_end_index": int(n_rows),
        "common_max_lookback_h": int(max_lookback),
        "horizon_h": int(HORIZON),
        "train_origin_count": int(len(train_origins)),
        "test_origin_count": int(len(test_origins)),
        "time_columns": time_cols,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Sapo input-window persistence and forecast skill.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--official-summary", default=str(DEFAULT_OFFICIAL_SUMMARY))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--train-stride", type=int, default=4)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
