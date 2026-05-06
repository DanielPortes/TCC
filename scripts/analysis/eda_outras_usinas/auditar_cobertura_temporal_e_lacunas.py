#!/usr/bin/env python3
"""Audit temporal coverage, missing timestamps, and long gaps per station."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared import (
    CRITICAL_COLS,
    DATE_COL,
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_ROOT,
    StationFile,
    common_arg_parser,
    ensure_dir,
    finite_or_nan,
    hourly_numeric_frame,
    limit_station_files,
    list_station_files,
    measurement_columns,
    print_progress,
    read_station_csv,
    save_no_data_plot,
    split_nan_runs,
    station_identity,
    write_csv,
)


EDA_NAME = "cobertura_temporal_e_lacunas"
TARGET_COL = "PM2.5"


def _availability_by_year_plot(hourly: pd.DataFrame, station_file: StationFile, label: str, plots_dir: Path) -> None:
    path = plots_dir / f"{station_file.slug}__pm25_cobertura_anual.png"
    if hourly.empty or TARGET_COL not in hourly.columns:
        save_no_data_plot(path, f"Cobertura anual de PM2.5 - {label}", "PM2.5 ausente no arquivo.")
        return

    yearly = hourly[TARGET_COL].notna().groupby(hourly.index.year).mean().mul(100.0)
    if yearly.empty:
        save_no_data_plot(path, f"Cobertura anual de PM2.5 - {label}", "Sem periodo horario valido.")
        return

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(yearly.index.astype(str), yearly.values, color="#3b82f6")
    ax.set_title(f"Cobertura anual de PM2.5 - {label}")
    ax.set_xlabel("Ano")
    ax.set_ylabel("Horas com PM2.5 observado (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _critical_coverage_plot(variable_rows: list[dict[str, object]], station_file: StationFile, label: str, plots_dir: Path) -> None:
    path = plots_dir / f"{station_file.slug}__variaveis_criticas_cobertura.png"
    by_col = {str(row["variavel"]): float(row["cobertura_pct"]) for row in variable_rows}
    values = [by_col.get(col, 0.0) for col in CRITICAL_COLS]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.barh(CRITICAL_COLS, values, color="#10b981")
    ax.set_title(f"Cobertura de variaveis criticas - {label}")
    ax.set_xlabel("Horas observadas (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _gap_rows(hourly: pd.DataFrame, identity: dict[str, str], min_gap_hours: int = 24) -> list[dict[str, object]]:
    if hourly.empty or TARGET_COL not in hourly.columns:
        return []
    rows = []
    for start, end, hours in split_nan_runs(hourly[TARGET_COL].isna()):
        if hours < min_gap_hours:
            continue
        rows.append(
            {
                **identity,
                "variavel": TARGET_COL,
                "inicio_lacuna": start,
                "fim_lacuna": end,
                "duracao_horas": hours,
                "duracao_dias": hours / 24.0,
            }
        )
    rows.sort(key=lambda row: int(row["duracao_horas"]), reverse=True)
    return rows


def analyze_station(
    station_file: StationFile,
    output_dir: Path,
    make_plots: bool = False,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    df, load_metadata = read_station_csv(station_file.path)
    identity = station_identity(df, station_file)
    cols = measurement_columns(df)
    hourly = hourly_numeric_frame(df, cols)

    expected_hours = int(len(hourly))
    observed_timestamps = int(df[DATE_COL].nunique()) if DATE_COL in df.columns else 0
    duplicate_timestamps = int(load_metadata["duplicate_timestamps"])

    target_valid = int(hourly[TARGET_COL].notna().sum()) if TARGET_COL in hourly.columns and not hourly.empty else 0
    target_coverage = target_valid * 100.0 / expected_hours if expected_hours else np.nan

    target_runs = split_nan_runs(hourly[TARGET_COL].isna()) if TARGET_COL in hourly.columns and not hourly.empty else []
    max_gap = max((hours for _, _, hours in target_runs), default=0)
    big_gaps_24h = sum(1 for _, _, hours in target_runs if hours >= 24)
    big_gaps_120h = sum(1 for _, _, hours in target_runs if hours >= 120)

    summary = {
        **identity,
        "linhas_csv": int(load_metadata["raw_rows"]),
        "datas_invalidas": int(load_metadata["invalid_datetime_rows"]),
        "timestamps_distintos": observed_timestamps,
        "timestamps_duplicados": duplicate_timestamps,
        "inicio_periodo": hourly.index.min() if expected_hours else pd.NaT,
        "fim_periodo": hourly.index.max() if expected_hours else pd.NaT,
        "horas_esperadas_periodo": expected_hours,
        "pm25_horas_observadas": target_valid,
        "pm25_cobertura_pct": finite_or_nan(target_coverage),
        "pm25_lacunas_maiores_24h": int(big_gaps_24h),
        "pm25_lacunas_maiores_5d": int(big_gaps_120h),
        "pm25_maior_lacuna_horas": int(max_gap),
        "pm25_maior_lacuna_dias": max_gap / 24.0,
    }

    variable_rows: list[dict[str, object]] = []
    for col in cols:
        if hourly.empty or col not in hourly.columns:
            valid_hours = 0
            coverage_pct = np.nan
            first_valid = pd.NaT
            last_valid = pd.NaT
        else:
            valid_mask = hourly[col].notna()
            valid_hours = int(valid_mask.sum())
            coverage_pct = valid_hours * 100.0 / expected_hours if expected_hours else np.nan
            first_valid = hourly.index[valid_mask].min() if valid_hours else pd.NaT
            last_valid = hourly.index[valid_mask].max() if valid_hours else pd.NaT
        variable_rows.append(
            {
                **identity,
                "variavel": col,
                "horas_validas": valid_hours,
                "cobertura_pct": finite_or_nan(coverage_pct),
                "primeiro_valor_valido": first_valid,
                "ultimo_valor_valido": last_valid,
            }
        )

    if make_plots:
        plots_dir = ensure_dir(output_dir / "plots")
        _availability_by_year_plot(hourly, station_file, identity["rotulo"], plots_dir)
        _critical_coverage_plot(variable_rows, station_file, identity["rotulo"], plots_dir)

    return summary, variable_rows, _gap_rows(hourly, identity)


def run(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    station_glob: str = "*.csv",
    max_stations: int | None = None,
    make_plots: bool = False,
) -> dict[str, Path]:
    output_dir = ensure_dir(output_root / EDA_NAME)
    files = limit_station_files(list_station_files(input_dir, station_glob), max_stations)
    if not files:
        raise FileNotFoundError(f"Nenhum CSV encontrado em {input_dir} com glob {station_glob!r}.")

    summaries: list[dict[str, object]] = []
    variable_rows: list[dict[str, object]] = []
    gap_rows: list[dict[str, object]] = []

    for index, station_file in enumerate(files, start=1):
        print_progress(EDA_NAME, index, len(files), station_file.path.name)
        summary, station_variable_rows, station_gap_rows = analyze_station(station_file, output_dir, make_plots)
        summaries.append(summary)
        variable_rows.extend(station_variable_rows)
        gap_rows.extend(station_gap_rows)

    paths = {
        "resumo_cobertura": output_dir / "estacao_cobertura_temporal_resumo.csv",
        "cobertura_variaveis": output_dir / "estacao_variavel_cobertura.csv",
        "lacunas_pm25": output_dir / "estacao_pm25_lacunas_maiores_24h.csv",
    }
    write_csv(pd.DataFrame(summaries), paths["resumo_cobertura"])
    write_csv(pd.DataFrame(variable_rows), paths["cobertura_variaveis"])
    write_csv(pd.DataFrame(gap_rows), paths["lacunas_pm25"])
    return paths


def main() -> None:
    parser = common_arg_parser("Audita cobertura temporal e lacunas em data/OUTRAS_USINAS.")
    args = parser.parse_args()
    run(args.input_dir, args.output_root, args.station_glob, args.max_stations, args.make_static_plots)


if __name__ == "__main__":
    main()
