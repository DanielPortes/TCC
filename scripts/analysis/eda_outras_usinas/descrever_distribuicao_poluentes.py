#!/usr/bin/env python3
"""Describe pollutant distributions per station."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared import (
    DATE_COL,
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_ROOT,
    POLLUTANT_COLS,
    StationFile,
    common_arg_parser,
    ensure_dir,
    finite_or_nan,
    hourly_numeric_frame,
    limit_station_files,
    list_station_files,
    print_progress,
    read_station_csv,
    safe_quantile,
    save_no_data_plot,
    station_identity,
    write_csv,
)


EDA_NAME = "distribuicao_poluentes"
PLOT_POLLUANTS = ["PM2.5", "PM10"]


def _distribution_row(identity: dict[str, str], variable: str, series: pd.Series, expected_hours: int) -> dict[str, object]:
    values = series.dropna()
    observed = int(len(values))
    coverage_pct = observed * 100.0 / expected_hours if expected_hours else np.nan
    return {
        **identity,
        "variavel": variable,
        "horas_esperadas_periodo": int(expected_hours),
        "horas_observadas": observed,
        "cobertura_pct": finite_or_nan(coverage_pct),
        "media": finite_or_nan(values.mean()) if observed else np.nan,
        "desvio_padrao": finite_or_nan(values.std()) if observed > 1 else np.nan,
        "minimo": finite_or_nan(values.min()) if observed else np.nan,
        "p10": safe_quantile(values, 0.10),
        "p25": safe_quantile(values, 0.25),
        "mediana": safe_quantile(values, 0.50),
        "p75": safe_quantile(values, 0.75),
        "p90": safe_quantile(values, 0.90),
        "p95": safe_quantile(values, 0.95),
        "p99": safe_quantile(values, 0.99),
        "maximo": finite_or_nan(values.max()) if observed else np.nan,
        "zeros": int((values == 0).sum()) if observed else 0,
        "negativos": int((values < 0).sum()) if observed else 0,
        "assimetria": finite_or_nan(values.skew()) if observed > 2 else np.nan,
    }


def _histogram_plot(
    hourly: pd.DataFrame,
    variable: str,
    station_file: StationFile,
    label: str,
    plots_dir: Path,
) -> None:
    file_variable = variable.lower().replace(".", "").replace(" ", "_")
    path = plots_dir / f"{station_file.slug}__{file_variable}_histograma_distribuicao.png"
    if hourly.empty or variable not in hourly.columns:
        save_no_data_plot(path, f"Distribuicao de {variable} - {label}", f"{variable} ausente no arquivo.")
        return

    values = hourly[variable].dropna()
    if values.empty:
        save_no_data_plot(path, f"Distribuicao de {variable} - {label}", f"Sem valores observados para {variable}.")
        return

    bins = min(60, max(10, int(np.sqrt(len(values)))))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(values, bins=bins, color="#6366f1", edgecolor="white", alpha=0.9)
    ax.axvline(values.median(), color="#111827", linestyle="--", linewidth=1.5, label=f"mediana={values.median():.2f}")
    ax.axvline(values.quantile(0.95), color="#ef4444", linestyle=":", linewidth=1.8, label=f"p95={values.quantile(0.95):.2f}")
    ax.set_title(f"Distribuicao de {variable} - {label}")
    ax.set_xlabel(variable)
    ax.set_ylabel("Horas observadas")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze_station(station_file: StationFile, output_dir: Path, make_plots: bool = False) -> list[dict[str, object]]:
    df, _ = read_station_csv(station_file.path, columns=[DATE_COL, *POLLUTANT_COLS])
    identity = station_identity(df, station_file)
    hourly = hourly_numeric_frame(df, POLLUTANT_COLS)
    expected_hours = int(len(hourly))

    rows = []
    for variable in POLLUTANT_COLS:
        if not hourly.empty and variable in hourly.columns:
            series = hourly[variable]
        else:
            series = pd.Series(dtype=float)
        rows.append(_distribution_row(identity, variable, series, expected_hours))

    if make_plots:
        plots_dir = ensure_dir(output_dir / "plots")
        for variable in PLOT_POLLUANTS:
            _histogram_plot(hourly, variable, station_file, identity["rotulo"], plots_dir)

    return rows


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

    rows: list[dict[str, object]] = []
    for index, station_file in enumerate(files, start=1):
        print_progress(EDA_NAME, index, len(files), station_file.path.name)
        rows.extend(analyze_station(station_file, output_dir, make_plots))

    paths = {"estatisticas": output_dir / "estacao_poluente_estatisticas.csv"}
    write_csv(pd.DataFrame(rows), paths["estatisticas"])
    return paths


def main() -> None:
    parser = common_arg_parser("Descreve distribuicoes de poluentes em data/OUTRAS_USINAS.")
    args = parser.parse_args()
    run(args.input_dir, args.output_root, args.station_glob, args.max_stations, args.make_static_plots)


if __name__ == "__main__":
    main()
