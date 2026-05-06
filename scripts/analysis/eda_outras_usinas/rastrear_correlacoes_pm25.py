#!/usr/bin/env python3
"""Screen pairwise correlations between PM2.5 and available variables per station."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_ROOT,
    StationFile,
    common_arg_parser,
    ensure_dir,
    hourly_numeric_frame,
    limit_station_files,
    list_station_files,
    measurement_columns,
    print_progress,
    read_station_csv,
    save_no_data_plot,
    station_identity,
    write_csv,
)


EDA_NAME = "correlacoes_pm25"
TARGET_COL = "PM2.5"
MIN_PAIRS = 30


def _correlation_rows(identity: dict[str, str], hourly: pd.DataFrame) -> list[dict[str, object]]:
    if hourly.empty or TARGET_COL not in hourly.columns:
        return []

    rows: list[dict[str, object]] = []
    target = hourly[TARGET_COL]
    for variable in hourly.columns:
        if variable == TARGET_COL:
            continue
        pair = pd.concat([target, hourly[variable]], axis=1).dropna()
        n_pairs = int(len(pair))
        pearson = np.nan
        spearman = np.nan
        if n_pairs >= MIN_PAIRS and pair[TARGET_COL].nunique() > 1 and pair[variable].nunique() > 1:
            pearson = float(pair[TARGET_COL].corr(pair[variable], method="pearson"))
            spearman = float(pair[TARGET_COL].corr(pair[variable], method="spearman"))
        rows.append(
            {
                **identity,
                "variavel": variable,
                "pares_validos": n_pairs,
                "correlacao_pearson": pearson,
                "correlacao_spearman": spearman,
                "abs_correlacao_pearson": abs(pearson) if pd.notna(pearson) else np.nan,
            }
        )
    rows.sort(
        key=lambda row: float(row["abs_correlacao_pearson"]) if pd.notna(row["abs_correlacao_pearson"]) else -1.0,
        reverse=True,
    )
    return rows


def _top_correlations_plot(rows: list[dict[str, object]], station_file: StationFile, label: str, plots_dir: Path) -> None:
    path = plots_dir / f"{station_file.slug}__pm25_top_correlacoes.png"
    usable = [row for row in rows if pd.notna(row["correlacao_pearson"]) and int(row["pares_validos"]) >= MIN_PAIRS]
    usable = usable[:12]
    if not usable:
        save_no_data_plot(
            path,
            f"Top correlacoes com PM2.5 - {label}",
            f"Sem pares suficientes para calcular correlacao (minimo {MIN_PAIRS}).",
        )
        return

    labels = [str(row["variavel"]) for row in reversed(usable)]
    values = [float(row["correlacao_pearson"]) for row in reversed(usable)]
    colors = ["#2563eb" if value >= 0 else "#dc2626" for value in values]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(labels, values, color=colors)
    ax.axvline(0, color="#111827", linewidth=1)
    ax.set_title(f"Top correlacoes de Pearson com PM2.5 - {label}")
    ax.set_xlabel("Correlacao de Pearson")
    ax.set_xlim(-1, 1)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze_station(station_file: StationFile, output_dir: Path, make_plots: bool = False) -> list[dict[str, object]]:
    df, _ = read_station_csv(station_file.path)
    identity = station_identity(df, station_file)
    cols = measurement_columns(df)
    hourly = hourly_numeric_frame(df, cols)
    rows = _correlation_rows(identity, hourly)
    if make_plots:
        _top_correlations_plot(rows, station_file, identity["rotulo"], ensure_dir(output_dir / "plots"))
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

    paths = {"correlacoes": output_dir / "estacao_pm25_correlacoes.csv"}
    write_csv(pd.DataFrame(rows), paths["correlacoes"])
    return paths


def main() -> None:
    parser = common_arg_parser("Rastreia correlacoes com PM2.5 em data/OUTRAS_USINAS.")
    args = parser.parse_args()
    run(args.input_dir, args.output_root, args.station_glob, args.max_stations, args.make_static_plots)


if __name__ == "__main__":
    main()
