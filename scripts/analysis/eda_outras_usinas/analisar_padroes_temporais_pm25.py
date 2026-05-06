#!/usr/bin/env python3
"""Analyze hourly, weekly, and monthly PM2.5 temporal patterns per station."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared import (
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
    print_progress,
    read_station_csv,
    safe_quantile,
    save_no_data_plot,
    station_identity,
    write_csv,
)


EDA_NAME = "padroes_temporais_pm25"
TARGET_COL = "PM2.5"


def _profile_rows(identity: dict[str, str], values: pd.Series, groups: pd.Index, period_name: str, expected_values: list[int]) -> list[dict[str, object]]:
    rows = []
    for group_value in expected_values:
        selected = values[groups == group_value].dropna()
        observed = int(len(selected))
        rows.append(
            {
                **identity,
                "periodicidade": period_name,
                "valor_periodo": group_value,
                "horas_observadas": observed,
                "media": finite_or_nan(selected.mean()) if observed else np.nan,
                "mediana": safe_quantile(selected, 0.50),
                "p90": safe_quantile(selected, 0.90),
                "p95": safe_quantile(selected, 0.95),
            }
        )
    return rows


def _line_profile_plot(
    rows: list[dict[str, object]],
    station_file: StationFile,
    label: str,
    period_name: str,
    x_label: str,
    output_path: Path,
) -> None:
    if not rows or all(int(row["horas_observadas"]) == 0 for row in rows):
        save_no_data_plot(output_path, f"Perfil {period_name} de PM2.5 - {label}", "Sem PM2.5 observado.")
        return

    x = [int(row["valor_periodo"]) for row in rows]
    mean = [float(row["media"]) if pd.notna(row["media"]) else np.nan for row in rows]
    median = [float(row["mediana"]) if pd.notna(row["mediana"]) else np.nan for row in rows]
    p90 = [float(row["p90"]) if pd.notna(row["p90"]) else np.nan for row in rows]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(x, mean, marker="o", linewidth=1.8, label="media", color="#2563eb")
    ax.plot(x, median, marker="s", linewidth=1.6, label="mediana", color="#16a34a")
    ax.plot(x, p90, marker="^", linewidth=1.3, label="p90", color="#f97316")
    ax.set_title(f"Perfil {period_name} de PM2.5 - {label}")
    ax.set_xlabel(x_label)
    ax.set_ylabel("PM2.5")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def analyze_station(
    station_file: StationFile,
    output_dir: Path,
    make_plots: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    df, _ = read_station_csv(station_file.path, columns=[DATE_COL, TARGET_COL])
    identity = station_identity(df, station_file)
    hourly = hourly_numeric_frame(df, [TARGET_COL])

    if hourly.empty or TARGET_COL not in hourly.columns:
        if make_plots:
            plots_dir = ensure_dir(output_dir / "plots")
            for suffix, title in [
                ("perfil_horario", "horario"),
                ("perfil_semanal", "semanal"),
                ("perfil_mensal", "mensal"),
            ]:
                save_no_data_plot(
                    plots_dir / f"{station_file.slug}__pm25_{suffix}.png",
                    f"Perfil {title} de PM2.5 - {identity['rotulo']}",
                    "PM2.5 ausente no arquivo.",
                )
        return [], [], []

    values = hourly[TARGET_COL]
    hourly_rows = _profile_rows(identity, values, pd.Index(hourly.index.hour), "hora_do_dia", list(range(24)))
    weekly_rows = _profile_rows(identity, values, pd.Index(hourly.index.dayofweek), "dia_da_semana", list(range(7)))
    monthly_rows = _profile_rows(identity, values, pd.Index(hourly.index.month), "mes_do_ano", list(range(1, 13)))

    if make_plots:
        plots_dir = ensure_dir(output_dir / "plots")
        _line_profile_plot(
            hourly_rows,
            station_file,
            identity["rotulo"],
            "horario",
            "Hora do dia",
            plots_dir / f"{station_file.slug}__pm25_perfil_horario.png",
        )
        _line_profile_plot(
            weekly_rows,
            station_file,
            identity["rotulo"],
            "semanal",
            "Dia da semana (0=segunda)",
            plots_dir / f"{station_file.slug}__pm25_perfil_semanal.png",
        )
        _line_profile_plot(
            monthly_rows,
            station_file,
            identity["rotulo"],
            "mensal",
            "Mes",
            plots_dir / f"{station_file.slug}__pm25_perfil_mensal.png",
        )

    return hourly_rows, weekly_rows, monthly_rows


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

    hourly_rows: list[dict[str, object]] = []
    weekly_rows: list[dict[str, object]] = []
    monthly_rows: list[dict[str, object]] = []
    for index, station_file in enumerate(files, start=1):
        print_progress(EDA_NAME, index, len(files), station_file.path.name)
        station_hourly, station_weekly, station_monthly = analyze_station(station_file, output_dir, make_plots)
        hourly_rows.extend(station_hourly)
        weekly_rows.extend(station_weekly)
        monthly_rows.extend(station_monthly)

    paths = {
        "perfil_horario": output_dir / "estacao_pm25_perfil_horario.csv",
        "perfil_semanal": output_dir / "estacao_pm25_perfil_semanal.csv",
        "perfil_mensal": output_dir / "estacao_pm25_perfil_mensal.csv",
    }
    write_csv(pd.DataFrame(hourly_rows), paths["perfil_horario"])
    write_csv(pd.DataFrame(weekly_rows), paths["perfil_semanal"])
    write_csv(pd.DataFrame(monthly_rows), paths["perfil_mensal"])
    return paths


def main() -> None:
    parser = common_arg_parser("Analisa padroes temporais de PM2.5 em data/OUTRAS_USINAS.")
    args = parser.parse_args()
    run(args.input_dir, args.output_root, args.station_glob, args.max_stations, args.make_static_plots)


if __name__ == "__main__":
    main()
