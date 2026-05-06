#!/usr/bin/env python3
"""Shared helpers for EDA scripts over data/OUTRAS_USINAS."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "OUTRAS_USINAS"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "docs" / "generated" / "eda_outras_usinas"

DATE_COL = "Data e Hora"
CITY_COL = "Municipio"
STATION_COL = "Estacao"
SOURCE_FILE_COL = "Arquivo Origem"
TARGET_PM25_COL = "PM2.5"

METADATA_COLS = [CITY_COL, STATION_COL, "Ano", SOURCE_FILE_COL]
POLLUTANT_COLS = [
    "PM2.5",
    "PM10",
    "PTS",
    "Partículas Totais (µg/m3)",
    "Ozônio",
    "Dióxido de Enxofre",
    "Dióxido de Nitrogênio",
    "Monóxido de Nitrogênio",
    "Óxidos de Nitrogênio",
    "Monóxido de Carbono",
]
METEO_COLS = [
    "Temperatura",
    "Umidade Relativa",
    "Velocidade do Vento",
    "Direção do Vento",
    "Precipitação",
    "Radiação Solar",
    "Pressão Atmosférica",
]
CRITICAL_COLS = ["PM2.5", "PM10", "Temperatura", "Umidade Relativa", "Velocidade do Vento", "Direção do Vento"]
NON_MEASURE_COLS = {
    DATE_COL,
    CITY_COL,
    STATION_COL,
    "Ano",
    SOURCE_FILE_COL,
    "Data.1",
    "Hora.1",
}

RENAME_MAP = {
    "Direcao do Vento": "Direção do Vento",
    "Precipitacao": "Precipitação",
    "Radiacao Solar": "Radiação Solar",
    "Pressao Atmosferica": "Pressão Atmosférica",
}


@dataclass(frozen=True)
class StationFile:
    path: Path
    slug: str


def slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii").lower()
    ascii_value = re.sub(r"[^a-z0-9]+", "-", ascii_value).strip("-")
    return ascii_value or "sem-identificador"


def station_slug_from_path(path: Path) -> str:
    stem = path.stem
    if stem.startswith("consolidado-"):
        stem = stem[len("consolidado-") :]
    return slugify(stem)


def station_has_pm25(path: Path, min_valid: int = 1) -> bool:
    """Return True when a station CSV has at least ``min_valid`` PM2.5 values."""
    header = read_header(path)
    if TARGET_PM25_COL not in header:
        return False

    values = pd.read_csv(path, usecols=[TARGET_PM25_COL], low_memory=False)[TARGET_PM25_COL]
    if values.dtype == object:
        values = values.astype(str).str.strip().str.replace(",", ".", regex=False)
    numeric = pd.to_numeric(values, errors="coerce")
    return int(numeric.notna().sum()) >= min_valid


def list_station_files(input_dir: Path, station_glob: str = "*.csv", require_pm25: bool = True) -> list[StationFile]:
    files = sorted(input_dir.glob(station_glob))
    station_files = [StationFile(path=path, slug=station_slug_from_path(path)) for path in files if path.is_file()]
    if not require_pm25:
        return station_files
    return [station_file for station_file in station_files if station_has_pm25(station_file.path)]


def list_skipped_without_pm25(input_dir: Path, station_glob: str = "*.csv") -> list[StationFile]:
    files = list_station_files(input_dir, station_glob, require_pm25=False)
    return [station_file for station_file in files if not station_has_pm25(station_file.path)]


def read_header(path: Path) -> list[str]:
    return pd.read_csv(path, nrows=0).columns.tolist()


def _requested_with_aliases(columns: Iterable[str]) -> set[str]:
    requested = set(columns)
    for source, target in RENAME_MAP.items():
        if target in requested:
            requested.add(source)
    return requested


def read_station_csv(path: Path, columns: Iterable[str] | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    header = read_header(path)
    metadata = {"raw_rows": 0, "invalid_datetime_rows": 0, "duplicate_timestamps": 0}

    if columns is None:
        usecols = header
    else:
        requested = _requested_with_aliases(columns)
        requested.update(METADATA_COLS)
        requested.add(DATE_COL)
        usecols = [col for col in header if col in requested]

    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    metadata["raw_rows"] = int(len(df))
    df = normalize_columns(df)

    if DATE_COL not in df.columns:
        raise ValueError(f"{path} nao possui a coluna obrigatoria {DATE_COL!r}.")

    parsed_dates = parse_datetime(df[DATE_COL])
    metadata["invalid_datetime_rows"] = int(parsed_dates.isna().sum())
    df = df.assign(**{DATE_COL: parsed_dates})
    df = df[df[DATE_COL].notna()].copy()
    metadata["duplicate_timestamps"] = int(df.duplicated(subset=[DATE_COL]).sum())
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    return df, metadata


def parse_datetime(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors="coerce")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for source, target in RENAME_MAP.items():
        if source in out.columns and target in out.columns:
            out[target] = out[target].combine_first(out[source])
            out = out.drop(columns=[source])
        elif source in out.columns:
            out = out.rename(columns={source: target})
    return out


def first_non_null(df: pd.DataFrame, col: str, default: str = "") -> str:
    if col not in df.columns:
        return default
    values = df[col].dropna()
    if values.empty:
        return default
    return str(values.iloc[0])


def station_identity(df: pd.DataFrame, station_file: StationFile) -> dict[str, str]:
    city = first_non_null(df, CITY_COL)
    station = first_non_null(df, STATION_COL)
    if city and station:
        label = f"{city} / {station}"
    else:
        label = station or city or station_file.slug.replace("-", " ").title()
    return {
        "usina_slug": station_file.slug,
        "arquivo": station_file.path.name,
        "municipio": city,
        "estacao": station,
        "rotulo": label,
    }


def measurement_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        if col in NON_MEASURE_COLS:
            continue
        if col.endswith(".1"):
            continue
        cols.append(col)
    return cols


def coerce_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        values = out[col]
        if values.dtype == object:
            values = values.astype(str).str.strip().str.replace(",", ".", regex=False)
        out[col] = pd.to_numeric(values, errors="coerce")
    return out


def hourly_numeric_frame(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    available = [col for col in columns if col in df.columns]
    if not available:
        return pd.DataFrame()
    numeric = coerce_numeric(df[[DATE_COL] + available], available)
    # Some source files label hourly observations at :30 while other variables
    # use :00. Bucket to the hour before reindexing so valid PM2.5 is preserved.
    numeric[DATE_COL] = numeric[DATE_COL].dt.floor("h")
    hourly = numeric.groupby(DATE_COL, as_index=True)[available].mean().sort_index()
    if hourly.empty:
        return hourly
    full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    return hourly.reindex(full_index)


def split_nan_runs(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    if mask.empty:
        return []
    mask = mask.fillna(True).astype(bool)
    groups = mask.ne(mask.shift(fill_value=bool(mask.iloc[0]))).cumsum()
    runs = []
    for _, run_mask in mask.groupby(groups):
        if not bool(run_mask.iloc[0]):
            continue
        run_index = run_mask.index
        runs.append((pd.Timestamp(run_index.min()), pd.Timestamp(run_index.max()), int(run_mask.sum())))
    return runs


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_no_data_plot(path: Path, title: str, message: str) -> None:
    ensure_dir(path.parent)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def safe_quantile(series: pd.Series, q: float) -> float:
    values = series.dropna()
    if values.empty:
        return float("nan")
    return float(values.quantile(q))


def write_csv(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)


def limit_station_files(files: list[StationFile], max_stations: int | None) -> list[StationFile]:
    if max_stations is None:
        return files
    return files[:max_stations]


def common_arg_parser(description: str):
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--station-glob", default="*.csv", help="Glob aplicado dentro de --input-dir.")
    parser.add_argument("--max-stations", type=int, default=None, help="Limita a quantidade de arquivos para teste.")
    parser.add_argument(
        "--make-static-plots",
        action="store_true",
        help="Tambem gera os PNGs por estacao. Por padrao a suite gera CSVs e dashboard Plotly.",
    )
    return parser


def print_progress(prefix: str, index: int, total: int, label: str) -> None:
    print(f"[{prefix}] {index:02d}/{total:02d} {label}", flush=True)


def finite_or_nan(value: float) -> float:
    if value is None:
        return float("nan")
    try:
        if np.isfinite(value):
            return float(value)
    except TypeError:
        pass
    return float("nan")
