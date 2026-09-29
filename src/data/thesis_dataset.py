"""Construtor reprodutivel do dataset final do TCC (Sapo, PM2.5 horario).

Este modulo substitui a cadeia antiga "dataset base -> _build_feature_dataset" por
uma unica funcao pura que parte do CSV bruto e recebe explicitamente a data de
corte do treino (``end_training_date``). Assim a mesma funcao serve para:

* o dataset final (corte = fim do treino oficial);
* cada dobra walk-forward da HPO (corte = fim do treino da dobra), o que elimina
  o vazamento de imputacao apontado na auditoria (interpolacao consultando
  ancoras posteriores ao corte da dobra) e garante que os atributos causais de
  PM10 sejam recalculados a partir de series imputadas dentro da dobra.

Contrato de atributos (``clean_pm10_decoder_proxy``):
    PM2.5, PM2.5__miss, tempo/Fourier, PM10, PM10__miss,
    PM10_proxy_exante = PM10(t-24), PM10_trend_exante = PM10(t-24) - PM10(t-27).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from src.data import processing
from src.data.imputation import filter_wide_by_period, impute_wide_fit_train_transform_all

TARGET_COL = "PM2.5"
AUX_COL = "PM10"
DATETIME_COL = "Data e Hora"
STATION_COL = "Estacao"

# 24 h consumidas pela defasagem de 24 h do pipeline antigo + 48 h de aquecimento
# (janela de entrada). Mantido para que o dataset novo seja comparavel ao antigo.
DEFAULT_TRIM_ROWS = 72

PM10_DECODER_COLUMNS = ["PM10_proxy_exante", "PM10_trend_exante"]

FEATURE_CONTRACTS = {
    # contrato oficial
    "clean_pm10_decoder_proxy": {"pm10_history": True, "pm10_decoder_proxy": True},
    # ablacoes do relatorio
    "pm10_history_no_decoder_proxy": {"pm10_history": True, "pm10_decoder_proxy": False},
    "pm25_time_only": {"pm10_history": False, "pm10_decoder_proxy": False},
}


@dataclass(frozen=True)
class ThesisDatasetSpec:
    """Parametros que definem, de forma unica, um dataset do TCC."""

    station: str = "Sapo"
    contract: str = "clean_pm10_decoder_proxy"
    imputation: str = "linear"
    fourier_order: int = 2
    trim_rows: int = DEFAULT_TRIM_ROWS
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def flags(self) -> dict:
        if self.contract not in FEATURE_CONTRACTS:
            raise ValueError(
                f"Contrato de atributos desconhecido: {self.contract!r}. "
                f"Opcoes: {sorted(FEATURE_CONTRACTS)}"
            )
        return FEATURE_CONTRACTS[self.contract]


def load_raw_station_wide(csv_path: str | Path, station: str = "Sapo") -> pd.DataFrame:
    """Le o CSV bruto de uma estacao e devolve o formato largo ``<variavel>_<estacao>``."""
    df = pd.read_csv(csv_path, parse_dates=[DATETIME_COL])
    df = df.drop_duplicates(subset=[DATETIME_COL], keep="last").set_index(DATETIME_COL).sort_index()
    keep = [col for col in (TARGET_COL, AUX_COL) if col in df.columns]
    if TARGET_COL not in keep:
        raise ValueError(f"Coluna alvo {TARGET_COL!r} ausente em {csv_path}.")
    out = df[keep].apply(pd.to_numeric, errors="coerce")
    out.columns = [f"{col}_{station}" for col in out.columns]
    return out


def _add_pm10_decoder_proxy(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(STATION_COL, group_keys=False)[AUX_COL]
    lag24 = grouped.shift(24)
    lag27 = grouped.shift(27)
    df["PM10_proxy_exante"] = lag24
    df["PM10_trend_exante"] = lag24 - lag27
    return df


def build_thesis_dataset(
    raw_wide: pd.DataFrame,
    *,
    end_training_date: str | pd.Timestamp,
    spec: ThesisDatasetSpec = ThesisDatasetSpec(),
) -> pd.DataFrame:
    """Constroi o dataset a partir do CSV bruto em formato largo.

    ``end_training_date`` e obrigatorio: a imputacao e ajustada apenas ate esse
    instante e o bloco posterior apenas propaga o ultimo estado (sem ancoras
    futuras), exatamente como no pipeline oficial.
    """
    flags = spec.flags()
    wide = filter_wide_by_period(
        df_wide=raw_wide,
        start_date=spec.start_date,
        end_date=spec.end_date,
        exclude_covid=False,
    )
    imputed = impute_wide_fit_train_transform_all(
        df_wide=wide,
        method_name=spec.imputation,
        end_training_date=end_training_date,
        params={},
    ).df_imputed

    df_long = processing.wide_to_station_long(imputed, stations=[spec.station])
    df_long = df_long.sort_values([STATION_COL, DATETIME_COL]).reset_index(drop=True)
    df_long = processing.add_time_features(df_long, fourier_order=spec.fourier_order)
    if AUX_COL in df_long.columns:
        df_long = _add_pm10_decoder_proxy(df_long)

    time_cols = [
        c for c in df_long.columns
        if c in {"hour", "day_of_week", "month"} or c.startswith(("sin_", "cos_"))
    ]
    keep = [DATETIME_COL, STATION_COL, TARGET_COL, f"{TARGET_COL}__miss", *time_cols]
    if flags["pm10_history"]:
        keep += [AUX_COL, f"{AUX_COL}__miss"]
    if flags["pm10_decoder_proxy"]:
        keep += PM10_DECODER_COLUMNS
    keep = [c for c in dict.fromkeys(keep) if c in df_long.columns]

    position = df_long.groupby(STATION_COL).cumcount()
    out = df_long[position >= int(spec.trim_rows)][keep].dropna().reset_index(drop=True)
    return out


def build_thesis_dataset_from_csv(
    csv_path: str | Path,
    *,
    end_training_date: str | pd.Timestamp,
    spec: ThesisDatasetSpec = ThesisDatasetSpec(),
) -> pd.DataFrame:
    raw = load_raw_station_wide(csv_path, station=spec.station)
    return build_thesis_dataset(raw, end_training_date=end_training_date, spec=spec)


def dataset_fingerprint(df: pd.DataFrame) -> dict:
    """Resumo curto (linhas, periodo, colunas, hash) para o manifesto de reproducao."""
    import hashlib

    hashed = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    return {
        "rows": int(len(df)),
        "min_date": str(df[DATETIME_COL].min()),
        "max_date": str(df[DATETIME_COL].max()),
        "columns": list(df.columns),
        "pm25_missing_pct": float(df[f"{TARGET_COL}__miss"].mean() * 100.0)
        if f"{TARGET_COL}__miss" in df
        else None,
        "sha256": hashlib.sha256(hashed).hexdigest(),
    }


def summarize_contracts(contracts: Iterable[str]) -> list[dict]:
    return [{"contract": c, **FEATURE_CONTRACTS[c]} for c in contracts]
