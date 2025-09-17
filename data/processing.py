# File: src/data/processing.py

import pandas as pd
import numpy as np
from typing import List

def load_and_pivot_raw_data(
    data_root: str,
    raw_csv_name: str,
    use_cols: List[str],
    estacoes: List[str],
    start_date: str,
    end_date: str,
    exclude_covid: bool
) -> pd.DataFrame:
    """Carrega os dados brutos, pivota para formato long e aplica filtros de data."""
    raw_csv_path = f"{data_root}/{raw_csv_name}"
    df_raw = pd.read_csv(raw_csv_path, index_col=0, parse_dates=True)
    df_raw.reset_index(inplace=True)
    df_raw.rename(columns={'index': 'Data e Hora'}, inplace=True)

    stubnames = [col for col in use_cols if col not in ['Data e Hora']]
    df_long = pd.wide_to_long(
        df_raw,
        stubnames=stubnames,
        i="Data e Hora",
        j="Estacao",
        sep="_",
        suffix='\\w+'
    ).reset_index()

    df_filtered = df_long[df_long['Estacao'].isin(estacoes)].copy()
    df_filtered['Data e Hora'] = pd.to_datetime(df_filtered['Data e Hora'])

    # Filtro de data principal
    df_filtered = df_filtered[
        (df_filtered['Data e Hora'] >= pd.to_datetime(start_date)) &
        (df_filtered['Data e Hora'] <= pd.to_datetime(end_date))
    ].copy()

    # Filtro opcional do período da COVID-19
    if exclude_covid:
        covid_start = pd.to_datetime("2020-03-01")
        covid_end = pd.to_datetime("2021-06-30")
        mask = ~df_filtered['Data e Hora'].between(covid_start, covid_end)
        df_filtered = df_filtered[mask]

    return df_filtered.reset_index(drop=True)

# As funções add_time_features e add_lag_features permanecem as mesmas.
# ... (código existente para add_time_features e add_lag_features)
def add_time_features(
    df: pd.DataFrame,
    datetime_col: str = "Data e Hora",
    fourier_order: int = 2
) -> pd.DataFrame:
    df_copy = df.copy()
    dt = df_copy[datetime_col]
    df_copy['hour'] = dt.dt.hour
    df_copy['dayofweek'] = dt.dt.dayofweek
    df_copy['month'] = dt.dt.month
    df_copy['dayofyear'] = dt.dt.dayofyear
    time_since_ref = (dt - pd.Timestamp("2015-01-01")).dt.total_seconds() / 3600
    for period in [24, 168, 8760]:
        n_harmonics = min(fourier_order, period // 2)
        for harm in range(1, n_harmonics + 1):
            omega = 2 * np.pi * harm * time_since_ref / period
            df_copy[f'sin_{period}h_harm{harm}'] = np.sin(omega)
            df_copy[f'cos_{period}h_harm{harm}'] = np.cos(omega)
    return df_copy

def add_lag_features(
    df: pd.DataFrame,
    col: str,
    lags: List[int],
    groupby_cols: List[str] = ["Estacao"]
) -> pd.DataFrame:
    df_copy = df.copy().sort_values(groupby_cols + ['Data e Hora'])
    for lag in lags:
        df_copy[f'{col}_lag_{lag}'] = df_copy.groupby(groupby_cols, group_keys=False)[col].shift(lag)
    return df_copy