## File: src/data/processing.py

import pandas as pd
import numpy as np
from typing import List, Tuple

def load_and_pivot_raw_data(
    data_root: str,
    raw_csv_name: str,
    use_cols: List[str],
    estacoes: List[str],
    start_date: str,
    end_date: str,
    exclude_covid: bool
) -> pd.DataFrame:
    """
    Carrega dados de um CSV em formato 'wide', pivota para 'long' e aplica filtros.

    Args:
        data_root (str): Diretório raiz onde os dados estão localizados.
        raw_csv_name (str): Nome do arquivo CSV a ser carregado.
        use_cols (List[str]): Lista de colunas a serem usadas (incluindo 'Data e Hora').
        estacoes (List[str]): Lista de estações a serem incluídas.
        start_date (str): Data de início para filtrar os dados (formato 'YYYY-MM-DD').
        end_date (str): Data de fim para filtrar os dados (formato 'YYYY-MM-DD').
        exclude_covid (bool): Se True, remove o período de Mar/2020 a Jun/2021.

    Returns:
        pd.DataFrame: DataFrame processado no formato 'long'.
    """
    raw_csv_path = f"{data_root}/{raw_csv_name}"
    df_raw = pd.read_csv(raw_csv_path, index_col=0, parse_dates=True)
    df_raw.reset_index(inplace=True)
    df_raw.rename(columns={'index': 'Data e Hora'}, inplace=True)

    # Nomes base das colunas (ex: 'PM2.5', 'Temperatura') para o pivô
    stubnames = [col for col in use_cols if col not in ['Data e Hora']]

    df_long = pd.wide_to_long(
        df_raw,
        stubnames=stubnames,
        i="Data e Hora",
        j="Estacao",
        sep="_",
        suffix='\\w+'
    ).reset_index()

    # Aplica filtros de estação e data
    df_filtered = df_long[df_long['Estacao'].isin(estacoes)].copy()
    df_filtered['Data e Hora'] = pd.to_datetime(df_filtered['Data e Hora'])
    df_filtered = df_filtered[
        (df_filtered['Data e Hora'] >= pd.to_datetime(start_date)) &
        (df_filtered['Data e Hora'] <= pd.to_datetime(end_date))
    ].copy()

    # Aplica filtro opcional do período da pandemia
    if exclude_covid:
        covid_start = pd.to_datetime("2020-03-01")
        covid_end = pd.to_datetime("2021-06-30")
        mask = ~df_filtered['Data e Hora'].between(covid_start, covid_end)
        df_filtered = df_filtered[mask]

    return df_filtered.reset_index(drop=True)


def add_time_features(
    df: pd.DataFrame,
    datetime_col: str = "Data e Hora",
    fourier_order: int = 2
) -> pd.DataFrame:
    """
    Adiciona features de tempo (cíclicas e ordinais) a um DataFrame.

    Args:
        df (pd.DataFrame): DataFrame de entrada com uma coluna de data/hora.
        datetime_col (str): Nome da coluna de data/hora.
        fourier_order (int): Ordem das features de Fourier a serem criadas.

    Returns:
        pd.DataFrame: DataFrame com as novas features de tempo.
    """
    df_copy = df.copy()
    dt = df_copy[datetime_col]

    # Features ordinais básicas
    df_copy['hour'] = dt.dt.hour
    df_copy['dayofweek'] = dt.dt.dayofweek
    df_copy['month'] = dt.dt.month
    df_copy['dayofyear'] = dt.dt.dayofyear

    # Features de Fourier para capturar a sazonalidade
    time_since_ref = (dt - pd.Timestamp("2015-01-01")).dt.total_seconds() / 3600
    for period in [24, 168, 8760]:  # Diário, Semanal, Anual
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
    """
    Adiciona features de lag para uma coluna específica, agrupando por outras colunas.

    Args:
        df (pd.DataFrame): DataFrame de entrada.
        col (str): Nome da coluna para criar os lags.
        lags (List[int]): Lista de lags a serem criados (ex: [1, 2, 24]).
        groupby_cols (List[str]): Colunas para agrupar antes de criar o lag (essencial para múltiplas séries).

    Returns:
        pd.DataFrame: DataFrame com as novas features de lag.
    """
    df_copy = df.copy().sort_values(groupby_cols + ['Data e Hora'])
    for lag in lags:
        df_copy[f'{col}_lag_{lag}'] = df_copy.groupby(groupby_cols, group_keys=False)[col].shift(lag)
    return df_copy


def create_walk_forward_splits(
    df: pd.DataFrame,
    n_splits: int,
    val_size_ratio: float,
    min_train_size_ratio: float
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Cria splits de validação cruzada por "walk-forward" (janela expansível).

    Args:
        df (pd.DataFrame): DataFrame contendo os dados de treino e validação.
        n_splits (int): Número de splits a serem criados.
        val_size_ratio (float): Proporção do total de datas a ser usada para cada conjunto de validação.
        min_train_size_ratio (float): Proporção mínima inicial para o conjunto de treino.

    Returns:
        List[Tuple[np.ndarray, np.ndarray]]: Uma lista de tuplas, onde cada tupla contém
                                              (array_de_datas_treino, array_de_datas_validacao).
    """
    unique_dates = sorted(df["Data e Hora"].unique())
    n_dates = len(unique_dates)
    min_train_size = int(n_dates * min_train_size_ratio)
    val_size = int(n_dates * val_size_ratio)

    splits = []
    train_end_idx = min_train_size

    for _ in range(n_splits):
        val_start_idx = train_end_idx
        val_end_idx = min(val_start_idx + val_size, n_dates)

        if val_end_idx <= val_start_idx: break

        train_dates = unique_dates[:val_start_idx]
        val_dates = unique_dates[val_start_idx:val_end_idx]

        if not train_dates or not val_dates: break

        splits.append((train_dates, val_dates))
        train_end_idx = val_end_idx  # Janela de treino se expande

    return splits