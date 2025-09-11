import pandas as pd
import numpy as np
from typing import List, Tuple

def load_and_preprocess_data(
    data_root: str,
    csv_name: str,
    use_cols: List[str],
    estacoes: List[str],
    start_date: str
) -> pd.DataFrame:
    """
    Carrega o dataset imputado, transforma de formato 'wide' para 'long',
    e aplica filtros iniciais.

    Args:
        data_root: Caminho para o diretório de dados.
        csv_name: Nome do arquivo CSV imputado.
        use_cols: Lista de colunas a serem mantidas após a transformação.
        estacoes: Lista de estações a serem incluídas.
        start_date: Data de início para filtrar os dados (formato 'YYYY-MM-DD').

    Returns:
        Um DataFrame do Pandas pré-processado.
    """
    csv_path = f"{data_root}/{csv_name}"
    df_imputado = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df_imputado.reset_index(inplace=True)
    df_imputado.rename(columns={'index': 'Data e Hora'}, inplace=True)

    stubnames = [col for col in use_cols if col not in ['Data e Hora']]
    df_long = pd.wide_to_long(
        df_imputado,
        stubnames=stubnames,
        i="Data e Hora",
        j="Estacao",
        sep="_",
        suffix='\\w+'
    ).reset_index()

    df_full = df_long[df_long['Estacao'].isin(estacoes)].copy()
    df_full['Data e Hora'] = pd.to_datetime(df_full['Data e Hora'])
    df_full = df_full[df_full['Data e Hora'] >= pd.to_datetime(start_date)].reset_index(drop=True)
    return df_full

def add_time_features(
    df: pd.DataFrame,
    datetime_col: str = "Data e Hora",
    fourier_order: int = 2
) -> pd.DataFrame:
    """Adiciona features de tempo e de fourier a um DataFrame."""
    df_copy = df.copy()
    dt = df_copy[datetime_col]

    df_copy['hour'] = dt.dt.hour
    df_copy['dayofweek'] = dt.dt.dayofweek
    df_copy['month'] = dt.dt.month
    df_copy['dayofyear'] = dt.dt.dayofyear

    time_since_ref = (dt - pd.Timestamp("2015-01-01")).dt.total_seconds() / 3600
    for period in [24, 168, 8760]:  # Horária, Semanal, Anual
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
    """Adiciona features de lag a um DataFrame, agrupando por colunas específicas."""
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
    """Cria splits de validação cruzada walk-forward baseados em datas."""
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
        train_end_idx = val_end_idx

    return splits