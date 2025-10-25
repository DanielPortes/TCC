import pandas as pd
import numpy as np
from typing import List, Tuple, Dict


def filter_dataframe_by_period(
        df: pd.DataFrame,
        start_date: str,
        end_date: str,
        exclude_covid: bool,
        datetime_col: str = "Data e Hora"
) -> pd.DataFrame:
    df_copy = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_copy[datetime_col]):
        df_copy[datetime_col] = pd.to_datetime(df_copy[datetime_col])
    df_filtered = df_copy[
        (df_copy[datetime_col] >= pd.to_datetime(start_date)) &
        (df_copy[datetime_col] <= pd.to_datetime(end_date))
        ].copy()
    if exclude_covid:
        covid_start = pd.to_datetime("2020-03-01")
        covid_end = pd.to_datetime("2021-06-30")
        mask = ~df_filtered[datetime_col].between(covid_start, covid_end)
        df_filtered = df_filtered[mask]
    return df_filtered.reset_index(drop=True)


def compute_station_stats(
        df_train: pd.DataFrame, numeric_cols: List[str]
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    stats = {}
    for station_name, group in df_train.groupby("Estacao"):
        numeric_group = group[numeric_cols].astype(float)
        mean_vals = numeric_group.mean(axis=0).values
        std_vals = numeric_group.std(axis=0).values
        stats[station_name] = (mean_vals, std_vals)
    return stats


def load_and_pivot_raw_data(
        data_root: str,
        raw_csv_name: str,
        use_cols: List[str],
        estacoes: List[str],
        start_date: str,
        end_date: str,
        exclude_covid: bool
) -> pd.DataFrame:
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
    df_filtered_stations = df_long[df_long['Estacao'].isin(estacoes)].copy()
    df_final = filter_dataframe_by_period(
        df=df_filtered_stations,
        start_date=start_date,
        end_date=end_date,
        exclude_covid=exclude_covid
    )
    return df_final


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


def create_walk_forward_splits(
        df: pd.DataFrame,
        n_splits: int,
        val_size_ratio: float,
        min_train_size_ratio: float
) -> List[Tuple[np.ndarray, np.ndarray]]:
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
