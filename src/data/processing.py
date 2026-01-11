import os
import re
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Iterable, Optional


def load_dataset(dataset_path: str, parse_dates: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Load dataset from CSV, Parquet, or Pickle based on file extension.
    """
    _, ext = os.path.splitext(dataset_path)
    ext = ext.lower()
    if ext in (".parquet", ".pq"):
        df = pd.read_parquet(dataset_path)
    elif ext in (".pkl", ".pickle"):
        df = pd.read_pickle(dataset_path)
    else:
        df = pd.read_csv(dataset_path, parse_dates=parse_dates)

    if parse_dates:
        for col in parse_dates:
            if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = pd.to_datetime(df[col])
    return df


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
    df_numeric = df_train[numeric_cols].astype(np.float32)
    grouped = df_numeric.groupby(df_train["Estacao"], sort=False).agg(["mean", "std"])
    mean_df = grouped.xs("mean", level=1, axis=1)
    std_df = grouped.xs("std", level=1, axis=1)
    stats = {}
    for station_name in mean_df.index:
        stats[station_name] = (
            mean_df.loc[station_name].values.astype(np.float32),
            std_df.loc[station_name].values.astype(np.float32),
        )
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
        if n_harmonics <= 0:
            continue
        omega_base = 2 * np.pi * time_since_ref / period
        for harm in range(1, n_harmonics + 1):
            omega = harm * omega_base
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
    grouped = df_copy.groupby(groupby_cols, group_keys=False)[col]
    for lag in lags:
        df_copy[f'{col}_lag_{lag}'] = grouped.shift(lag)
    return df_copy


def create_walk_forward_splits(
        df: pd.DataFrame,
        n_splits: int,
        val_size_ratio: float,
        min_train_size_ratio: float,
        embargo_size: int = 0
) -> List[Tuple[np.ndarray, np.ndarray]]:
    unique_dates = sorted(df["Data e Hora"].unique())
    n_dates = len(unique_dates)
    min_train_size = int(n_dates * min_train_size_ratio)
    val_size = int(n_dates * val_size_ratio)
    embargo_size = max(0, int(embargo_size))
    splits = []
    train_end_idx = min_train_size
    for _ in range(n_splits):
        val_start_idx = train_end_idx + embargo_size
        val_end_idx = min(val_start_idx + val_size, n_dates)
        if val_end_idx <= val_start_idx: break
        train_dates = unique_dates[:train_end_idx]
        val_dates = unique_dates[val_start_idx:val_end_idx]
        if not train_dates or not val_dates: break
        splits.append((train_dates, val_dates))
        train_end_idx = val_end_idx
    return splits


def leakage_checks_enabled(flag: Optional[bool] = None) -> bool:
    env_flag = os.getenv("TCC_LEAKAGE_DEBUG", "").strip().lower()
    env_enabled = env_flag in ("1", "true", "yes", "on")
    if flag is not None:
        return bool(flag) or env_enabled
    return env_enabled


def detect_future_feature_columns(
        columns: Iterable[str],
        forbidden_patterns: Optional[List[str]] = None,
        allowlist: Optional[List[str]] = None
) -> List[str]:
    default_patterns = [
        r"lag_-",
        r"lead",
        r"future",
        r"ahead",
        r"t\+\d+",
        r"next_",
        r"futuro",
    ]
    patterns = forbidden_patterns or default_patterns
    allow = set(allowlist or [])

    flagged = []
    for col in columns:
        if col in allow or col in ("Data e Hora", "Estacao"):
            continue
        col_lower = str(col).lower()
        for pattern in patterns:
            if re.search(pattern, col_lower):
                flagged.append(col)
                break
    return flagged


def validate_no_future_features(
        df_or_columns,
        forbidden_patterns: Optional[List[str]] = None,
        allowlist: Optional[List[str]] = None
) -> None:
    columns = df_or_columns.columns if hasattr(df_or_columns, "columns") else df_or_columns
    flagged = detect_future_feature_columns(columns, forbidden_patterns=forbidden_patterns, allowlist=allowlist)
    if flagged:
        raise ValueError(f"Possivel leakage: colunas de futuro detectadas: {sorted(flagged)}")


def validate_temporal_split(
        train_dates: Iterable,
        val_dates: Iterable,
        test_dates: Optional[Iterable] = None,
        embargo_hours: int = 0
) -> None:
    train_arr = pd.to_datetime(pd.Index(train_dates).unique())
    val_arr = pd.to_datetime(pd.Index(val_dates).unique())
    if train_arr.empty or val_arr.empty:
        raise ValueError("Split invalido: treino/validacao vazios.")

    if train_arr.max() >= val_arr.min():
        raise ValueError("Split invalido: treino deve terminar antes da validacao.")

    if np.intersect1d(train_arr.values, val_arr.values).size > 0:
        raise ValueError("Split invalido: treino e validacao se sobrepoem.")

    embargo_hours = max(0, int(embargo_hours))
    if embargo_hours > 0:
        gap = val_arr.min() - train_arr.max()
        if gap < pd.Timedelta(hours=embargo_hours):
            raise ValueError("Split invalido: embargo insuficiente entre treino e validacao.")

    if test_dates is None:
        return

    test_arr = pd.to_datetime(pd.Index(test_dates).unique())
    if test_arr.empty:
        raise ValueError("Split invalido: teste vazio.")
    if val_arr.max() >= test_arr.min():
        raise ValueError("Split invalido: validacao deve terminar antes do teste.")
    if np.intersect1d(val_arr.values, test_arr.values).size > 0:
        raise ValueError("Split invalido: validacao e teste se sobrepoem.")
    if np.intersect1d(train_arr.values, test_arr.values).size > 0:
        raise ValueError("Split invalido: treino e teste se sobrepoem.")
    if embargo_hours > 0:
        gap = test_arr.min() - val_arr.max()
        if gap < pd.Timedelta(hours=embargo_hours):
            raise ValueError("Split invalido: embargo insuficiente entre validacao e teste.")


def prepare_features(
        df: pd.DataFrame,
        target_col: str,
        feature_cols: List[str],
        use_time_features: bool = False,
        fourier_order: int = 0,
        use_lag_24: bool = False,
        lags: List[int] = None,
        leakage_check: Optional[bool] = None,
        log_target: bool = False  # New argument
) -> pd.DataFrame:
    """
    Applies feature engineering (time features, lags) and ensures no NaNs remain.
    Optionally applies log1p transformation to the target.
    """
    essential_cols = ['Data e Hora', 'Estacao', target_col]
    # Ensure all essential columns are in the list, then add requested feature_cols
    # Use set to avoid duplicates, but convert back to list for indexing
    final_cols_set = set(essential_cols + feature_cols)
    
    # Check if columns exist
    cols_to_keep = [c for c in final_cols_set if c in df.columns]
    df_processed = df[cols_to_keep].copy()
    
    df_processed = df_processed.sort_values(['Estacao', 'Data e Hora'])

    if log_target:
        # Apply Log1p to target BEFORE lags and other features derived from it
        if target_col in df_processed.columns:
            df_processed[target_col] = np.log1p(df_processed[target_col])

    if use_time_features:
        df_processed = add_time_features(df_processed, fourier_order=fourier_order)

    if use_lag_24:
        # Implicit list(range(1, 25)) from original code if not provided
        # But allow overriding via 'lags' arg if we want generic usage
        actual_lags = lags if lags is not None else list(range(1, 25))
        df_processed = add_lag_features(df_processed, target_col, lags=actual_lags)

    # Final cleanup
    df_final = df_processed.dropna().reset_index(drop=True)
    if leakage_checks_enabled(leakage_check):
        validate_no_future_features(df_final)
    return df_final
