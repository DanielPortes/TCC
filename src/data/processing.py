import os
import re
import warnings
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Iterable, Optional


def _cfg_get(cfg, key: str, default=None):
    if cfg is None:
        return default
    try:
        return cfg.get(key, default)
    except AttributeError:
        return getattr(cfg, key, default)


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


def parse_wide_columns(
        columns: List[str],
        stations: Optional[List[str]] = None
) -> Tuple[List[str], List[Tuple[str, str]]]:
    parsed = []
    usable_cols = []
    stations_sorted = sorted(stations or [], key=len, reverse=True)
    for col in columns:
        if "_" not in col:
            continue
        variable = None
        station = None
        is_miss = False
        base_col = col
        if col.endswith("__miss"):
            base_col = col[:-6]
            is_miss = True
        if stations_sorted:
            for st in stations_sorted:
                suffix = f"_{st}"
                if base_col.endswith(suffix):
                    variable = base_col[: -len(suffix)]
                    station = st
                    break
        if variable is None or station is None:
            variable, station = base_col.rsplit("_", 1)
        if not variable:
            continue
        if is_miss:
            variable = f"{variable}__miss"
        usable_cols.append(col)
        parsed.append((variable, station))
    return usable_cols, parsed


def wide_to_station_long(
        df_wide: pd.DataFrame,
        stations: Optional[List[str]] = None
) -> pd.DataFrame:
    df_reset = df_wide.reset_index()
    if "Data e Hora" not in df_reset.columns:
        df_reset = df_reset.rename(columns={"index": "Data e Hora"})

    df_reset["Data e Hora"] = pd.to_datetime(df_reset["Data e Hora"])
    value_cols = [col for col in df_reset.columns if col != "Data e Hora"]

    usable_cols, parsed = parse_wide_columns(value_cols, stations=stations)
    if not parsed:
        raise ValueError("Nenhuma coluna no formato '<variavel>_<estacao>' foi encontrada.")

    multi_cols = pd.MultiIndex.from_tuples(parsed, names=["Variavel", "Estacao"])
    df_values = df_reset[usable_cols].copy()
    df_values.columns = multi_cols
    df_values.index = df_reset["Data e Hora"]

    df_long = (
        df_values
        .stack(level="Estacao", future_stack=True)
        .reset_index()
    )
    if stations:
        df_long = df_long[df_long["Estacao"].isin(stations)].copy()
    df_long = df_long.sort_values(["Data e Hora", "Estacao"]).drop_duplicates(
        subset=["Data e Hora", "Estacao"], keep="last"
    )
    return df_long


def filter_dataframe_by_period(
        df: pd.DataFrame,
        start_date: str,
        end_date: str,
        exclude_covid: bool = False,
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
        df_filtered = df_filtered[
            ~df_filtered[datetime_col].between(covid_start, covid_end)
        ].copy()
    return df_filtered.reset_index(drop=True)


def compute_station_stats(
        df_train: pd.DataFrame,
        numeric_cols: List[str],
        ignore_imputed_values: bool = False,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    stats = {}
    for station_name, group in df_train.groupby("Estacao", sort=False):
        means = []
        stds = []
        for col in numeric_cols:
            series = pd.to_numeric(group[col], errors="coerce")
            if ignore_imputed_values and not col.endswith("__miss"):
                miss_col = f"{col}__miss"
                if miss_col in group.columns:
                    observed = pd.to_numeric(group[miss_col], errors="coerce").fillna(1.0) < 0.5
                    if observed.any():
                        series = series[observed]

            mean_value = float(series.mean())
            std_value = float(series.std())
            if not np.isfinite(mean_value):
                fallback = pd.to_numeric(group[col], errors="coerce")
                mean_value = float(fallback.mean()) if fallback.notna().any() else 0.0
            if not np.isfinite(std_value):
                fallback = pd.to_numeric(group[col], errors="coerce")
                std_value = float(fallback.std()) if fallback.notna().sum() > 1 else 0.0
            means.append(mean_value)
            stds.append(std_value)
        stats[station_name] = (
            np.asarray(means, dtype=np.float32),
            np.asarray(stds, dtype=np.float32),
        )
    return stats


def _normalize_years(value) -> List[int]:
    if value is None:
        return []
    if isinstance(value, (str, int)):
        value = [value]
    return sorted({int(year) for year in value})


def resolve_holdout_split_dates(
        unique_dates,
        split_cfg=None,
        default_val_ratio: float = 0.15,
        default_test_ratio: float = 0.15,
) -> Tuple[List[pd.Timestamp], List[pd.Timestamp], List[pd.Timestamp]]:
    """
    Resolve o split final de treino/validacao/teste.

    O modo oficial do TCC usa anos completos para preservar o ciclo sazonal anual
    de PM2.5: treino=2016-2018, validacao=2019, teste=2020. O fallback por razao
    preserva a compatibilidade com experimentos antigos.
    """
    dates = _extract_unique_sorted_dates(unique_dates)
    if not dates:
        raise ValueError("Nao ha datas suficientes para criar split temporal.")

    strategy = str(
        _cfg_get(split_cfg, "split_strategy", _cfg_get(split_cfg, "holdout_strategy", "ratio"))
        or "ratio"
    ).lower().strip()

    if strategy in {"calendar_year", "year", "yearly", "annual"}:
        years_available = sorted({date.year for date in dates})
        train_years = _normalize_years(_cfg_get(split_cfg, "train_years", None))
        val_years = _normalize_years(_cfg_get(split_cfg, "val_years", None))
        test_years = _normalize_years(_cfg_get(split_cfg, "test_years", None))

        if not train_years or not val_years or not test_years:
            if len(years_available) < 3:
                raise ValueError(
                    "Split calendar_year requer ao menos 3 anos ou train_years/val_years/test_years explicitos."
                )
            train_years = years_available[:-2]
            val_years = [years_available[-2]]
            test_years = [years_available[-1]]

        train_dates = [date for date in dates if date.year in train_years]
        val_dates = [date for date in dates if date.year in val_years]
        test_dates = [date for date in dates if date.year in test_years]

        if not train_dates or not val_dates or not test_dates:
            raise ValueError(
                "Split calendar_year gerou algum conjunto vazio. "
                f"years_available={years_available}, train={train_years}, val={val_years}, test={test_years}"
            )
        if max(train_dates) >= min(val_dates) or max(val_dates) >= min(test_dates):
            raise ValueError("Split calendar_year invalido: anos de treino/validacao/teste devem ser cronologicos.")
        return train_dates, val_dates, test_dates

    if strategy in {"dates", "date", "explicit_dates"}:
        train_end = _cfg_get(split_cfg, "train_end", None)
        val_end = _cfg_get(split_cfg, "val_end", None)
        test_end = _cfg_get(split_cfg, "test_end", None)
        if train_end is None or val_end is None:
            raise ValueError("Split por datas requer training.train_end e training.val_end.")
        train_end_ts = pd.Timestamp(train_end)
        val_end_ts = pd.Timestamp(val_end)
        if train_end_ts >= val_end_ts:
            raise ValueError("Split por datas invalido: train_end deve ser anterior a val_end.")
        test_end_ts = pd.Timestamp(test_end) if test_end is not None else None
        if test_end_ts is not None and test_end_ts <= val_end_ts:
            raise ValueError("Split por datas invalido: test_end deve ser posterior a val_end.")

        train_dates = [date for date in dates if date <= train_end_ts]
        val_dates = [date for date in dates if train_end_ts < date <= val_end_ts]
        test_dates = [
            date for date in dates
            if date > val_end_ts and (test_end_ts is None or date <= test_end_ts)
        ]
        if not train_dates or not val_dates or not test_dates:
            raise ValueError(
                "Split por datas gerou algum conjunto vazio. "
                f"train_end={train_end_ts}, val_end={val_end_ts}, test_end={test_end_ts}"
            )
        return train_dates, val_dates, test_dates

    test_ratio = float(_cfg_get(split_cfg, "test_ratio", default_test_ratio) or default_test_ratio)
    val_ratio = float(_cfg_get(split_cfg, "val_ratio", default_val_ratio) or default_val_ratio)
    n_test = int(len(dates) * test_ratio)
    n_val = int(len(dates) * val_ratio)
    reserve = n_test + n_val
    if reserve <= 0 or len(dates) <= reserve:
        raise ValueError("Nao foi possivel criar split temporal por razao (dataset muito pequeno).")

    return dates[:-reserve], dates[-reserve:-n_test], dates[-n_test:]


def infer_end_training_date_for_holdout(
        unique_dates,
        split_cfg=None,
        default_val_ratio: float = 0.15,
        default_test_ratio: float = 0.15,
) -> pd.Timestamp:
    train_dates, _, _ = resolve_holdout_split_dates(
        unique_dates,
        split_cfg=split_cfg,
        default_val_ratio=default_val_ratio,
        default_test_ratio=default_test_ratio,
    )
    return pd.to_datetime(train_dates[-1])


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
    df_copy["hour"] = dt.dt.hour
    df_copy["day_of_week"] = dt.dt.dayofweek
    df_copy["month"] = dt.dt.month
    time_since_ref = (dt - pd.Timestamp("2015-01-01")).dt.total_seconds() / 3600
    # Include 6h (Quarter), 12h (Traffic), 24h (Daily), 168h (Weekly), 8760h (Yearly)
    for period in [6, 12, 24, 168, 8760]:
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


def add_history_compaction_features(
        df: pd.DataFrame,
        columns: List[str],
        window_hours: int,
        block_hours: int,
        groupby_cols: List[str] = ["Estacao"]
) -> pd.DataFrame:
    """
    Adiciona médias compactadas do histórico longo em blocos fixos.
    Ex: window=168h, block=6h -> 28 colunas por variável (lag_6h...lag_168h).
    """
    if window_hours <= 0 or block_hours <= 0:
        return df
    if window_hours % block_hours != 0:
        raise ValueError("window_hours deve ser múltiplo de block_hours.")

    df_copy = df.copy().sort_values(groupby_cols + ['Data e Hora'])
    n_blocks = window_hours // block_hours

    has_group = all(col in df_copy.columns for col in groupby_cols)

    for col in columns:
        if col not in df_copy.columns:
            continue
        for i in range(1, n_blocks + 1):
            shift_steps = 1 + (i - 1) * block_hours
            new_col = f"{col}_hist_mean_{block_hours}h_lag_{i * block_hours}h"
            if has_group:
                df_copy[new_col] = (
                    df_copy.groupby(groupby_cols)[col]
                    .transform(lambda x: x.rolling(block_hours, min_periods=block_hours).mean().shift(shift_steps))
                )
            else:
                df_copy[new_col] = (
                    df_copy[col]
                    .rolling(block_hours, min_periods=block_hours).mean()
                    .shift(shift_steps)
                )

    return df_copy


def _extract_unique_sorted_dates(df_or_dates) -> List[pd.Timestamp]:
    if isinstance(df_or_dates, pd.DataFrame):
        if "Data e Hora" not in df_or_dates.columns:
            raise ValueError("DataFrame precisa conter a coluna 'Data e Hora'.")
        source = df_or_dates["Data e Hora"]
    else:
        source = df_or_dates
    unique_dates = pd.to_datetime(pd.Index(source).unique())
    return sorted(unique_dates)


def get_walk_forward_splits(
        df_or_dates,
        n_splits: int,
        val_size_ratio: float,
        min_train_size_ratio: float = 0.5,
        embargo_size: int = 0
) -> List[Tuple[np.ndarray, np.ndarray]]:
    unique_dates = _extract_unique_sorted_dates(df_or_dates)
    n_dates = len(unique_dates)
    min_train_size = max(1, int(n_dates * min_train_size_ratio))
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


def resolve_walk_forward_split_strategy(split_cfg=None) -> str:
    cv_strategy = _cfg_get(split_cfg, "cv_split_strategy", None)
    if cv_strategy is None:
        holdout_strategy = str(
            _cfg_get(split_cfg, "split_strategy", _cfg_get(split_cfg, "holdout_strategy", "ratio"))
            or "ratio"
        ).lower().strip()
        if holdout_strategy in {"calendar_year", "year", "yearly", "annual"}:
            return "calendar_year_walk_forward"
        return "ratio"
    return str(cv_strategy or "ratio").lower().strip()


def get_calendar_year_walk_forward_splits(
        df_or_dates,
        n_splits: int,
        min_train_years: int = 1,
        val_years_per_split: int = 1,
        embargo_size: int = 0,
) -> List[Tuple[List[pd.Timestamp], List[pd.Timestamp]]]:
    """
    Expanding-window walk-forward split with complete calendar years.

    Example for 2016-2019 with min_train_years=1 and val_years_per_split=1:
    2016 -> 2017, 2016-2017 -> 2018, 2016-2018 -> 2019.
    If n_splits is smaller than the number of possible folds, the most recent
    folds are used because they are closest to the final training regime.
    """
    dates = _extract_unique_sorted_dates(df_or_dates)
    if not dates:
        return []

    n_splits = max(0, int(n_splits))
    min_train_years = max(1, int(min_train_years))
    val_years_per_split = max(1, int(val_years_per_split))
    embargo_size = max(0, int(embargo_size))
    if n_splits == 0:
        return []

    years_available = sorted({date.year for date in dates})
    max_val_start_pos = len(years_available) - val_years_per_split
    if max_val_start_pos < min_train_years:
        return []

    candidates = []
    for val_start_pos in range(min_train_years, max_val_start_pos + 1):
        train_years = set(years_available[:val_start_pos])
        val_years = set(years_available[val_start_pos:val_start_pos + val_years_per_split])
        train_dates = [date for date in dates if date.year in train_years]
        val_dates = [date for date in dates if date.year in val_years]
        if embargo_size > 0:
            if len(val_dates) <= embargo_size:
                continue
            val_dates = val_dates[embargo_size:]
        if train_dates and val_dates:
            candidates.append((train_dates, val_dates))

    if n_splits > 0:
        candidates = candidates[-n_splits:]
    return candidates


def resolve_walk_forward_splits(
        df_or_dates,
        split_cfg=None,
        n_splits: Optional[int] = None,
        val_size_ratio: Optional[float] = None,
        min_train_size_ratio: Optional[float] = None,
        embargo_size: Optional[int] = None,
) -> List[Tuple[List[pd.Timestamp], List[pd.Timestamp]]]:
    n_splits = int(n_splits if n_splits is not None else _cfg_get(split_cfg, "n_splits_validation", 1))
    embargo_size = int(
        embargo_size
        if embargo_size is not None
        else _cfg_get(split_cfg, "cv_embargo_size", _cfg_get(split_cfg, "embargo_size", 0))
    )
    strategy = resolve_walk_forward_split_strategy(split_cfg)

    if strategy in {"calendar_year", "year", "yearly", "annual", "calendar_year_walk_forward",
                    "annual_walk_forward", "yearly_walk_forward"}:
        return get_calendar_year_walk_forward_splits(
            df_or_dates,
            n_splits=n_splits,
            min_train_years=int(_cfg_get(split_cfg, "cv_min_train_years", 1)),
            val_years_per_split=int(_cfg_get(split_cfg, "cv_val_years_per_split", 1)),
            embargo_size=embargo_size,
        )

    val_size_ratio = float(
        val_size_ratio
        if val_size_ratio is not None
        else _cfg_get(split_cfg, "cv_val_size_ratio", _cfg_get(split_cfg, "val_ratio", 0.15))
    )
    min_train_size_ratio = float(
        min_train_size_ratio
        if min_train_size_ratio is not None
        else _cfg_get(split_cfg, "cv_min_train_size_ratio", 0.5)
    )
    return get_walk_forward_splits(
        df_or_dates,
        n_splits=n_splits,
        val_size_ratio=val_size_ratio,
        min_train_size_ratio=min_train_size_ratio,
        embargo_size=embargo_size,
    )


def create_walk_forward_splits(
        df: pd.DataFrame,
        n_splits: int,
        val_size_ratio: float,
        min_train_size_ratio: float,
        embargo_size: int = 0
) -> List[Tuple[np.ndarray, np.ndarray]]:
    return get_walk_forward_splits(
        df,
        n_splits=n_splits,
        val_size_ratio=val_size_ratio,
        min_train_size_ratio=min_train_size_ratio,
        embargo_size=embargo_size,
    )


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


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adiciona features baseadas na física de dispersão de poluentes.
    Requer colunas padronizadas: 'Velocidade do Vento', 'Direção do Vento', 'Precipitação', 'Temperatura'.
    """
    df_aug = df.copy()
    for col in ['Velocidade do Vento', 'Direção do Vento', 'Precipitação', 'Temperatura']:
        if col in df_aug.columns:
            if pd.api.types.is_numeric_dtype(df_aug[col]):
                df_aug[col] = pd.to_numeric(df_aug[col], errors='coerce')
            else:
                df_aug[col] = pd.to_numeric(
                    df_aug[col].astype(str).str.replace(',', '.', regex=False),
                    errors='coerce',
                )
    
    # 1. Decomposição Vetorial do Vento (Transporte)
    # Direção costuma ser graus (0=Norte, 90=Leste). Converter para radianos.
    if 'Velocidade do Vento' in df_aug.columns and 'Direção do Vento' in df_aug.columns:
        # Converter graus para radianos
        wind_dir_rad = np.deg2rad(df_aug['Direção do Vento'])
        wind_speed = df_aug['Velocidade do Vento']
        
        # Componentes U (Leste-Oeste) e V (Norte-Sul)
        # U = Speed * sin(Dir)
        # V = Speed * cos(Dir)
        df_aug['wind_u'] = wind_speed * np.sin(wind_dir_rad)
        df_aug['wind_v'] = wind_speed * np.cos(wind_dir_rad)
        
        # Índice de Ventilação Simplificado (Proxy para dispersão)
        # Vento alto = maior dispersão
        df_aug['ventilation_index'] = wind_speed * df_aug.get('Temperatura', 1.0)

    # 2. Washout (Limpeza pela chuva) - Apenas se a coluna existir e tiver dados
    if 'Precipitação' in df_aug.columns and df_aug['Precipitação'].notnull().any():
        # Chuva > 0.1mm geralmente limpa o ar
        df_aug['is_raining'] = (df_aug['Precipitação'] > 0.1).astype(float)
        
        # Acúmulo de chuva nas últimas 3h (efeito persistente)
        if 'Estacao' in df_aug.columns:
            df_aug['rain_accum_3h'] = df_aug.groupby('Estacao')['Precipitação'].transform(
                lambda x: x.rolling(3, min_periods=1).sum()
            )
        else:
            df_aug['rain_accum_3h'] = df_aug['Precipitação'].rolling(3, min_periods=1).sum()
    else:
        # Criar colunas dummy com zeros para manter compatibilidade de arquitetura se necessario
        df_aug['is_raining'] = 0.0
        df_aug['rain_accum_3h'] = 0.0

    # 3. Estabilidade Térmica (Variação de Temperatura)
    if 'Temperatura' in df_aug.columns:
        if 'Estacao' in df_aug.columns:
            df_aug['temp_change_3h'] = df_aug.groupby('Estacao')['Temperatura'].transform(
                lambda x: x.diff(3)
            ).fillna(0)
        else:
            df_aug['temp_change_3h'] = df_aug['Temperatura'].diff(3).fillna(0)

    return df_aug


def _angle_diff_deg(current: pd.Series, reference: pd.Series) -> pd.Series:
    return ((current - reference + 180.0) % 360.0) - 180.0


def add_causal_meteo_proxy_features(
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        lag_hours: int = 24,
        short_lag_hours: int = 1,
        trend_lag_hours: int = 3,
        groupby_cols: List[str] = ["Estacao"],
) -> pd.DataFrame:
    """
    Cria proxies ex-ante para variáveis meteorológicas sem usar lookahead.

    Para a tarefa 48 -> 24, o proxy principal usa o mesmo horário do dia anterior
    (lag >= 24h), e a tendência usa apenas referências igualmente ancoradas no
    histórico. Isso mantém as features futuras do decoder disponíveis no instante
    da emissão da previsão.
    """
    if lag_hours <= 0:
        return df

    df_aug = df.copy().sort_values(groupby_cols + ["Data e Hora"])
    has_group = all(col in df_aug.columns for col in groupby_cols)
    candidate_columns = columns or [
        "Temperatura",
        "Umidade Relativa",
        "Velocidade do Vento",
        "Direção do Vento",
        "Precipitação",
        "Pressão Atmosférica",
        "Radiação Solar",
    ]

    short_lag_hours = max(0, int(short_lag_hours))
    trend_lag_hours = max(1, int(trend_lag_hours))

    for col in candidate_columns:
        if col not in df_aug.columns:
            continue
        if pd.api.types.is_numeric_dtype(df_aug[col]):
            df_aug[col] = pd.to_numeric(df_aug[col], errors='coerce')
        else:
            df_aug[col] = pd.to_numeric(
                df_aug[col].astype(str).str.replace(',', '.', regex=False),
                errors='coerce',
            )

        if has_group:
            grouped = df_aug.groupby(groupby_cols, group_keys=False)[col]
            daily_proxy = grouped.shift(lag_hours)
            seasonal_context = grouped.shift(lag_hours + short_lag_hours)
            trend_reference = grouped.shift(lag_hours + trend_lag_hours)
        else:
            daily_proxy = df_aug[col].shift(lag_hours)
            seasonal_context = df_aug[col].shift(lag_hours + short_lag_hours)
            trend_reference = df_aug[col].shift(lag_hours + trend_lag_hours)

        proxy = daily_proxy.copy()
        if short_lag_hours > 0:
            both_available = daily_proxy.notna() & seasonal_context.notna()
            proxy = proxy.where(~both_available, 0.7 * daily_proxy + 0.3 * seasonal_context)
            proxy = proxy.fillna(seasonal_context)

        if col == "Direção do Vento":
            trend = _angle_diff_deg(daily_proxy, trend_reference)
        else:
            trend = daily_proxy - trend_reference

        df_aug[f"{col}_proxy_exante"] = proxy
        df_aug[f"{col}_trend_exante"] = trend

    return df_aug


def add_multistation_context_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Adiciona contexto multiestação no mesmo timestamp.
    Cria estatísticas globais e média dos pares (excluindo a estação atual).
    """
    if "Data e Hora" not in df.columns or "Estacao" not in df.columns or target_col not in df.columns:
        return df

    df_aug = df.copy()
    grp = df_aug.groupby("Data e Hora")[target_col]

    sum_all = grp.transform("sum")
    count_all = grp.transform("count").clip(lower=1)
    mean_all = grp.transform("mean")
    std_all = grp.transform("std").fillna(0.0)
    min_all = grp.transform("min")
    max_all = grp.transform("max")

    denom = (count_all - 1).replace(0, np.nan)
    peer_mean = (sum_all - df_aug[target_col]) / denom

    df_aug[f"{target_col}_all_mean"] = mean_all
    df_aug[f"{target_col}_all_std"] = std_all
    df_aug[f"{target_col}_all_min"] = min_all
    df_aug[f"{target_col}_all_max"] = max_all
    df_aug[f"{target_col}_peer_mean"] = peer_mean
    df_aug[f"{target_col}_peer_diff"] = df_aug[target_col] - peer_mean

    # Se houver apenas uma estação em algum timestamp, preencher com média global
    df_aug[f"{target_col}_peer_mean"] = df_aug[f"{target_col}_peer_mean"].fillna(mean_all)
    df_aug[f"{target_col}_peer_diff"] = df_aug[f"{target_col}_peer_diff"].fillna(0.0)

    return df_aug


def prepare_features(
        df: pd.DataFrame,
        target_col: str,
        feature_cols: List[str],
        use_time_features: bool = False,
        fourier_order: int = 0,
        use_lag_24: bool = False,
        lags: List[int] = None,
        leakage_check: Optional[bool] = None,
        log_target: bool = False,
        use_physics_features: bool = False,
        use_multistation_context: bool = False,
        use_traffic_features: bool = False,
        use_long_lags: bool = False,
        use_chemical_features: bool = False,
        use_rolling_stats: bool = False,
        rolling_windows: Optional[List[int]] = None,
        use_missingness_features: bool = False,
        use_normalization_features: bool = False,
        use_causal_meteo_proxies: bool = False,
        causal_proxy_lag_hours: int = 24,
        causal_proxy_short_lag_hours: int = 1,
        causal_proxy_trend_lag_hours: int = 3,
        causal_proxy_columns: Optional[List[str]] = None,
        use_history_compaction: bool = False,
        history_compaction_window: int = 168,
        history_compaction_block: int = 6,
        history_compaction_columns: Optional[List[str]] = None,
        drop_constant_features: bool = False,
) -> pd.DataFrame:
    """
    Applies feature engineering (time features, lags) and ensures no NaNs remain.
    Optionally applies log1p transformation to the target.
    """
    essential_cols = ['Data e Hora', 'Estacao', target_col]
    # Ensure all essential columns are in the list, then add requested feature_cols
    # Use set to avoid duplicates, but convert back to list for indexing
    final_cols_set = set(essential_cols + feature_cols)
    if use_missingness_features:
        # Incluir __miss apenas para colunas realmente usadas como features/target
        allowed_base = set([target_col])
        for c in feature_cols:
            if c not in ("Data e Hora", "Estacao"):
                allowed_base.add(c)
        miss_cols = [f"{c}__miss" for c in allowed_base if f"{c}__miss" in df.columns]
        final_cols_set.update(miss_cols)
    
    # Check if columns exist
    cols_to_keep = [c for c in final_cols_set if c in df.columns]
    df_processed = df[cols_to_keep].copy()
    for col in df_processed.columns:
        if col in {"Data e Hora", "Estacao"}:
            continue
        if pd.api.types.is_numeric_dtype(df_processed[col]):
            df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
        else:
            df_processed[col] = pd.to_numeric(
                df_processed[col].astype(str).str.replace(',', '.', regex=False),
                errors='coerce',
            )
    
    df_processed = df_processed.sort_values(['Estacao', 'Data e Hora'])

    if log_target:
        # Apply Log1p to target BEFORE lags and other features derived from it
        if target_col in df_processed.columns:
            df_processed[target_col] = np.log1p(df_processed[target_col])

    if use_multistation_context:
        df_processed = add_multistation_context_features(df_processed, target_col)

    if use_history_compaction and use_rolling_stats:
        warnings.warn(
            "History compaction enabled: skipping rolling_stats to avoid redundant features.",
            RuntimeWarning,
        )
        use_rolling_stats = False
    if use_history_compaction and use_long_lags:
        warnings.warn(
            "History compaction enabled: skipping long lags to avoid redundant features.",
            RuntimeWarning,
        )
        use_long_lags = False

    if use_rolling_stats:
        windows = rolling_windows or [3, 6, 12, 24]
        df_processed = df_processed.sort_values(["Estacao", "Data e Hora"])
        for w in windows:
            roll = (
                df_processed.groupby("Estacao")[target_col]
                .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
            )
            df_processed[f"{target_col}_roll_mean_{w}h"] = roll
            roll_std = (
                df_processed.groupby("Estacao")[target_col]
                .transform(lambda x: x.shift(1).rolling(w, min_periods=1).std())
            ).fillna(0.0)
            df_processed[f"{target_col}_roll_std_{w}h"] = roll_std

    # Aplicar Física ANTES de lags (para podermos criar lags das features físicas se necessário)
    if use_physics_features:
        df_processed = add_physics_features(df_processed)

    if use_time_features:
        df_processed = add_time_features(df_processed, fourier_order=fourier_order)

    if use_causal_meteo_proxies:
        df_processed = add_causal_meteo_proxy_features(
            df_processed,
            columns=causal_proxy_columns,
            lag_hours=int(causal_proxy_lag_hours),
            short_lag_hours=int(causal_proxy_short_lag_hours),
            trend_lag_hours=int(causal_proxy_trend_lag_hours),
        )

    if use_history_compaction:
        columns = history_compaction_columns or [target_col]
        df_processed = add_history_compaction_features(
            df_processed,
            columns=columns,
            window_hours=int(history_compaction_window),
            block_hours=int(history_compaction_block),
        )

    if lags is not None:
        actual_lags = sorted(set(lags))
    else:
        extra_lags = []
        if use_lag_24:
            extra_lags.append(24)
        if use_long_lags:
            extra_lags.extend([24, 48, 72, 96, 168])
        actual_lags = sorted(set(extra_lags))
    if actual_lags:
        df_processed = add_lag_features(df_processed, target_col, lags=actual_lags)

    # Remover colunas que são totalmente NaN em pelo menos uma estação
    essential_set = set(essential_cols)
    cols_to_check = [c for c in df_processed.columns if c not in essential_set]
    cols_to_drop = []
    if "Estacao" in df_processed.columns:
        grouped = df_processed.groupby("Estacao")
        for col in cols_to_check:
            try:
                has_any = grouped[col].apply(lambda s: s.notna().any())
                if not has_any.all():
                    cols_to_drop.append(col)
            except Exception:
                continue
    else:
        for col in cols_to_check:
            if df_processed[col].isna().all():
                cols_to_drop.append(col)
    if cols_to_drop:
        warnings.warn(
            f"Colunas removidas por ausência total em pelo menos uma estação: {sorted(cols_to_drop)}",
            RuntimeWarning
        )
        df_processed = df_processed.drop(columns=cols_to_drop)

    if drop_constant_features:
        essential_set = set(essential_cols)
        target_missing_col = f"{target_col}__miss"
        if target_missing_col in df_processed.columns:
            essential_set.add(target_missing_col)
        constant_cols = []
        for col in [c for c in df_processed.columns if c not in essential_set]:
            try:
                if "Estacao" in df_processed.columns:
                    nunique_by_station = df_processed.groupby("Estacao")[col].nunique(dropna=True)
                    if (nunique_by_station <= 1).all():
                        constant_cols.append(col)
                elif df_processed[col].nunique(dropna=True) <= 1:
                    constant_cols.append(col)
            except Exception:
                continue
        if constant_cols:
            warnings.warn(
                f"Colunas constantes removidas: {sorted(constant_cols)}",
                RuntimeWarning
            )
            df_processed = df_processed.drop(columns=constant_cols)

    unsupported_flags = []
    if use_traffic_features:
        unsupported_flags.append("traffic")
    if use_chemical_features:
        unsupported_flags.append("chemical")
    if use_normalization_features:
        unsupported_flags.append("normalization")
    if unsupported_flags:
        warnings.warn(
            f"Unsupported feature flags enabled ({'/'.join(unsupported_flags)}). "
            "No extra engineered features were added for these flags.",
            RuntimeWarning
        )

    # Final cleanup
    df_final = df_processed.dropna().reset_index(drop=True)
    if leakage_checks_enabled(leakage_check):
        validate_no_future_features(df_final)
    return df_final
