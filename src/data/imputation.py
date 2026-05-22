from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ImputationResult:
    df_imputed: pd.DataFrame
    train_end: pd.Timestamp | None


def _to_timestamp(value: str | pd.Timestamp | None) -> pd.Timestamp | None:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return value
    return pd.to_datetime(value)


def _seed_future_from_train(df_train_imputed: pd.DataFrame, df_future: pd.DataFrame) -> pd.DataFrame:
    if df_future.empty:
        return df_future.copy()
    if df_train_imputed.empty:
        return df_future.copy()
    seed_row = df_train_imputed.iloc[[-1]].copy()
    return pd.concat([seed_row, df_future], axis=0)


def _forward_fill_future(df_train_imputed: pd.DataFrame, df_future: pd.DataFrame) -> pd.DataFrame:
    seeded = _seed_future_from_train(df_train_imputed, df_future)
    if seeded.empty:
        return df_future.copy()
    filled = seeded.ffill()
    return filled.iloc[1:].copy()


def filter_wide_by_period(
        df_wide: pd.DataFrame,
        start_date: str | None,
        end_date: str | None,
        exclude_covid: bool = False,
) -> pd.DataFrame:
    df = df_wide.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors='coerce', format='mixed')
        if df.index.isna().any():
            df = df[df.index.notna()]
    df = df.sort_index()
    if start_date is not None:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date is not None:
        df = df[df.index <= pd.to_datetime(end_date)]
    if exclude_covid:
        covid_start = pd.to_datetime("2020-03-01")
        covid_end = pd.to_datetime("2021-06-30")
        df = df[~df.index.to_series().between(covid_start, covid_end)]
    return df


def impute_wide_fit_train_transform_all(
        df_wide: pd.DataFrame,
        method_name: str,
        end_training_date: str | pd.Timestamp | None,
        params: Mapping[str, Any] | None = None,
) -> ImputationResult:
    if params is None:
        params = {}

    # 1. Preparação básica
    df = df_wide.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors='coerce', format='mixed')
        if df.index.isna().any():
            df = df[df.index.notna()]
    df = df.sort_index()

    train_end = _to_timestamp(end_training_date)
    if train_end is None:
        raise ValueError("end_training_date é obrigatório para imputação sem leakage.")

    # 2. Split Temporal Estrito
    df_train = df[df.index <= train_end].copy()
    df_future = df[df.index > train_end].copy()

    original_cols = df.columns.tolist()
    numeric_cols = [
        col for col in original_cols
        if pd.api.types.is_numeric_dtype(df[col])
    ]
    non_numeric_cols = [col for col in original_cols if col not in numeric_cols]
    missing_mask = df[original_cols].isna().astype(float)

    # 3. Métodos Simples (Baseline)
    if method_name == "ffill":
        # Forward fill respeitando o tempo
        train_imputed = df_train.ffill().bfill()
        future_imputed = _forward_fill_future(train_imputed, df_future)
        df_imputed = pd.concat([train_imputed, future_imputed]).sort_index()
        for col in original_cols:
            df_imputed[f"{col}__miss"] = missing_mask[col]
        return ImputationResult(df_imputed=df_imputed, train_end=train_end)

    if method_name == "linear":
        # No bloco futuro, a interpolação temporal clássica usaria âncoras futuras.
        # Para manter o transform causal, reutilizamos apenas o último estado do treino.
        train_imputed = df_train.interpolate(method="time", limit_direction="both")
        future_imputed = _forward_fill_future(train_imputed, df_future)
        df_imputed = pd.concat([train_imputed, future_imputed]).sort_index()
        for col in original_cols:
            df_imputed[f"{col}__miss"] = missing_mask[col]
        return ImputationResult(df_imputed=df_imputed, train_end=train_end)

    # 4. Engenharia de Features Auxiliar (Sazonalidade Diária)
    # Adiciona Seno/Cosseno da hora para ajudar KNN/RF a entenderem ciclos diários nos gaps
    def add_temp_time_features(dframe):
        if dframe.empty:
            return dframe
        dframe_aug = dframe.copy()
        dframe_aug['_hour_sin'] = np.sin(2 * np.pi * dframe_aug.index.hour / 24)
        dframe_aug['_hour_cos'] = np.cos(2 * np.pi * dframe_aug.index.hour / 24)
        return dframe_aug

    if not numeric_cols:
        raise ValueError(f"Método de imputação {method_name!r} requer ao menos uma coluna numérica.")

    df_train_numeric = df_train[numeric_cols].copy()
    df_future_numeric = df_future[numeric_cols].copy()
    df_train_aug = add_temp_time_features(df_train_numeric)
    df_future_aug = add_temp_time_features(df_future_numeric)
    aug_cols = df_train_aug.columns

    # 5. Métodos Avançados (KNN e Iterative RF)
    if method_name == "knn":
        from sklearn.impute import KNNImputer

        # Scaling é OBRIGATÓRIO para KNN (distância Euclidiana)
        # Umidade (0-100) não pode dominar Vento (0-5)
        scaler = StandardScaler()

        # Colunas 100% NaN no treino: preencher com 0 para evitar quebra no scaler/imputer
        all_nan_cols = [c for c in df_train_aug.columns if df_train_aug[c].isna().all()]
        if all_nan_cols:
            df_train_aug[all_nan_cols] = 0.0
            if not df_future_aug.empty:
                df_future_aug[all_nan_cols] = 0.0

        # Fit apenas no Treino
        train_scaled = scaler.fit_transform(df_train_aug)

        if not df_future_aug.empty:
            future_scaled = scaler.transform(df_future_aug)
        else:
            future_scaled = np.empty((0, len(aug_cols)))

        n_neighbors = int(params.get("n_neighbors", 5))
        weights = params.get("weights", "uniform")

        imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights, keep_empty_features=True)

        # Imputação no espaço escalado
        train_imputed_arr = imputer.fit_transform(train_scaled)
        # Transform no futuro usa a "memória" do fit anterior + vizinhos locais
        if future_scaled.shape[0] > 0:
            future_imputed_arr = imputer.transform(future_scaled)
        else:
            future_imputed_arr = np.empty((0, len(aug_cols)))

        # Retorna para escala original
        train_imputed_aug = pd.DataFrame(
            scaler.inverse_transform(train_imputed_arr),
            index=df_train.index,
            columns=aug_cols
        )

        if future_imputed_arr.shape[0] > 0:
            future_imputed_aug = pd.DataFrame(
                scaler.inverse_transform(future_imputed_arr),
                index=df_future.index,
                columns=aug_cols
            )
        else:
            future_imputed_aug = pd.DataFrame(columns=aug_cols)

    elif method_name == "iterative_rf":
        from sklearn.experimental import enable_iterative_imputer
        from sklearn.impute import IterativeImputer
        from sklearn.ensemble import RandomForestRegressor

        # Random Forest é robusto a escalas diferentes, não precisa de StandardScaler
        n_estimators = int(params.get("n_estimators", 10))
        n_jobs = int(params.get("n_jobs", -1))
        max_iter = int(params.get("max_iter", 10))
        random_state = int(params.get("random_state", 42))

        estimator = RandomForestRegressor(
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            random_state=random_state,
            max_depth=10  # Limita profundidade para evitar overfitting e lentidão
        )

        imputer = IterativeImputer(
            estimator=estimator,
            max_iter=max_iter,
            random_state=random_state,
            initial_strategy="median",  # Median é melhor para dados skewados (poluição)
            sample_posterior=False,
        )

        train_imputed_arr = imputer.fit_transform(df_train_aug)

        if not df_future_aug.empty:
            future_imputed_arr = imputer.transform(df_future_aug)
        else:
            future_imputed_arr = np.empty((0, len(aug_cols)))

        train_imputed_aug = pd.DataFrame(
            train_imputed_arr, index=df_train.index, columns=aug_cols
        )

        if future_imputed_arr.shape[0] > 0:
            future_imputed_aug = pd.DataFrame(
                future_imputed_arr, index=df_future.index, columns=aug_cols
            )
        else:
            future_imputed_aug = pd.DataFrame(columns=aug_cols)

    else:
        raise ValueError(f"Método de imputação desconhecido: {method_name!r}")

    # 6. Pós-processamento e Limpeza
    # Remove colunas auxiliares
    train_imputed = train_imputed_aug[numeric_cols].copy()
    if non_numeric_cols:
        train_imputed = pd.concat([train_imputed, df_train[non_numeric_cols].ffill().bfill()], axis=1)

    frames = [train_imputed[original_cols]]
    if not future_imputed_aug.empty:
        future_imputed = future_imputed_aug[numeric_cols].copy()
        if non_numeric_cols:
            future_non_numeric = _forward_fill_future(
                df_train[non_numeric_cols].ffill().bfill(),
                df_future[non_numeric_cols],
            )
            future_imputed = pd.concat([future_imputed, future_non_numeric], axis=1)
        frames.append(future_imputed[original_cols])
    df_imputed = pd.concat(frames).sort_index()

    # Adiciona máscaras de missingness pós-imputação (não participa do imputador)
    for col in numeric_cols:
        df_imputed[f"{col}__miss"] = missing_mask[col]

    # Clip de valores negativos (fisicamente impossíveis para concentração/vento)
    # Temperatura pode ser negativa, então filtramos as colunas
    cols_non_negative = [
        c for c in numeric_cols
        if "Temp" not in c and "temp" not in c.lower()
    ]
    df_imputed[cols_non_negative] = df_imputed[cols_non_negative].clip(lower=0.0)

    return ImputationResult(df_imputed=df_imputed, train_end=train_end)
