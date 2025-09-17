# File: pipelines/tasks/data_tasks.py

import os
import hashlib
import json
from typing import Dict, Any
import pandas as pd
import numpy as np
from prefect import task, get_run_logger
from omegaconf import DictConfig, OmegaConf
from sklearn.impute import KNNImputer
from src.data.processing import (
    load_and_pivot_raw_data,
    add_time_features,
    add_lag_features,
)

def _stable_dict_to_str(d: Dict[str, Any]) -> str:
    """Converte um dicionário para uma string JSON estável (chaves ordenadas)."""
    return json.dumps(d, sort_keys=True)

@task(name="Get Config Hash")
def get_config_hash_task(config: Dict[str, Any]) -> str:
    logger = get_run_logger()
    config_str = _stable_dict_to_str(config)
    hash_obj = hashlib.sha256(config_str.encode())
    config_hash = hash_obj.hexdigest()[:12]
    logger.info(f"Gerado hash para a configuração de dados: {config_hash}")
    return config_hash

@task(name="Load and Filter Raw Data")
def load_and_filter_data_task(cfg_data_source: DictConfig) -> pd.DataFrame:
    logger = get_run_logger()
    logger.info(f"Carregando dados brutos de '{cfg_data_source.raw_csv_name}' e aplicando filtros.")
    df = load_and_pivot_raw_data(
        data_root=cfg_data_source.data_root,
        raw_csv_name=cfg_data_source.raw_csv_name,
        use_cols=cfg_data_source.use_cols,
        estacoes=cfg_data_source.estacoes,
        start_date=cfg_data_source.start_date,
        end_date=cfg_data_source.end_date,
        exclude_covid=cfg_data_source.exclude_covid_period
    )
    logger.info(f"Dados brutos carregados e filtrados. Shape: {df.shape}")
    return df

@task(name="Impute Data")
def impute_data_task(df_base: pd.DataFrame, cfg_imputation: DictConfig, cfg_data_source: DictConfig) -> pd.DataFrame:
    logger = get_run_logger()
    method = cfg_imputation.name
    logger.info(f"Aplicando método de imputação: {method}")

    if method == "saits":
        logger.info("SAITS selecionado. Carregando dataset pré-imputado e aplicando filtros consistentes.")
        # Re-carrega os dados do arquivo já imputado, mas aplica os mesmos filtros de data/estação
        df_imputed = load_and_pivot_raw_data(
            data_root=cfg_data_source.data_root,
            raw_csv_name=cfg_data_source.imputed_csv_name, # Usa o arquivo imputado
            use_cols=cfg_data_source.use_cols,
            estacoes=cfg_data_source.estacoes,
            start_date=cfg_data_source.start_date,
            end_date=cfg_data_source.end_date,
            exclude_covid=cfg_data_source.exclude_covid_period
        )
        return df_imputed
    elif method == "knn":
        numeric_cols = df_base.select_dtypes(include=np.number).columns.tolist()
        df_imputed = df_base.copy()
        for station in df_base['Estacao'].unique():
            station_mask = df_base['Estacao'] == station
            station_data = df_base.loc[station_mask, numeric_cols]
            if station_data.isnull().sum().sum() > 0:
                imputer = KNNImputer(**cfg_imputation.params)
                df_imputed.loc[station_mask, numeric_cols] = imputer.fit_transform(station_data)
        logger.info(f"Imputação com KNN concluída. Valores ausentes restantes: {df_imputed.isnull().sum().sum()}")
        return df_imputed
    else:
        raise ValueError(f"Método de imputação '{method}' não suportado.")

@task(name="Create Features")
def create_features_task(df: pd.DataFrame, cfg_features: DictConfig, target_col: str) -> pd.DataFrame:
    logger = get_run_logger()
    logger.info(f"Criando features: fourier_order={cfg_features.fourier_order}, use_lag_24={cfg_features.use_lag_24}")
    df_featured = add_time_features(df, fourier_order=cfg_features.fourier_order)
    if cfg_features.use_lag_24:
        df_featured = add_lag_features(df_featured, target_col, lags=list(range(1, 25)))

    df_featured = df_featured.dropna().reset_index(drop=True)
    logger.info(f"Criação de features concluída. Shape final do dataset: {df_featured.shape}")
    return df_featured

@task(
    name="Save Processed Dataset",
    # ANOTAÇÃO: Esta função de cache é a chave para a reprodutibilidade e eficiência.
    # Se um fluxo com o mesmo hash de configuração de dados for executado novamente,
    # esta tarefa não será re-executada e retornará o resultado da primeira execução.
    cache_key_fn=lambda context, params: params["config_hash"],
    retries=1,
    retry_delay_seconds=5
)
def save_processed_dataset_task(df: pd.DataFrame, config_hash: str) -> str:
    logger = get_run_logger()
    save_dir = "data/processed"
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, f"dataset_{config_hash}.csv")
    df.to_csv(file_path, index=False)
    logger.info(f"Dataset processado salvo em: {file_path}")
    return file_path