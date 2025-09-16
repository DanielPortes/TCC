# File: pipelines/tasks/data_tasks.py

import os
import hashlib
from typing import Dict, Any

import pandas as pd
from prefect import task, get_run_logger
from omegaconf import DictConfig, OmegaConf

# Importamos a lógica de negócio do nosso pacote 'src'
from src.data.processing import load_and_preprocess_data, add_time_features, add_lag_features


@task(name="Get Config Hash")
def get_config_hash_task(config: Dict[str, Any]) -> str:
    """
    Gera um hash SHA256 a partir de um dicionário de configuração de dados.
    Isso é usado para versionar datasets processados.
    """
    logger = get_run_logger()
    if isinstance(config, DictConfig):
        config_dict = OmegaConf.to_container(config, resolve=True)
    else:
        config_dict = config

    # Ordena o dicionário para garantir que o hash seja sempre o mesmo
    config_str = str(sorted(config_dict.items()))
    hash_obj = hashlib.sha256(config_str.encode())
    config_hash = hash_obj.hexdigest()[:10]  # Usamos os primeiros 10 caracteres
    logger.info(f"Gerado hash para a configuração de dados: {config_hash}")
    return config_hash


@task(name="Load and Filter Data", retries=2, retry_delay_seconds=10)
def load_and_filter_data_task(cfg_data: DictConfig) -> pd.DataFrame:
    """Carrega o dataset, converte para formato long e aplica filtros iniciais."""
    logger = get_run_logger()
    logger.info(f"Carregando dados de {cfg_data.data_root} e filtrando a partir de {cfg_data.start_date}.")
    df = load_and_preprocess_data(
        data_root=cfg_data.data_root,
        csv_name=cfg_data.imputed_csv_name,
        use_cols=cfg_data.use_cols,
        estacoes=cfg_data.estacoes,
        start_date=cfg_data.start_date
    )
    logger.info(f"Dados carregados com {len(df)} registros.")
    return df


@task(name="Impute Data")
def impute_data_task(df: pd.DataFrame, cfg_imputation: DictConfig) -> pd.DataFrame:
    """
    Placeholder para a etapa de imputação. No nosso caso, os dados já vêm
    imputados pelo SAITS, então esta tarefa apenas passa os dados adiante,
    mas representa um passo lógico importante no pipeline.
    """
    logger = get_run_logger()
    imputer_name = cfg_imputation.get("name", "saits_pre_imputed")
    logger.info(f"Aplicando (ou confirmando) método de imputação: {imputer_name}")
    # Lógica de imputação iria aqui se necessário. Ex:
    # if imputer_name == "linear": df = df.interpolate()
    return df


@task(name="Create Features")
def create_features_task(df: pd.DataFrame, cfg_features: DictConfig, target_col: str) -> pd.DataFrame:
    """Adiciona features de tempo (Fourier) e de lag ao dataset."""
    logger = get_run_logger()
    logger.info(f"Criando features: fourier_order={cfg_features.fourier_order}, use_lag_24={cfg_features.use_lag_24}")
    df_featured = add_time_features(df, fourier_order=cfg_features.fourier_order)
    if cfg_features.use_lag_24:
        df_featured = add_lag_features(df_featured, target_col, lags=list(range(1, 25)))

    df_featured = df_featured.dropna().reset_index(drop=True)
    logger.info(f"Criação de features concluída. Dataset final com {len(df_featured)} registros.")
    return df_featured


@task(name="Save Processed Dataset", cache_key_fn=lambda context, params: params["config_hash"])
def save_processed_dataset_task(df: pd.DataFrame, config_hash: str) -> str:
    """
    Salva o DataFrame processado em um arquivo CSV versionado pelo hash da configuração.
    A task é cacheada: se o hash não mudou, a execução é pulada.
    """
    logger = get_run_logger()
    save_dir = "data/processed"
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, f"dataset_{config_hash}.csv")
    df.to_csv(file_path, index=False)
    logger.info(f"Dataset processado salvo em: {file_path}")
    return file_path