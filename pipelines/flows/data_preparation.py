# File: pipelines/flows/data_preparation.py

from prefect import flow
from omegaconf import DictConfig, OmegaConf

# Importamos as tarefas de dados que definimos anteriormente
from pipelines.tasks.data_tasks import (
    get_config_hash_task,
    load_and_filter_data_task,
    impute_data_task,
    create_features_task,
    save_processed_dataset_task,
)

@flow(name="Data Preparation Sub-Flow")
def data_preparation_flow(cfg_full: DictConfig) -> str:
    """
    Executa o pipeline de preparação de dados:
    1. Gera um hash único para a configuração de dados.
    2. Carrega e filtra os dados brutos.
    3. Aplica a etapa de imputação (placeholder).
    4. Cria o conjunto de features especificado.
    5. Salva o dataset processado e retorna seu caminho.
    """
    # Cria um dicionário apenas com as seções de configuração relevantes para os dados
    # para garantir que o hash seja consistente.
    data_config_dict = {
        "data_source": OmegaConf.to_container(cfg_full.data_source, resolve=True),
        "imputation": OmegaConf.to_container(cfg_full.imputation, resolve=True),
        "feature_set": OmegaConf.to_container(cfg_full.feature_set, resolve=True),
    }
    config_hash = get_config_hash_task(data_config_dict)

    df_raw = load_and_filter_data_task(cfg_full.data_source)
    df_imputed = impute_data_task(df_raw, cfg_full.imputation)
    df_featured = create_features_task(df_imputed, cfg_full.feature_set, cfg_full.data_source.target_col)

    # A tarefa de salvar é cacheada com base no hash.
    # Se um dataset com esta configuração já foi criado, esta etapa será pulada.
    dataset_path = save_processed_dataset_task(df_featured, config_hash)

    return dataset_path