from prefect import flow
from omegaconf import DictConfig, OmegaConf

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
    Sub-fluxo que executa o pipeline completo de preparação de dados.
    Retorna o caminho para o arquivo CSV do dataset processado.
    """
    # Combina as configurações relevantes para o hash
    data_config_dict = {
        "data_source": OmegaConf.to_container(cfg_full.data_source, resolve=True),
        "imputation": OmegaConf.to_container(cfg_full.imputation, resolve=True),
        "feature_set": OmegaConf.to_container(cfg_full.feature_set, resolve=True),
    }
    config_hash = get_config_hash_task(data_config_dict)

    # Executa o pipeline de dados
    df_raw = load_and_filter_data_task(cfg_full.data)
    df_imputed = impute_data_task(df_raw, cfg_full.imputation)
    df_featured = create_features_task(df_imputed, cfg_full.feature_set, cfg_full.data.target_col)

    dataset_path = save_processed_dataset_task(df_featured, config_hash)

    return dataset_path