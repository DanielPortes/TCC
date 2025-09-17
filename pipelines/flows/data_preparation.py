from prefect import flow, get_run_logger
from omegaconf import DictConfig, OmegaConf
from pipelines.tasks.data_tasks import (
    get_config_hash_task,
    load_and_filter_data_task,
    impute_data_task,
    create_features_task,
    save_processed_dataset_task,
)

@flow(name="Data Preparation Sub-Flow", log_prints=True)
def data_preparation_flow(cfg_full: DictConfig) -> str:
    """
    Sub-fluxo do Prefect para carregar, imputar e criar features no dataset.
    Utiliza caching para evitar reprocessamento de dados com a mesma configuração.
    """
    logger = get_run_logger()
    logger.info("Iniciando sub-fluxo de preparação de dados.")

    # Cria um dicionário estável com as configurações que definem um dataset
    data_config_dict = {
        "data_source": OmegaConf.to_container(cfg_full.data_source, resolve=True),
        "imputation": OmegaConf.to_container(cfg_full.imputation, resolve=True),
        "feature_set": OmegaConf.to_container(cfg_full.feature_set, resolve=True),
    }

    config_hash = get_config_hash_task(data_config_dict)

    df_base = load_and_filter_data_task(cfg_full.data_source)

    df_imputed = impute_data_task(
        df_base=df_base,
        cfg_imputation=cfg_full.imputation,
        cfg_data_source=cfg_full.data_source
    )

    df_featured = create_features_task(
        df=df_imputed,
        cfg_features=cfg_full.feature_set,
        target_col=cfg_full.data_source.target_col
    )

    dataset_path = save_processed_dataset_task(
        df=df_featured,
        config_hash=config_hash
    )

    logger.info(f"Sub-fluxo de preparação de dados concluído. Dataset disponível em: {dataset_path}")
    return dataset_path