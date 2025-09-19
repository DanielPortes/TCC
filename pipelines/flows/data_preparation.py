import os
from prefect import flow, get_run_logger
from omegaconf import DictConfig, OmegaConf
from pipelines.tasks.data_tasks import (
    get_data_config_hash_task,
    impute_data_task,
    create_features_task,
    save_processed_dataset_task,
)
# Importa a nova task
from pipelines.tasks.data_preprocessing_tasks import consolidate_and_clean_data_task


@flow(name="Data Preparation Sub-Flow", log_prints=True)
def data_preparation_flow(cfg_full: DictConfig) -> str:
    logger = get_run_logger()
    logger.info("Iniciando sub-fluxo de preparação de dados.")

    # Esta tarefa agora usa os arquivos brutos e os pivota corretamente
    consolidated_data_path = consolidate_and_clean_data_task(
        data_root=cfg_full.data_source.data_root,
        raw_files=cfg_full.data_source.raw_files,
        use_cols=cfg_full.data_source.use_cols,
        output_filename=cfg_full.data_source.consolidated_raw_name
    )

    # O resto do fluxo continua a partir do arquivo consolidado
    data_config_dict = {
        "data_source": OmegaConf.to_container(cfg_full.data_source, resolve=True),
        "imputation": OmegaConf.to_container(cfg_full.imputation, resolve=True),
        "feature_set": OmegaConf.to_container(cfg_full.feature_set, resolve=True),
    }
    config_hash = get_data_config_hash_task(data_config_dict, consolidated_data_path)

    df_imputed = impute_data_task(
        consolidated_data_path=consolidated_data_path,
        cfg_imputation=cfg_full.imputation,
        cfg_data_source=cfg_full.data_source
    )

    df_featured = create_features_task(
        df=df_imputed,
        cfg_features=cfg_full.feature_set,
        cfg_data_source=cfg_full.data_source  # Passa a config de data_source
    )

    dataset_path = save_processed_dataset_task(
        df=df_featured,
        config_hash=config_hash
    )
    logger.info(f"Sub-fluxo de preparação de dados concluído. Dataset disponível em: {dataset_path}")
    return dataset_path