import mlflow
from prefect import flow, get_run_logger
from omegaconf import DictConfig, OmegaConf
from pipelines.tasks.model_tasks import (
    optimize_hyperparameters_task,
    train_final_model_task,
)
from typing import Dict

@flow(name="Model Training Sub-Flow", log_prints=True)
def model_training_flow(dataset_path: str, cfg_full: DictConfig, parent_run_id: str) -> Dict[str, float]:
    """
    Orquestra a otimização e o treinamento final de um modelo.
    Retorna um dicionário com as métricas de teste finais.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando sub-fluxo de treinamento para o modelo: {model_name}")

    best_params_future = optimize_hyperparameters_task.submit(
        dataset_path=dataset_path,
        cfg_full=cfg_full,
        mlflow_parent_run_id=parent_run_id
    )
    # Aguarda o resultado da otimização antes de prosseguir
    best_params = best_params_future.result()

    final_metrics_future = train_final_model_task.submit(
        dataset_path=dataset_path,
        best_params=best_params,
        cfg_full=cfg_full,
        mlflow_parent_run_id=parent_run_id
    )

    # Aguarda o resultado do treinamento final
    final_metrics = final_metrics_future.result()
    if not final_metrics:
        logger.warning("Nenhuma métrica final foi retornada do treinamento.")
        return {}

    logger.info(f"Sub-fluxo de treinamento para '{cfg_full.run_name_tag}' concluído. Retornando métricas.")
    return final_metrics