from prefect import task, get_run_logger
from omegaconf import DictConfig
from typing import Dict, Any
from src.training.trainer import run_optuna_study, run_final_model_training

@task(name="Optimize Hyperparameters")
def optimize_hyperparameters_task(
        dataset_path: str,
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, Any]:
    """
    Task do Prefect para executar a otimização de hiperparâmetros com Optuna.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando otimização de hiperparâmetros para o modelo: {model_name}")

    best_params = run_optuna_study(
        cfg=cfg_full,
        dataset_path=dataset_path,
        parent_run_id=mlflow_parent_run_id
    )

    logger.info(f"Otimização concluída. Melhores parâmetros encontrados: {best_params}")
    return best_params

@task(name="Train Final Model")
def train_final_model_task(
        dataset_path: str,
        best_params: Dict[str, Any],
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, float]:
    """
    Task do Prefect para treinar o modelo final com os melhores hiperparâmetros
    e avaliá-lo no conjunto de teste.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando treinamento final para o modelo: {model_name} com os melhores parâmetros.")

    test_metrics = run_final_model_training(
        cfg=cfg_full,
        dataset_path=dataset_path,
        best_params=best_params,
        parent_run_id=mlflow_parent_run_id
    )

    logger.info(f"Treinamento final concluído. Métricas de teste: {test_metrics}")
    return test_metrics