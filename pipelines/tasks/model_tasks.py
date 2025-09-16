# File: pipelines/tasks/model_tasks.py

from prefect import task, get_run_logger
from omegaconf import DictConfig
from typing import Dict, Any

# A lógica real de treinamento será refatorada para este módulo
from src.training.trainer import run_optuna_study, run_final_model_training

@task(name="Optimize Hyperparameters")
def optimize_hyperparameters_task(
        dataset_path: str,
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, Any]:
    """
    Executa a otimização de hiperparâmetros usando Optuna e registra os
    resultados como um run aninhado no MLflow.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando otimização de hiperparâmetros para o modelo: {model_name}")

    # A função `run_optuna_study` conterá a lógica do Optuna e do MLflow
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
    Treina o modelo final com os melhores hiperparâmetros e registra os
    resultados, métricas e artefatos como um run aninhado no MLflow.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando treinamento final para o modelo: {model_name}")

    # A função `run_final_model_training` conterá a lógica de treino e teste
    test_metrics = run_final_model_training(
        cfg=cfg_full,
        dataset_path=dataset_path,
        best_params=best_params,
        parent_run_id=mlflow_parent_run_id
    )

    logger.info(f"Treinamento final concluído. Métricas de teste: {test_metrics}")
    return test_metrics