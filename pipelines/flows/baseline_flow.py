# File: pipelines/flows/baseline_flow.py

import mlflow
from prefect import flow, get_run_logger
from omegaconf import DictConfig
from pipelines.tasks.model_tasks import train_evaluate_xgboost_baseline_task
from prefect.futures import PrefectFuture
from typing import Dict


@flow(name="Baseline Experiment Sub-Flow", log_prints=True)
def baseline_flow(dataset_path: str, cfg_full: DictConfig, parent_run_id: str) -> PrefectFuture[Dict[str, float]]:
    logger = get_run_logger()
    logger.info("Iniciando sub-fluxo de treinamento do baseline XGBoost.")

    if parent_run_id:
        # CORREÇÃO: Submete a tarefa para execução e retorna o 'future' com as métricas.
        # Isso permite que o fluxo principal aguarde o resultado e o registre no MLflow.
        baseline_metrics_future = train_evaluate_xgboost_baseline_task.submit(
            dataset_path=dataset_path,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        )
        logger.info("Sub-fluxo do baseline concluído, retornando futuro com métricas.")
        return baseline_metrics_future
    else:
        logger.error("ID do Parent Run não foi fornecido. O baseline não será executado.")
        # Retorna None para que o fluxo principal possa lidar com isso.
        return None