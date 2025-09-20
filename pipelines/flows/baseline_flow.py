# File: pipelines/flows/baseline_flow.py

import mlflow
from prefect import flow, get_run_logger
from omegaconf import DictConfig
from pipelines.tasks.model_tasks import train_evaluate_xgboost_baseline_task


@flow(name="Baseline Experiment Sub-Flow", log_prints=True)
def baseline_flow(dataset_path: str, cfg_full: DictConfig, parent_run_id: str):  # <<< Recebe parent_run_id
    """
    Um sub-fluxo para treinar e avaliar o modelo baseline (XGBoost).
    """
    logger = get_run_logger()
    logger.info("Iniciando sub-fluxo de treinamento do baseline XGBoost.")

    # O parent run ID é passado diretamente, eliminando a busca e possíveis erros.
    if parent_run_id:
        train_evaluate_xgboost_baseline_task(
            dataset_path=dataset_path,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        )
    else:
        logger.error("ID do Parent Run não foi fornecido. O baseline não será executado.")

    logger.info("Sub-fluxo do baseline concluído.")