# pipelines/flows/baseline_flow.py
import mlflow
from prefect import flow, get_run_logger
from omegaconf import DictConfig
from pipelines.tasks.model_tasks import train_evaluate_xgboost_baseline_task
from typing import Dict, Optional

@flow(name="Baseline Experiment Sub-Flow", log_prints=True)
def baseline_flow(dataset_path: str, cfg_full: DictConfig, parent_run_id: str) -> Optional[Dict[str, float]]:
    logger = get_run_logger()
    logger.info("Iniciando sub-fluxo de treinamento do baseline XGBoost.")

    if not parent_run_id:
        logger.error("ID do Parent Run não foi fornecido. O baseline não será executado.")
        return None

    # Submete a tarefa e aguarda o resultado dentro do subfluxo.
    # O subfluxo agora retorna os dados, não o futuro.
    baseline_metrics_future = train_evaluate_xgboost_baseline_task.submit(
        dataset_path=dataset_path,
        cfg_full=cfg_full,
        mlflow_parent_run_id=parent_run_id
    )

    result = baseline_metrics_future.result()
    logger.info(f"Sub-fluxo do baseline concluído. Métricas retornadas: {result}")
    return result