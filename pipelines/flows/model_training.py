import mlflow
from prefect import flow, get_run_logger
from omegaconf import DictConfig, OmegaConf
from pipelines.tasks.model_tasks import (
    optimize_hyperparameters_task,
    train_final_model_task,
)
@flow(name="Model Training Sub-Flow", log_prints=True)
def model_training_flow(dataset_path: str, cfg_full: DictConfig, parent_run_id: str):
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando sub-fluxo de treinamento para o modelo: {model_name}")
    best_params_future = optimize_hyperparameters_task.submit(
        dataset_path=dataset_path,
        cfg_full=cfg_full,
        mlflow_parent_run_id=parent_run_id
    )
    best_params = best_params_future.result()
    final_metrics_future = train_final_model_task.submit(
        dataset_path=dataset_path,
        best_params=best_params,
        cfg_full=cfg_full,
        mlflow_parent_run_id=parent_run_id
    )
    final_metrics = final_metrics_future.result()
    if final_metrics:
        # O parent run já está ativo no contexto, então logamos as métricas diretamente nele.
        mlflow.log_metrics({f"metrics.test/{k.split('/')[-1]}": v for k, v in final_metrics.items()})
    else:
        logger.warning("Nenhuma métrica final foi retornada do treinamento.")
    logger.info(f"Sub-fluxo de treinamento para '{cfg_full.run_name_tag}' concluído com sucesso.")