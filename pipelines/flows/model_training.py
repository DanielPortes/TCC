import mlflow
from prefect import flow, get_run_logger
from omegaconf import DictConfig, OmegaConf

from pipelines.tasks.model_tasks import (
    optimize_hyperparameters_task,
    train_final_model_task,
)


@flow(name="Model Training Sub-Flow")
def model_training_flow(dataset_path: str, cfg_full: DictConfig):
    """
    Sub-fluxo que executa o pipeline de otimização e treinamento para um modelo
    em um dataset específico.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    mlflow.set_experiment(cfg_full.mlflow.experiment_name)

    # Cria o Run "agrupador" no MLflow para este experimento específico
    run_name = f"{model_name}_{cfg_full.imputation.name}_{cfg_full.feature_set.name}"
    with mlflow.start_run(run_name=run_name, nested=True) as parent_run:
        parent_run_id = parent_run.info.run_id
        logger.info(f"Iniciado Run Agrupador no MLflow: {run_name} (ID: {parent_run_id})")

        # Loga a configuração completa deste experimento
        mlflow.log_params(OmegaConf.to_container(cfg_full, resolve=True))

        # Etapa 1: Otimização
        best_params = optimize_hyperparameters_task(
            dataset_path=dataset_path,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        )

        # Etapa 2: Treinamento Final
        final_metrics = train_final_model_task(
            dataset_path=dataset_path,
            best_params=best_params,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        )

        # Loga as métricas finais no run agrupador para fácil comparação
        mlflow.log_metrics({f"final_{k}": v for k, v in final_metrics.items()})
        logger.info("Sub-fluxo de treinamento concluído com sucesso.")