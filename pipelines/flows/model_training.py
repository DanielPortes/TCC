import mlflow
from prefect import flow, get_run_logger
from omegaconf import DictConfig, OmegaConf
from pipelines.tasks.model_tasks import (
    optimize_hyperparameters_task,
    train_final_model_task,
)

@flow(name="Model Training Sub-Flow", log_prints=True)
def model_training_flow(dataset_path: str, cfg_full: DictConfig):
    """
    Sub-fluxo do Prefect para otimização de hiperparâmetros e treinamento final do modelo.
    Cria um 'parent run' no MLflow para agrupar os resultados.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando sub-fluxo de treinamento para o modelo: {model_name}")

    mlflow.set_experiment(cfg_full.mlflow.experiment_name)
    run_name = f"{model_name}_{cfg_full.imputation.name}_{cfg_full.feature_set.name}_{cfg_full.experiment.name}_{cfg_full.period.name}"

    with mlflow.start_run(run_name=run_name) as parent_run:
        parent_run_id = parent_run.info.run_id
        logger.info(f"Iniciado Run Agrupador no MLflow: {run_name} (ID: {parent_run_id})")

        # Loga a configuração completa do experimento
        flat_config = OmegaConf.to_container(cfg_full, resolve=True)
        mlflow.log_params(flat_config)

        # Dispara a otimização de hiperparâmetros
        best_params_future = optimize_hyperparameters_task.submit(
            dataset_path=dataset_path,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        )

        # Espera o resultado da otimização para iniciar o treinamento final
        best_params = best_params_future.result()

        # Dispara o treinamento final com os melhores parâmetros
        final_metrics_future = train_final_model_task.submit(
            dataset_path=dataset_path,
            best_params=best_params,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        )

        final_metrics = final_metrics_future.result()

        # Loga as métricas finais de teste no run pai
        if final_metrics:
            mlflow.log_metrics({f"metrics.test/{k.split('/')[-1]}": v for k, v in final_metrics.items()})
        else:
            logger.warning("Nenhuma métrica final foi retornada do treinamento.")

        logger.info(f"Sub-fluxo de treinamento para '{run_name}' concluído com sucesso.")