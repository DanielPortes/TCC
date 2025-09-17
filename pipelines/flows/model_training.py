# File: pipelines/flows/model_training.py

import mlflow
from prefect import flow, get_run_logger
from omegaconf import DictConfig, OmegaConf
from pipelines.tasks.model_tasks import (
    optimize_hyperparameters_task,
    train_final_model_task,
)


@flow(name="Model Training Sub-Flow", log_prints=True)
def model_training_flow(dataset_path: str, cfg_full: DictConfig):
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando sub-fluxo de treinamento para o modelo: {model_name}")

    mlflow.set_experiment(cfg_full.mlflow.experiment_name)

    # ANOTAÇÃO: O nome do Run Pai é construído para identificar unicamente esta combinação experimental.
    run_name = f"{model_name}_{cfg_full.imputation.name}_{cfg_full.feature_set.name}_{cfg_full.experiment.name}"

    with mlflow.start_run(run_name=run_name) as parent_run:
        parent_run_id = parent_run.info.run_id
        logger.info(f"Iniciado Run Agrupador no MLflow: {run_name} (ID: {parent_run_id})")

        # Loga toda a configuração no run pai para rastreabilidade
        flat_config = OmegaConf.to_container(cfg_full, resolve=True)
        mlflow.log_params(flat_config)

        # ANOTAÇÃO: Passamos o parent_run_id para as tarefas, que o usarão para criar runs aninhados.
        best_params = optimize_hyperparameters_task.submit(
            dataset_path=dataset_path,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        ).result()

        final_metrics = train_final_model_task.submit(
            dataset_path=dataset_path,
            best_params=best_params,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        ).result()

        # ANOTAÇÃO: Logamos as métricas finais no Run Pai para facilitar a consulta na análise.
        mlflow.log_metrics({f"metrics.test/{k.split('/')[-1]}": v for k, v in final_metrics.items()})

        logger.info(f"Sub-fluxo de treinamento para '{run_name}' concluído com sucesso.")