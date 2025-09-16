# File: pipelines/flows/model_training.py

import mlflow
from prefect import flow, get_run_logger
from omegaconf import DictConfig, OmegaConf

# Importamos as tarefas de modelo
from pipelines.tasks.model_tasks import (
    optimize_hyperparameters_task,
    train_final_model_task,
)

@flow(name="Model Training Sub-Flow")
def model_training_flow(dataset_path: str, cfg_full: DictConfig):
    """
    Executa o pipeline de treinamento para uma única configuração de modelo:
    1. Inicia um Parent Run no MLflow para agrupar os resultados.
    2. Executa a otimização de hiperparâmetros (que cria runs aninhados).
    3. Executa o treinamento do modelo final (que também cria um run aninhado).
    4. Loga as métricas finais no Parent Run para fácil comparação.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    mlflow.set_experiment(cfg_full.mlflow.experiment_name)

    # Define um nome descritivo para o Parent Run
    run_name = f"{model_name}_{cfg_full.imputation.name}_{cfg_full.feature_set.name}"

    with mlflow.start_run(run_name=run_name, nested=True) as parent_run:
        parent_run_id = parent_run.info.run_id
        logger.info(f"Iniciado Run Agrupador no MLflow: {run_name} (ID: {parent_run_id})")

        # Loga toda a configuração usada para este experimento no Parent Run
        mlflow.log_params(OmegaConf.to_container(cfg_full, resolve=True))

        # Executa a otimização, passando o ID do Parent Run
        best_params = optimize_hyperparameters_task(
            dataset_path=dataset_path,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        )

        # Executa o treinamento final com os melhores parâmetros
        final_metrics = train_final_model_task(
            dataset_path=dataset_path,
            best_params=best_params,
            cfg_full=cfg_full,
            mlflow_parent_run_id=parent_run_id
        )

        # "Promove" as métricas finais para o Parent Run para fácil visualização
        mlflow.log_metrics({f"final_{k}": v for k, v in final_metrics.items()})
        logger.info("Sub-fluxo de treinamento concluído com sucesso.")