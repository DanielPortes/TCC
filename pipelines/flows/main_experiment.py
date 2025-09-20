# File: pipelines/flows/main_experiment.py

import itertools
import mlflow
from copy import deepcopy
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from prefect import flow, get_run_logger, serve
from prefect.artifacts import create_markdown_artifact
from prefect.runner.storage import LocalStorage

from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.flows.model_training import model_training_flow
from pipelines.flows.baseline_flow import baseline_flow
from pipelines.tasks.data_tasks import create_consolidated_report_task


def set_or_create_mlflow_experiment(experiment_name: str):
    """
    Define o experimento MLflow. Se o experimento existir mas estiver deletado,
    cria um novo com um sufixo numérico.
    """
    try:
        # Tenta definir o experimento. Se ele não existir, será criado.
        mlflow.set_experiment(experiment_name)
    except mlflow.exceptions.MlflowException as e:
        # Se o erro for sobre um experimento deletado, lida com ele.
        if "a deleted experiment" in str(e):
            logger = get_run_logger()
            logger.warning(f"Experimento '{experiment_name}' foi deletado. Tentando restaurar ou recriar.")

            # Tenta encontrar o experimento pelo nome para obter seu ID
            client = mlflow.tracking.MlflowClient()
            experiment = client.get_experiment_by_name(experiment_name)

            if experiment and experiment.lifecycle_stage == 'deleted':
                # Opção 1: Restaurar (pode ser preferível)
                try:
                    client.restore_experiment(experiment.experiment_id)
                    logger.info(f"Experimento '{experiment_name}' restaurado com sucesso.")
                    mlflow.set_experiment(experiment_name)
                except Exception as restore_e:
                    logger.error(
                        f"Falha ao restaurar o experimento. Erro: {restore_e}. Será necessário limpar a pasta 'mlruns' manualmente.")
                    raise
            else:
                # Se não puder ser restaurado ou encontrado, apenas levanta o erro original
                raise e
        else:
            # Se for outro erro do MLflow, propaga a exceção
            raise e


@flow(name="Run Single Experiment", log_prints=True)
def run_single_experiment_flow(cfg_full: DictConfig):
    logger = get_run_logger()

    run_name_tag = (
        f"{cfg_full.model.name}_{cfg_full.imputation.name}_"
        f"{cfg_full.feature_set.name}_{cfg_full.experiment.name}_{cfg_full.period.name}"
    )
    OmegaConf.update(cfg_full, "run_name_tag", run_name_tag)

    logger.info(f"Iniciando campanha de experimento para a configuração: {run_name_tag}")

    # A definição do experimento agora é feita no fluxo principal.
    # Aqui, apenas criamos o run.
    with mlflow.start_run(run_name=run_name_tag) as parent_run:
        parent_run_id = parent_run.info.run_id
        logger.info(f"Criado Parent Run no MLflow: {run_name_tag} (ID: {parent_run_id})")

        flat_config = OmegaConf.to_container(cfg_full, resolve=True)
        mlflow.log_params(flat_config)

        dataset_path = data_preparation_flow(cfg_full=cfg_full)

        logger.info("--> Disparando fluxo de treinamento do modelo de Deep Learning...")
        model_training_flow(dataset_path=dataset_path, cfg_full=cfg_full, parent_run_id=parent_run_id)

        logger.info("--> Disparando fluxo de treinamento do modelo Baseline (XGBoost)...")
        baseline_flow(dataset_path=dataset_path, cfg_full=cfg_full, parent_run_id=parent_run_id)

    logger.info(f"Campanha para a configuração '{run_name_tag}' concluída.")


@flow(name="Generate Final Report Flow", log_prints=True)
def generate_final_report_flow(experiment_name: str):
    logger = get_run_logger()
    logger.info("Gerando relatório final de TCC com os resultados de todos os experimentos...")
    markdown_content = create_consolidated_report_task(experiment_name)
    create_markdown_artifact(
        key="tcc-final-report",
        markdown=markdown_content,
        description="Relatório consolidado da campanha de experimentos para o TCC.",
    )
    logger.info("Relatório final gerado e salvo como um Artefato do Prefect!")


@flow(name="Main TCC Experiment Flow", log_prints=True)
def main_experiment_flow(dry_run: bool = False):
    logger = get_run_logger()
    config_path = "configs/dry_run_config.yaml" if dry_run else "configs/config.yaml"
    logger.info(f"MODO DRY-RUN: {dry_run}. Usando '{config_path}'.")
    base_cfg = OmegaConf.load(config_path)

    # Garante que o experimento do MLflow exista e não esteja deletado
    set_or_create_mlflow_experiment(base_cfg.mlflow.experiment_name)

    pipeline_cfg = base_cfg.pipeline

    experiment_combinations = list(
        itertools.product(
            pipeline_cfg.imputation_methods,
            pipeline_cfg.feature_sets,
            pipeline_cfg.deep_learning_models,
            pipeline_cfg.seq_lens,
            pipeline_cfg.periods,
        )
    )

    total_experiments = len(experiment_combinations)
    logger.info(f"Total de {total_experiments} experimentos a serem executados sequencialmente.")

    for i, (imputation, features, model, seq_len, period) in enumerate(experiment_combinations):
        print("\n" + "=" * 80)
        logger.info(f"INICIANDO EXPERIMENTO {i + 1}/{total_experiments}")
        logger.info(
            f"==> Config: Model={model}, Imputation={imputation}, Features={features}, SeqLen={seq_len}, Period={period}")
        print("=" * 80)

        run_cfg = deepcopy(base_cfg)
        imputation_cfg = OmegaConf.load(f"configs/imputation/{imputation}.yaml")
        feature_set_cfg = OmegaConf.load(f"configs/feature_set/{features}.yaml")
        model_cfg = OmegaConf.load(f"configs/model/{model}.yaml")
        experiment_cfg = OmegaConf.load(f"configs/experiment/{seq_len}.yaml")
        period_cfg = OmegaConf.load(f"configs/period/{period}.yaml")

        run_cfg_final = OmegaConf.merge(
            run_cfg,
            {"model": model_cfg},
            {"imputation": imputation_cfg},
            {"feature_set": feature_set_cfg},
            {"experiment": experiment_cfg},
            {"period": period_cfg}
        )

        run_single_experiment_flow(cfg_full=run_cfg_final)
        logger.info(f"EXPERIMENTO {i + 1}/{total_experiments} CONCLUÍDO.")

    logger.info("Todos os experimentos foram concluídos.")
    generate_final_report_flow(base_cfg.mlflow.experiment_name)


if __name__ == "__main__":
    main_deployment = main_experiment_flow.to_deployment(
        name="main-experiment-flow",
        parameters={"dry_run": False},
        description="Executa a campanha completa de experimentos de TCC.",
    )

    dry_run_deployment = main_experiment_flow.to_deployment(
        name="dry-run-flow",
        parameters={"dry_run": True},
        description="Executa uma versão rápida (dry-run) da campanha de experimentos.",
    )

    project_root = Path(__file__).parent.parent.parent
    project_storage = LocalStorage(path=project_root)

    main_deployment.storage = project_storage
    dry_run_deployment.storage = project_storage

    serve(main_deployment, dry_run_deployment)