import itertools
import os
from copy import deepcopy
from pathlib import Path

# CORREÇÃO 3: Adicionar importações do OmegaConf e registrar o resolver
from omegaconf import DictConfig, OmegaConf
from omegaconf.resolvers import oc
# ---

from prefect import flow, get_run_logger, serve
from prefect.artifacts import create_markdown_artifact
# CORREÇÃO 1: Importar RunnerDeployment e LocalStorage
from prefect.deployments.runner import RunnerDeployment
from prefect.runner.storage import LocalStorage

from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.flows.model_training import model_training_flow
from pipelines.tasks.data_tasks import create_consolidated_report_task

# CORREÇÃO 3: Registrar o resolver 'oc.load' para que esteja disponível no subprocesso do flow run
# OmegaConf.register_new_resolver("oc.load", oc.load)

@flow(name="Run Single Experiment", log_prints=True)
def run_single_experiment_flow(cfg_full: DictConfig):
    """
    Executa um único experimento ponta a ponta: preparação de dados e treinamento do modelo.
    Este fluxo é projetado para ser chamado como um sub-fluxo pelo orquestrador principal.
    """
    logger = get_run_logger()
    run_name = (
        f"{cfg_full.model.name}_{cfg_full.imputation.name}_"
        f"{cfg_full.feature_set.name}_{cfg_full.experiment.name}_{cfg_full.period.name}"
    )
    logger.info(f"Iniciando sub-fluxo para a configuração: {run_name}")

    dataset_path = data_preparation_flow(cfg_full=cfg_full)
    model_training_flow(dataset_path=dataset_path, cfg_full=cfg_full)

    logger.info(f"Sub-fluxo para a configuração '{run_name}' concluído.")


@flow(name="Generate Final Report Flow", log_prints=True)
def generate_final_report_flow(experiment_name: str):
    """
    Gera o relatório final consolidado e o salva como um Artefato do Prefect.
    """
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
    """
    Fluxo orquestrador principal que dispara múltiplos experimentos de forma sequencial.
    """
    logger = get_run_logger()
    config_path = "configs/dry_run_config.yaml" if dry_run else "configs/config.yaml"
    logger.info(f"MODO DRY-RUN: {dry_run}. Usando '{config_path}'.")

    base_cfg = OmegaConf.load(config_path)
    pipeline_cfg = base_cfg.pipeline

    experiment_combinations = list(
        itertools.product(
            pipeline_cfg.imputation_methods,
            pipeline_cfg.feature_sets,
            pipeline_cfg.model_names,
            pipeline_cfg.seq_lens,
            pipeline_cfg.periods,
        )
    )
    total_experiments = len(experiment_combinations)
    logger.info(
        f"Total de {total_experiments} experimentos a serem executados sequencialmente."
    )

    for i, (imputation, features, model, seq_len, period) in enumerate(
        experiment_combinations
    ):
        print("\n" + "=" * 80)
        logger.info(f"INICIANDO EXPERIMENTO {i + 1}/{total_experiments}")
        logger.info(
            f"==> Config: Imputation={imputation}, Features={features}, Model={model}, SeqLen={seq_len}, Period={period}"
        )
        print("=" * 80)

        # CORREÇÃO: Mesclar configurações programaticamente em vez de usar interpolação
        run_cfg = deepcopy(base_cfg)

        # Carregar cada arquivo de configuração e mesclar com a configuração base
        imputation_cfg = OmegaConf.load(f"configs/imputation/{imputation}.yaml")
        feature_set_cfg = OmegaConf.load(f"configs/feature_set/{features}.yaml")
        model_cfg = OmegaConf.load(f"configs/model/{model}.yaml")
        experiment_cfg = OmegaConf.load(f"configs/experiment/{seq_len}.yaml")
        period_cfg = OmegaConf.load(f"configs/period/{period}.yaml")

        # A função merge_with cria uma união profunda das configurações
        run_cfg_final = OmegaConf.merge(
            run_cfg,
            {"imputation": imputation_cfg},
            {"feature_set": feature_set_cfg},
            {"model": model_cfg},
            {"experiment": experiment_cfg},
            {"period": period_cfg}
        )

        # O OmegaConf.to_container agora funcionará sem precisar de 'resolve=True' para os loads
        run_single_experiment_flow(cfg_full=run_cfg_final)

        logger.info(f"EXPERIMENTO {i + 1}/{total_experiments} CONCLUÍDO.")

    logger.info("Todos os experimentos foram concluídos.")
    generate_final_report_flow(base_cfg.mlflow.experiment_name)


if __name__ == "__main__":
    # 1. Criar os deployments usando o método .to_deployment() para garantir
    #    que todos os metadados do fluxo (como o schema de parâmetros) sejam gerados corretamente.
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

    # 2. Definir o storage que aponta para a raiz do projeto.
    project_root = Path(__file__).parent.parent.parent
    project_storage = LocalStorage(path=project_root)

    # 3. Anexar o storage aos objetos de deployment já criados.
    #    Isso informa ao runner onde encontrar o código quando executar o fluxo.
    main_deployment.storage = project_storage
    dry_run_deployment.storage = project_storage

    # 4. Servir os deployments agora modificados e completos.
    serve(main_deployment, dry_run_deployment)