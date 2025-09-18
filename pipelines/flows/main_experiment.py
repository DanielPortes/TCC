# File: pipelines/flows/main_experiment.py

import itertools
from copy import deepcopy

from prefect import flow, get_run_logger
from prefect.futures import wait
from omegaconf import OmegaConf, DictConfig

from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.flows.model_training import model_training_flow

@flow(name="Main TCC Experiment Flow", log_prints=True)
def main_experiment_flow(dry_run: bool = False):
    """
    Orquestra a campanha de experimentos do TCC.
    Se dry_run=True, executa uma versão rápida com configuração de teste.
    """
    logger = get_run_logger()

    if dry_run:
        logger.info("MODO DRY-RUN ATIVADO. Usando 'dry_run_config.yaml'.")
        base_cfg = OmegaConf.load("configs/dry_run_config.yaml")
    else:
        logger.info("Iniciando o fluxo principal do Mega-Experimento de TCC.")
        base_cfg = OmegaConf.load("configs/config.yaml")

    pipeline_cfg = base_cfg.pipeline
    experiment_combinations = list(itertools.product(
        pipeline_cfg.imputation_methods,
        pipeline_cfg.feature_sets,
        pipeline_cfg.model_names,
        pipeline_cfg.seq_lens,
        pipeline_cfg.periods
    ))

    total_experiments = len(experiment_combinations)
    logger.info(f"Total de {total_experiments} experimentos a serem executados.")

    submitted_runs = []
    for i, (imputation, features, model, seq_len, period) in enumerate(experiment_combinations):
        print("\n" + "=" * 80)
        logger.info(f"Disparando Experimento {i + 1}/{total_experiments}")
        logger.info(
            f"==> Config: Imputation={imputation}, Features={features}, Model={model}, SeqLen={seq_len}, Period={period}")
        print("=" * 80)

        # Cria uma cópia profunda da configuração base para este run
        run_cfg = deepcopy(base_cfg)

        # Atualiza a configuração com os valores da combinação atual
        OmegaConf.update(run_cfg, "imputation", f"${{oc.load:configs/imputation/{imputation}.yaml}}")
        OmegaConf.update(run_cfg, "feature_set", f"${{oc.load:configs/feature_set/{features}.yaml}}")
        OmegaConf.update(run_cfg, "model", f"${{oc.load:configs/model/{model}.yaml}}")
        OmegaConf.update(run_cfg, "experiment", f"${{oc.load:configs/experiment/{seq_len}.yaml}}")
        OmegaConf.update(run_cfg, "period", f"${{oc.load:configs/period/{period}.yaml}}")

        # Resolve todas as interpolações do Hydra
        run_cfg_resolved = OmegaConf.to_container(run_cfg, resolve=True)
        run_cfg_final = OmegaConf.create(run_cfg_resolved)

        # Executa o sub-fluxo de preparação de dados
        dataset_path = data_preparation_flow(cfg_full=run_cfg_final)

        # Submete o sub-fluxo de treinamento e coleta o future
        run_name = f"train-{model}-{imputation}-{features}-{seq_len}-{period}"
        future = model_training_flow.submit(
            dataset_path=dataset_path,
            cfg_full=run_cfg_final,
            flow_run_name=run_name
        )
        submitted_runs.append(future)

    logger.info(f"Todos os {len(submitted_runs)} experimentos foram submetidos. Aguardando conclusão...")
    # Aguarda a conclusão de todos os sub-fluxos antes de terminar o fluxo principal
    wait(submitted_runs)
    logger.info("Todos os experimentos foram concluídos com sucesso.")