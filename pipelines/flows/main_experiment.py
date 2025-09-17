# File: pipelines/flows/main_experiment.py

import itertools
from copy import deepcopy
from prefect import flow, get_run_logger
from omegaconf import OmegaConf, DictConfig

from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.flows.model_training import model_training_flow


@flow(name="Main TCC Experiment Flow", log_prints=True)
def main_experiment_flow():
    logger = get_run_logger()
    logger.info("Iniciando o fluxo principal do Mega-Experimento de TCC.")

    base_cfg = OmegaConf.load("configs/config.yaml")
    pipeline_cfg = base_cfg.pipeline

    experiment_combinations = list(itertools.product(
        pipeline_cfg.imputation_methods,
        pipeline_cfg.feature_sets,
        pipeline_cfg.model_names,
        pipeline_cfg.seq_lens
    ))

    logger.info(f"Total de {len(experiment_combinations)} experimentos a serem executados.")

    for i, (imputation, features, model, seq_len) in enumerate(experiment_combinations):
        print("\n" + "=" * 80)
        logger.info(f"Disparando Experimento {i + 1}/{len(experiment_combinations)}")
        logger.info(f"==> Config: Imputation={imputation}, Features={features}, Model={model}, SeqLen={seq_len}")
        print("=" * 80)

        run_cfg = deepcopy(base_cfg)

        # ANOTAÇÃO: Usando a sintaxe de resolvedores do Hydra para carregar dinamicamente
        # as configurações de cada componente do experimento.
        OmegaConf.update(run_cfg, "imputation", f"${{oc.load:configs/imputation/{imputation}.yaml}}")
        OmegaConf.update(run_cfg, "feature_set", f"${{oc.load:configs/feature_set/{features}.yaml}}")
        OmegaConf.update(run_cfg, "model", f"${{oc.load:configs/model/{model}.yaml}}")
        OmegaConf.update(run_cfg, "experiment", f"${{oc.load:configs/experiment/{seq_len}.yaml}}")

        # Resolva todas as referências para ter uma config completa e estática
        run_cfg_resolved = OmegaConf.to_container(run_cfg, resolve=True)
        run_cfg_final = OmegaConf.create(run_cfg_resolved)

        # 1. Preparar os dados (ou obter do cache)
        dataset_path = data_preparation_flow(cfg_full=run_cfg_final)

        # 2. Submeter o fluxo de treinamento do modelo para execução assíncrona
        model_training_flow.submit(
            dataset_path=dataset_path,
            cfg_full=run_cfg_final,
            # Damos um nome único à execução do fluxo para fácil identificação no dashboard do Prefect
            flow_run_name=f"train-{model}-{imputation}-{features}-{seq_len}"
        )

    logger.info("Todos os experimentos foram submetidos para execução.")


if __name__ == "__main__":
    main_experiment_flow()