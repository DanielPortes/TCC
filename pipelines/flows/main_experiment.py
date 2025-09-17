import itertools
from copy import deepcopy
from prefect import flow, get_run_logger
from prefect.context import get_run_context
from omegaconf import OmegaConf, DictConfig
from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.flows.model_training import model_training_flow
@flow(name="Main TCC Experiment Flow", log_prints=True)
def main_experiment_flow():
    logger = get_run_logger()
    logger.info("Iniciando o fluxo principal do Mega-Experimento de TCC.")
    base_cfg = OmegaConf.load("configs/config.yaml")
    try:
        run_context = get_run_context()
        if run_context and run_context.deployment and run_context.deployment.name == "dry-run-flow":
            base_cfg = OmegaConf.load("configs/dry_run_config.yaml")
            logger.info("MODO DRY-RUN DETECTADO. Usando 'dry_run_config.yaml'.")
    except (AttributeError, FileNotFoundError):
        pass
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
    for i, (imputation, features, model, seq_len, period) in enumerate(experiment_combinations):
        print("\n" + "=" * 80)
        logger.info(f"Disparando Experimento {i + 1}/{total_experiments}")
        logger.info(
            f"==> Config: Imputation={imputation}, Features={features}, Model={model}, SeqLen={seq_len}, Period={period}")
        print("=" * 80)
        run_cfg = deepcopy(base_cfg)
        OmegaConf.update(run_cfg, "imputation", f"${{oc.load:configs/imputation/{imputation}.yaml}}")
        OmegaConf.update(run_cfg, "feature_set", f"${{oc.load:configs/feature_set/{features}.yaml}}")
        OmegaConf.update(run_cfg, "model", f"${{oc.load:configs/model/{model}.yaml}}")
        OmegaConf.update(run_cfg, "experiment", f"${{oc.load:configs/experiment/{seq_len}.yaml}}")
        OmegaConf.update(run_cfg, "period", f"${{oc.load:configs/period/{period}.yaml}}")
        run_cfg_resolved = OmegaConf.to_container(run_cfg, resolve=True)
        run_cfg_final = OmegaConf.create(run_cfg_resolved)
        dataset_path = data_preparation_flow(cfg_full=run_cfg_final)
        run_name = f"train-{model}-{imputation}-{features}-{seq_len}-{period}"
        model_training_flow.submit(
            dataset_path=dataset_path,
            cfg_full=run_cfg_final,
            flow_run_name=run_name
        )
    logger.info("Todos os experimentos foram submetidos para execução.")
if __name__ == "__main__":
    main_experiment_flow.serve(
        name="TCC PM2.5 Mega-Experiment",
        tags=["tcc", "pm2.5", "mlops", "systematic-experiment"],
    )