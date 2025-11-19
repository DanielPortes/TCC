import itertools
import mlflow
from pathlib import Path
from copy import deepcopy
from omegaconf import DictConfig, OmegaConf
from prefect import flow, task, get_run_logger, serve
from prefect.futures import wait
from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.flows.model_training import model_training_flow
from pipelines.flows.baseline_flow import baseline_flow
from pipelines.tasks.data_tasks import create_consolidated_report_task
import subprocess
from hydra import compose, initialize_config_dir
from hydra.errors import MissingConfigException

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def _flatten_dict(d, parent_key='', sep='.'):
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def set_or_create_mlflow_experiment(experiment_name: str):
    try:
        mlflow.set_experiment(experiment_name)
    except mlflow.exceptions.MlflowException as e:
        if "a deleted experiment" in str(e):
            logger = get_run_logger()
            logger.warning(f"Experimento '{experiment_name}' foi deletado. Tentando restaurar ou recriar.")
            client = mlflow.tracking.MlflowClient()
            try:
                experiment = client.get_experiment_by_name(experiment_name)
                if experiment and experiment.lifecycle_stage == 'deleted':
                    client.restore_experiment(experiment.experiment_id)
                    logger.info(f"Experimento '{experiment_name}' restaurado com sucesso.")
                    mlflow.set_experiment(experiment_name)
                else:
                    raise e
            except Exception as restore_e:
                logger.error(
                    f"Falha ao restaurar o experimento. Erro: {restore_e}. Será necessário limpar a pasta 'mlruns' manualmente.")
                raise
        else:
            raise e


@task(name="Run Single Experiment", log_prints=True, retries=1, retry_delay_seconds=10)
def run_single_experiment_task(cfg_full: DictConfig):
    logger = get_run_logger()

    OmegaConf.set_struct(cfg_full, False)

    run_name_tag = (
        f"{cfg_full.model.name}_{cfg_full.imputation.name}_"
        f"{cfg_full.feature_set.name}_{cfg_full.experiment.name}_{cfg_full.period.name}"
    )

    OmegaConf.update(cfg_full, "run_name_tag", run_name_tag)

    logger.info(f"Iniciando campanha de experimento para a configuração: {run_name_tag}")
    with mlflow.start_run(run_name=run_name_tag) as parent_run:
        parent_run_id = parent_run.info.run_id
        logger.info(f"Criado Parent Run no MLflow: {run_name_tag} (ID: {parent_run_id})")
        try:
            git_commit = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).strip().decode('utf-8')
            mlflow.set_tag("git_commit", git_commit)
        except Exception:
            mlflow.set_tag("git_commit", "unknown")
        is_dry_run = "DryRun" in cfg_full.mlflow.experiment_name
        params_to_log = {
            "model": OmegaConf.to_container(cfg_full.model, resolve=True),
            "imputation": OmegaConf.to_container(cfg_full.imputation, resolve=True),
            "feature_set": OmegaConf.to_container(cfg_full.feature_set, resolve=True),
            "experiment": OmegaConf.to_container(cfg_full.experiment, resolve=True),
            "period": OmegaConf.to_container(cfg_full.period, resolve=True),
        }
        mlflow.log_params(_flatten_dict(params_to_log))
        logger.info("Parâmetros da configuração registrados no MLflow.")
        mlflow.set_tag("dry_run", is_dry_run)
        mlflow.set_tag("run_type", "Parent Experiment")
        config_content = OmegaConf.to_yaml(cfg_full)
        mlflow.log_text(config_content, "full_config.yaml")
        dataset_path = data_preparation_flow(cfg_full=cfg_full)
        logger.info("--> Disparando fluxos de treinamento (Deep Learning e Baseline)...")
        model_metrics = model_training_flow(
            dataset_path=dataset_path, cfg_full=cfg_full, parent_run_id=parent_run_id
        )
        baseline_metrics = baseline_flow(
            dataset_path=dataset_path,
            cfg_full=cfg_full,
            parent_run_id=parent_run_id
        )
        logger.info("Fluxos de treinamento concluídos. Processando e logando resultados...")
        if model_metrics:
            mlflow.log_metrics(model_metrics)
            logger.info(f"Métricas do modelo de Deep Learning registradas: {model_metrics}")
        else:
            logger.warning("O fluxo de treinamento do modelo não retornou métricas.")
        if baseline_metrics:
            metrics_to_log = {f"baseline_{key.replace('test/', '')}": value for key, value in baseline_metrics.items()}
            mlflow.log_metrics(metrics_to_log)
            logger.info(f"Métricas do Baseline registradas: {metrics_to_log}")
        else:
            logger.warning("O fluxo do baseline não retornou métricas.")
    logger.info(f"Campanha para a configuração '{run_name_tag}' concluída.")


@flow(name="Generate Final Report Flow", log_prints=True)
def generate_final_report_flow(experiment_name: str) -> str:
    logger = get_run_logger()
    logger.info("Gerando relatório final de TCC com os resultados de todos os experimentos...")
    markdown_content = create_consolidated_report_task(experiment_name)
    logger.info("Relatório final gerado e salvo como um Artefato do Prefect!")
    return markdown_content


CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def _resolve_config_name(config_name: str, logger) -> str:
    """
    Hydra expects config names relative to the root config directory. We locate the
    requested YAML anywhere inside `configs/` and return the normalized relative path
    (without the .yaml suffix) so that includes/overrides keep working.
    """
    normalized = config_name.replace("\\", "/")
    candidate = CONFIGS_DIR / normalized
    if candidate.suffix != ".yaml":
        candidate = candidate.with_suffix(".yaml")
    if candidate.exists():
        resolved = candidate.relative_to(CONFIGS_DIR).with_suffix("").as_posix()
        if resolved != normalized.rstrip(".yaml"):
            logger.info(
                f"Config '{config_name}' localizado em subdiretório '{resolved}'."
            )
        return resolved

    for match in CONFIGS_DIR.rglob(f"{config_name}.yaml"):
        resolved = match.relative_to(CONFIGS_DIR).with_suffix("").as_posix()
        logger.info(
            f"Config '{config_name}' localizado em subdiretório '{resolved}'."
        )
        return resolved

    raise MissingConfigException(
        f"Não foi possível localizar o config '{config_name}'. "
        f"Verifique se o arquivo existe dentro de {CONFIGS_DIR}."
    )


def _unwrap_grouped_config(cfg: DictConfig, config_name: str) -> DictConfig:
    """
    When loading configs from subdirectories, Hydra will namespace them using the folder
    structure (e.g., campaigns/my_cfg -> cfg.campaigns.my_cfg). This helper unwraps that
    namespace so the rest of the pipeline can continue to expect the flattened schema.
    """
    if "/" not in config_name:
        return cfg
    parts = config_name.split("/")
    root_key = parts[0]
    if root_key not in cfg:
        return cfg
    group_cfg = cfg[root_key]
    if not isinstance(group_cfg, DictConfig):
        return cfg

    nested_cfg = group_cfg
    while isinstance(nested_cfg, DictConfig) and "" in nested_cfg:
        nested_cfg = nested_cfg[""]

    if not isinstance(nested_cfg, DictConfig):
        return cfg

    extra_keys = [key for key in group_cfg.keys() if key != ""]
    extras = OmegaConf.masked_copy(group_cfg, extra_keys) if extra_keys else None
    base_copy = OmegaConf.create(OmegaConf.to_container(nested_cfg, resolve=False))
    flat_cfg = OmegaConf.merge(base_copy, extras) if extras else base_copy

    if isinstance(flat_cfg, DictConfig) and "" in flat_cfg:
        OmegaConf.set_struct(flat_cfg, False)
        del flat_cfg[""]
        OmegaConf.set_struct(flat_cfg, True)

    return flat_cfg


@flow(name="Main TCC Experiment Flow", log_prints=True)
def main_experiment_flow(config_name: str = "config"):
    logger = get_run_logger()
    resolved_config_name = _resolve_config_name(config_name, logger)
    logger.info(f"Iniciando fluxo com a configuração: '{resolved_config_name}'")
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        raw_cfg = compose(config_name=resolved_config_name)
    base_cfg = _unwrap_grouped_config(raw_cfg, resolved_config_name)

    set_or_create_mlflow_experiment(base_cfg.mlflow.experiment_name)

    if "pipeline" in base_cfg and base_cfg.pipeline:

        logger.info("MODO CAMPANHA: Iniciando...")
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
        logger.info(f"MODO CAMPANHA: {total_experiments} experimentos a serem submetidos.")

        configs_to_run = []
        for (imputation, features, model, seq_len, period) in experiment_combinations:
            run_cfg = deepcopy(base_cfg)
            OmegaConf.set_struct(run_cfg, False)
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
            OmegaConf.set_struct(run_cfg_final, True)
            configs_to_run.append(run_cfg_final)

        if configs_to_run:
            logger.info(f"Submetendo {len(configs_to_run)} experimento(s) para o work pool...")
            futures = run_single_experiment_task.map(cfg_full=configs_to_run)
            wait(futures)
            logger.info("Todos os experimentos submetidos foram concluídos.")
        else:
            logger.warning("Nenhuma combinação de experimento foi gerada.")

    else:

        logger.info("MODO EXECUÇÃO ÚNICA: Rodando com a configuração especificada.")

        run_single_experiment_task(cfg_full=base_cfg)

    generate_final_report_flow(base_cfg.mlflow.experiment_name)
    logger.info("Fluxo principal concluído!")


if __name__ == "__main__":
    main_deployment = main_experiment_flow.to_deployment(
        name="main-experiment-flow",
        parameters={"config_name": "config"},
        description="Executa a campanha completa de experimentos de TCC.",
    )
    dry_run_deployment = main_experiment_flow.to_deployment(
        name="dry-run-flow",
        parameters={"config_name": "dry_run_config"},
        description="Executa uma versão rápida (dry-run) da campanha de experimentos.",
    )
    single_run_deployment = main_experiment_flow.to_deployment(
        name="run-single-config",
        description="Executa um único experimento baseado no config_name fornecido.",
    )
    serve(main_deployment, dry_run_deployment, single_run_deployment)
