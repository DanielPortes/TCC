import itertools
import mlflow
from copy import deepcopy
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from prefect import flow, get_run_logger, serve
from prefect.runner.storage import LocalStorage
from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.flows.model_training import model_training_flow
from pipelines.flows.baseline_flow import baseline_flow
from pipelines.tasks.data_tasks import create_consolidated_report_task
import subprocess
from prefect.futures import PrefectFuture
from prefect.states import State
from prefect.transactions import transaction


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
            experiment = client.get_experiment_by_name(experiment_name)
            if experiment and experiment.lifecycle_stage == 'deleted':
                try:
                    client.restore_experiment(experiment.experiment_id)
                    logger.info(f"Experimento '{experiment_name}' restaurado com sucesso.")
                    mlflow.set_experiment(experiment_name)
                except Exception as restore_e:
                    logger.error(
                        f"Falha ao restaurar o experimento. Erro: {restore_e}. Será necessário limpar a pasta 'mlruns' manualmente.")
                    raise
            else:
                raise e
        else:
            raise e
def get_result_from_future_or_state(future_or_result):
    if isinstance(future_or_result, PrefectFuture):
        state = future_or_result.result()
    else:
        state = future_or_result
    if isinstance(state, State):
        return state.result()
    return future_or_result
@flow(name="Run Single Experiment", log_prints=True)
def run_single_experiment_flow(cfg_full: DictConfig):
    logger = get_run_logger()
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

        # ======================= INÍCIO DA CORREÇÃO =======================
        # Logar todos os parâmetros de configuração de forma achatada
        params_to_log = {
            "model": OmegaConf.to_container(cfg_full.model, resolve=True),
            "imputation": OmegaConf.to_container(cfg_full.imputation, resolve=True),
            "feature_set": OmegaConf.to_container(cfg_full.feature_set, resolve=True),
            "experiment": OmegaConf.to_container(cfg_full.experiment, resolve=True),
            "period": OmegaConf.to_container(cfg_full.period, resolve=True),
        }
        mlflow.log_params(_flatten_dict(params_to_log))
        logger.info("Parâmetros da configuração registrados no MLflow.")
        # ======================== FIM DA CORREÇÃO =========================

        mlflow.set_tag("dry_run", is_dry_run)
        mlflow.set_tag("run_type", "Parent Experiment")
        config_content = OmegaConf.to_yaml(cfg_full)
        mlflow.log_text(config_content, "full_config.yaml")

        # Inicia uma transação. Os resultados das tarefas cacheadas dentro dos sub-fluxos
        # só serão persistidos se todo o bloco 'with' for concluído com sucesso.
        # Se qualquer sub-fluxo falhar, a transação é revertida e nenhum cache é salvo.
        with transaction():
            logger.info("Iniciando transação atômica para preparação de dados e treinamento de modelos.")
            dataset_path_or_future = data_preparation_flow(cfg_full=cfg_full)
            dataset_path = get_result_from_future_or_state(dataset_path_or_future)

            logger.info("--> Disparando fluxo de treinamento do modelo de Deep Learning...")
            model_metrics_or_future = model_training_flow(
                dataset_path=dataset_path, cfg_full=cfg_full, parent_run_id=parent_run_id
            )
            logger.info("--> Disparando fluxo de treinamento do modelo Baseline (XGBoost)...")
            baseline_metrics_or_future = baseline_flow(
                dataset_path=dataset_path,
                cfg_full=cfg_full,
                parent_run_id=parent_run_id
            )

            # Aguarda os resultados dentro da transação
            model_metrics = get_result_from_future_or_state(model_metrics_or_future)
            baseline_metrics = get_result_from_future_or_state(baseline_metrics_or_future) if baseline_metrics_or_future else None

        logger.info("Transação concluída com sucesso. Processando e logando resultados...")

        if model_metrics:
            mlflow.log_metrics(model_metrics)
            logger.info(f"Métricas do modelo de Deep Learning registradas: {model_metrics}")
        else:
            logger.warning("O fluxo de treinamento do modelo não retornou métricas.")
        if baseline_metrics:
            metrics_to_log = {f"baseline_{key}": value for key, value in baseline_metrics.items()}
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
@flow(name="Main TCC Experiment Flow", log_prints=True)
def main_experiment_flow(dry_run: bool = False):
    logger = get_run_logger()
    config_path = "configs/dry_run_config.yaml" if dry_run else "configs/config.yaml"
    logger.info(f"MODO DRY-RUN: {dry_run}. Usando '{config_path}'.")
    base_cfg = OmegaConf.load(config_path)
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
    logger.info("Relatório final gerado e salvo como um Artefato do fluxo principal!")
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