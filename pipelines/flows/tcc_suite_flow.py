from prefect import flow, get_run_logger
from pipelines.flows.main_experiment import main_experiment_flow


@flow(name="[DEPRECATED] TCC Suite Main Flow", log_prints=True)
def tcc_suite_flow(config_name: str = "config"):
    logger = get_run_logger()
    logger.warning(
        "AVISO: O fluxo 'tcc_suite_flow' está obsoleto. "
        "Redirecionando para o fluxo principal 'main_experiment_flow'. "
        "Por favor, atualize suas chamadas para usar 'main_experiment_flow' diretamente."
    )

    main_experiment_flow(config_name=config_name)


if __name__ == "__main__":
    tcc_suite_flow()