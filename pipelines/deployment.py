from prefect.deployments import Deployment
from pipelines.flows.main_experiment import main_experiment_flow


def build_deployment():
    """Cria e aplica a implantação do fluxo principal no Prefect."""

    deployment = Deployment.build_from_flow(
        flow=main_experiment_flow,
        name="TCC PM2.5 Mega-Experiment",
        work_queue_name="default",
        # Define os parâmetros padrão que podem ser sobrescritos na UI ou CLI
        parameters={
            "imputation_methods": ["saits"],
            "feature_sets": ["full_with_lags", "base_meteo"],
            "model_names": ["seq2seq_attention", "lstm_direct"],
            "seq_lens": ["seq_len_long"]
        },
        tags=["tcc", "pm2.5", "mlops"]
    )

    # Aplica a implantação, registrando-a na API do Prefect
    deployment.apply()
    print("Implantação 'TCC PM2.5 Mega-Experiment' criada e aplicada com sucesso!")


if __name__ == "__main__":
    build_deployment()