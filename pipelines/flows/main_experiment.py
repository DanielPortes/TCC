import itertools
from copy import deepcopy
from prefect import flow
from omegaconf import OmegaConf

from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.flows.model_training import model_training_flow


@flow(name="Main TCC Experiment Flow")
def main_experiment_flow(
        imputation_methods: list = ["saits"],
        feature_sets: list = ["full_with_lags"],
        model_names: list = ["seq2seq_attention", "lstm_direct"],
        seq_lens: list = ["seq_len_long"]
):
    """
    Fluxo principal que orquestra a execução de múltiplos experimentos,
    iterando sobre diferentes configurações de dados, features e modelos.
    """
    # Carrega a configuração base
    base_cfg = OmegaConf.load("configs/config.yaml")

    # Gera todas as combinações de experimentos
    experiment_combinations = list(itertools.product(
        imputation_methods, feature_sets, model_names, seq_lens
    ))

    for i, (imputation, features, model, seq_len) in enumerate(experiment_combinations):
        print(f"\n--- Iniciando Experimento {i + 1}/{len(experiment_combinations)} ---")
        print(f"Config: Imputation={imputation}, Features={features}, Model={model}, SeqLen={seq_len}")

        # Cria uma cópia da configuração para esta execução específica
        run_cfg = deepcopy(base_cfg)

        # Atualiza a configuração com os valores da iteração atual usando Hydra
        OmegaConf.update(run_cfg, "imputation", f"${{oc.load:configs/imputation/{imputation}.yaml}}")
        OmegaConf.update(run_cfg, "feature_set", f"${{oc.load:configs/feature_set/{features}.yaml}}")
        OmegaConf.update(run_cfg, "model", f"${{oc.load:configs/model/{model}.yaml}}")
        OmegaConf.update(run_cfg, "experiment", f"${{oc.load:configs/experiment/{seq_len}.yaml}}")

        # Etapa 1: Preparar os dados (será cacheado se a config for a mesma)
        dataset_path = data_preparation_flow(cfg_full=run_cfg)

        # Etapa 2: Treinar o modelo com os dados preparados
        # O sub-fluxo de treinamento é "fire-and-forget" aqui.
        # Prefect gerenciará sua execução assíncrona.
        model_training_flow.submit(
            dataset_path=dataset_path,
            cfg_full=run_cfg
        )

    # Onde a tarefa de relatório iria:
    # A agregação de resultados e geração de relatório seria uma tarefa final aqui,
    # que depende da conclusão de todos os `model_training_flow` submetidos.