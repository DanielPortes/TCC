# File: pipelines/flows/main_experiment.py

import itertools
from copy import deepcopy

from prefect import flow
from omegaconf import OmegaConf

# Importamos os sub-fluxos que acabamos de definir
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
    Orquestra a execução de uma matriz de experimentos de ponta a ponta.
    """
    # Carrega a configuração base
    base_cfg = OmegaConf.load("configs/config.yaml")

    # Gera todas as combinações a partir das listas no arquivo de configuração
    experiment_combinations = list(itertools.product(
        imputation_methods, feature_sets, model_names, seq_lens
    ))

    for i, (imputation, features, model, seq_len) in enumerate(experiment_combinations):
        print(f"\n--- Iniciando Experimento {i + 1}/{len(experiment_combinations)} ---")
        print(f"Config: Imputation={imputation}, Features={features}, Model={model}, SeqLen={seq_len}")

        # Cria uma cópia profunda para evitar modificar a configuração base
        run_cfg = deepcopy(base_cfg)

        # Usa o resolver do OmegaConf para carregar dinamicamente as configurações
        # para esta combinação específica.
        OmegaConf.update(run_cfg, "imputation", f"${{oc.load:configs/imputation/{imputation}.yaml}}")
        OmegaConf.update(run_cfg, "feature_set", f"${{oc.load:configs/feature_set/{features}.yaml}}")
        OmegaConf.update(run_cfg, "model", f"${{oc.load:configs/model/{model}.yaml}}")
        OmegaConf.update(run_cfg, "experiment", f"${{oc.load:configs/experiment/{seq_len}.yaml}}")

        # Primeiro, executa o fluxo de preparação de dados.
        # Este fluxo é cacheado, então só será executado de fato se a
        # combinação de (imputation, features) for nova.
        dataset_path = data_preparation_flow(cfg_full=run_cfg)

        # Em seguida, submete o fluxo de treinamento do modelo.
        # .submit() permite a execução assíncrona/paralela.
        model_training_flow.submit(
            dataset_path=dataset_path,
            cfg_full=run_cfg
        )
        # Nota: Em um ambiente de produção, poderíamos coletar os "futures"
        # retornados por .submit() e adicionar uma tarefa final (ex: `summarize_results`)
        # que depende da conclusão de todos os `model_training_flow` submetidos.