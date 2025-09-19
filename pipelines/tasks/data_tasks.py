# Arquivo: pipelines/tasks/data_tasks.py

import os
import hashlib
import json
from typing import Dict, Any
import pandas as pd
import numpy as np
from prefect import task, get_run_logger
from omegaconf import DictConfig
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, IterativeImputer
import mlflow
from pipelines.tasks.data_preprocessing_tasks import consolidate_and_clean_data_task
from src.data.processing import (
    load_and_pivot_raw_data,
    add_time_features,
    add_lag_features,
)


def _stable_dict_to_str(d: Dict[str, Any]) -> str:
    return json.dumps(d, sort_keys=True)


def _get_file_hash(file_path: str) -> str:
    sha256_hash = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    except FileNotFoundError:
        return "file_not_found"


@task(name="Get Data Config Hash")
def get_data_config_hash_task(config: Dict[str, Any], data_path: str) -> str:
    logger = get_run_logger()
    file_hash = _get_file_hash(data_path)
    logger.info(f"Hash do arquivo de dados '{os.path.basename(data_path)}': {file_hash[:12]}...")
    config_str = _stable_dict_to_str(config)
    combined_str = config_str + file_hash
    hash_obj = hashlib.sha256(combined_str.encode())
    config_hash = hash_obj.hexdigest()[:12]
    logger.info(f"Gerado hash combinado para dados e configuração: {config_hash}")
    return config_hash


@task(name="Impute Data")
def impute_data_task(
        consolidated_data_path: str,
        cfg_imputation: DictConfig,
        cfg_data_source: DictConfig,
) -> pd.DataFrame:
    logger = get_run_logger()
    method = cfg_imputation.name
    logger.info(f"Aplicando método de imputação: {method}")

    if method == "saits":
        logger.info("SAITS selecionado. Carregando dataset pré-imputado.")
        imputed_path = os.path.join(cfg_data_source.data_root, cfg_data_source.imputed_csv_name)
        if not os.path.exists(imputed_path):
            raise FileNotFoundError(
                f"Arquivo de dados imputado por SAITS não encontrado em '{imputed_path}'. "
                "Execute o pipeline de imputação SAITS primeiro."
            )
        df_wide = pd.read_csv(imputed_path, index_col=0, parse_dates=True)
    else:
        df_wide = pd.read_csv(consolidated_data_path, index_col=0, parse_dates=True)
        if method == "knn":
            imputer = KNNImputer(**cfg_imputation.params)
            df_imputed_values = imputer.fit_transform(df_wide)
            df_wide = pd.DataFrame(df_imputed_values, index=df_wide.index, columns=df_wide.columns)
            logger.info("Imputação com KNN concluída.")
        elif method == "iterative":
            imputer = IterativeImputer(**cfg_imputation.params)
            df_imputed_values = imputer.fit_transform(df_wide)
            df_wide = pd.DataFrame(df_imputed_values, index=df_wide.index, columns=df_wide.columns)
            logger.info("Imputação com IterativeImputer (MICE) concluída.")
        elif method == "mean":
            df_wide = df_wide.fillna(df_wide.mean())
            logger.info("Imputação com a média concluída.")
        else:
            raise ValueError(f"Método de imputação '{method}' não suportado.")

    # Pivotar de volta para o formato longo para processamento posterior
    stubnames = list(cfg_data_source.use_cols)
    stubnames.remove('Data e Hora')

    df_long = pd.wide_to_long(
        df_wide.reset_index().rename(columns={'index': 'Data e Hora'}),
        stubnames=stubnames,
        i="Data e Hora",
        j="Estacao",
        sep="_",
        suffix='\\w+'
    ).reset_index()

    # Aplicar filtros de período
    df_filtered = df_long[
        (df_long['Data e Hora'] >= pd.to_datetime(cfg_data_source.start_date)) &
        (df_long['Data e Hora'] <= pd.to_datetime(cfg_data_source.end_date))
        ].copy()
    if cfg_data_source.exclude_covid_period:
        covid_start = pd.to_datetime("2020-03-01")
        covid_end = pd.to_datetime("2021-06-30")
        mask = ~df_filtered['Data e Hora'].between(covid_start, covid_end)
        df_filtered = df_filtered[mask]

    return df_filtered.reset_index(drop=True)


@task(name="Create Features")
def create_features_task(df: pd.DataFrame, cfg_features: DictConfig, cfg_data_source: DictConfig) -> pd.DataFrame:
    logger = get_run_logger()

    # 1. Seleção de Features baseada na configuração
    # Se 'use_cols' não estiver no config do feature set, usa todas as colunas do data_source
    feature_cols = cfg_features.get("use_cols", cfg_data_source.use_cols)

    # Garante que colunas essenciais e o alvo estejam presentes
    essential_cols = ['Data e Hora', 'Estacao', cfg_data_source.target_col]
    final_cols = list(set(feature_cols + essential_cols))

    df_selected = df[final_cols]
    logger.info(f"Selecionado feature set '{cfg_features.name}' com {len(df_selected.columns)} colunas.")

    # 2. Criação de Features Temporais e de Lag
    logger.info(f"Criando features: fourier_order={cfg_features.fourier_order}, use_lag_24={cfg_features.use_lag_24}")
    df_featured = add_time_features(df_selected, fourier_order=cfg_features.fourier_order)
    if cfg_features.use_lag_24:
        df_featured = add_lag_features(df_featured, cfg_data_source.target_col, lags=list(range(1, 25)))

    df_featured = df_featured.dropna().reset_index(drop=True)
    logger.info(f"Criação de features concluída. Shape final do dataset: {df_featured.shape}")
    return df_featured

@task(
    name="Save Processed Dataset",
    cache_key_fn=lambda context, params: params["config_hash"],
    retries=1,
    retry_delay_seconds=5,
    persist_result=True,
)
def save_processed_dataset_task(df: pd.DataFrame, config_hash: str) -> str:
    logger = get_run_logger()
    save_dir = "data/processed"
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, f"dataset_{config_hash}.csv")
    df.to_csv(file_path, index=False)
    logger.info(f"Dataset processado salvo em: {file_path}")
    return file_path


# <<< TASK COMPLETAMENTE REFATORADA ABAIXO >>>
@task(name="Create Consolidated Report")
def create_consolidated_report_task(experiment_name: str) -> str:
    logger = get_run_logger()
    logger.info(f"Buscando resultados no MLflow para o experimento: '{experiment_name}'")
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            msg = f"ERRO: Experimento '{experiment_name}' não encontrado no MLflow."
            logger.error(msg)
            return f"# Relatório de Experimentos\n\n{msg}"

        runs_df = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.mlflow.parentRunId IS NULL"
        )
        if runs_df.empty:
            msg = "Nenhuma run encontrada para análise."
            logger.warning(msg)
            return f"# Relatório de Experimentos\n\n{msg}"

        # Colunas base que sempre queremos
        base_metric_cols = [
            "metrics.test/overall_mae",
            "metrics.test/overall_rmse",
            "metrics.test/overall_r2"
        ]
        param_cols = [
            "params.model.name",
            "params.imputation.name",
            "params.feature_set.name",
            "params.experiment.name",
            "params.period.name"
        ]

        # Encontra dinamicamente as colunas de métricas por estação (ex: metrics.test/Cascata_mae)
        station_metric_cols = [col for col in runs_df.columns if
                               col.startswith('metrics.test/') and '_mae' in col and 'overall' not in col]

        # Monta a lista final de colunas
        relevant_cols = base_metric_cols + sorted(station_metric_cols) + param_cols

        # Filtra apenas as colunas que realmente existem no DataFrame de runs
        relevant_cols_exist = [col for col in relevant_cols if col in runs_df.columns]

        report_df = runs_df[relevant_cols_exist].copy()

        # Renomeação dinâmica das colunas para o relatório
        rename_dict = {
            "metrics.test/overall_mae": "MAE Geral",
            "metrics.test/overall_rmse": "RMSE Geral",
            "metrics.test/overall_r2": "R² Geral",
            "params.model.name": "Modelo",
            "params.imputation.name": "Imputação",
            "params.feature_set.name": "Features",
            "params.experiment.name": "Janela",
            "params.period.name": "Período",
        }
        for col in station_metric_cols:
            # Transforma 'metrics.test/Cascata_mae' em 'MAE (Cascata)'
            try:
                station_name = col.split('/')[1].split('_')[0]
                rename_dict[col] = f"MAE ({station_name})"
            except IndexError:
                # Caso o nome da métrica não siga o padrão esperado
                rename_dict[col] = col

        report_df.rename(columns=rename_dict, inplace=True)

        # Ordena pela métrica principal e remove colunas que não foram renomeadas (se houver)
        final_cols_order = [rename_dict[col] for col in relevant_cols_exist if col in rename_dict]
        report_df = report_df[final_cols_order]
        report_df = report_df.sort_values("MAE Geral", ascending=True).reset_index(drop=True)

        markdown_content = f"# Relatório Final de TCC - Campanha de Experimentos\n\n"
        markdown_content += f"## Resumo dos Resultados para o Experimento: `{experiment_name}`\n\n"
        markdown_content += "A tabela abaixo mostra o desempenho de cada combinação de experimento, ordenada pelo Mean Absolute Error (MAE) geral no conjunto de teste.\n\n"
        markdown_table = report_df.to_markdown(index=False, floatfmt=".4f")
        markdown_content += markdown_table
        logger.info("Relatório em Markdown gerado com sucesso.")
        return markdown_content
    except Exception as e:
        msg = f"Ocorreu um erro ao gerar o relatório: {e}"
        logger.error(msg, exc_info=True)
        return f"# Erro no Relatório\n\n{msg}"