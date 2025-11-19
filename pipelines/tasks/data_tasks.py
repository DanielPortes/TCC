import os
import hashlib
import json
from typing import Dict, Any, List, Tuple
import pandas as pd
from prefect import task, get_run_logger
from omegaconf import DictConfig
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.ensemble import RandomForestRegressor
import mlflow
from src.data.processing import (
    add_time_features,
    add_lag_features,
    filter_dataframe_by_period
)
from prefect.artifacts import create_markdown_artifact
import base64
from mlflow.tracking import MlflowClient
import tempfile
from prefect.settings import PREFECT_HOME
from prefect.cache_policies import INPUTS, TASK_SOURCE
from prefect.transactions import IsolationLevel
from prefect.locking.filesystem import FileSystemLockManager

locks_dir = PREFECT_HOME.value() / "locks"
os.makedirs(locks_dir, exist_ok=True)
robust_cache_policy = (INPUTS + TASK_SOURCE).configure(
    isolation_level=IsolationLevel.SERIALIZABLE,
    lock_manager=FileSystemLockManager(lock_files_directory=locks_dir),
)


def _parse_wide_columns(columns: List[str]) -> Tuple[List[str], List[Tuple[str, str]]]:
    """
    Returns a list of usable column names and their (variable, station) tuples.
    Columns that do not follow the <variable>_<station> convention are ignored.
    """
    parsed = []
    usable_cols = []
    for col in columns:
        if "_" not in col:
            continue
        variable, station = col.rsplit("_", 1)
        if not variable:
            continue
        usable_cols.append(col)
        parsed.append((variable, station))
    return usable_cols, parsed


def _wide_to_station_long(df_wide: pd.DataFrame, logger) -> pd.DataFrame:
    """
    Converts a pivoted wide dataframe (columns formatted as '<variavel>_<estacao>')
    back to a long format with explicit 'Estacao' column.
    """
    df_reset = df_wide.reset_index()
    if "Data e Hora" not in df_reset.columns:
        df_reset = df_reset.rename(columns={'index': 'Data e Hora'})
    df_reset["Data e Hora"] = pd.to_datetime(df_reset["Data e Hora"])

    value_cols = [col for col in df_reset.columns if col != "Data e Hora"]
    usable_cols, parsed = _parse_wide_columns(value_cols)
    if not parsed:
        raise ValueError(
            "Nenhuma coluna no formato '<variavel>_<estacao>' foi encontrada no dataset consolidado."
        )
    if len(usable_cols) != len(value_cols):
        skipped = sorted(set(value_cols) - set(usable_cols))
        if skipped:
            logger.warning(
                "Algumas colunas foram ignoradas por não seguirem o padrão '<variavel>_<estacao>': %s",
                skipped
            )

    multi_cols = pd.MultiIndex.from_tuples(parsed, names=["Variavel", "Estacao"])
    df_values = df_reset[usable_cols].copy()
    df_values.columns = multi_cols
    df_values.index = df_reset["Data e Hora"]
    df_values.index.name = "Data e Hora"

    df_long = (
        df_values
        .stack(level="Estacao", future_stack=True)
        .reset_index()
    )
    df_long.columns.name = None
    df_long = df_long.sort_values(["Data e Hora", "Estacao"]).drop_duplicates(
        subset=["Data e Hora", "Estacao"], keep="last"
    )
    return df_long


def _stable_dict_to_str(d: Dict[str, Any]) -> str:
    if not isinstance(d, dict):
        raise TypeError(f"Input must be a dict, but got {type(d)}")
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


@task(name="Impute Data", cache_policy=robust_cache_policy, persist_result=True)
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
        if method == "linear":
            df_wide = df_wide.interpolate(method='linear', limit_direction='forward')
            logger.info("Imputação com interpolação linear (forward) concluída.")
        elif method == "ffill":
            df_wide = df_wide.fillna(method='ffill').fillna(method='bfill')
            logger.info("Imputação com forward fill concluída.")
        elif method == "median" or method == "mean":
            logger.info(f"Iniciando imputação com '{method}' (temporalmente segura)...")
            n_total = len(df_wide)
            n_train = int(n_total * 0.7)
            df_train_part = df_wide.iloc[:n_train]
            if method == "median":
                fill_values = df_train_part.median()
                logger.info("Valores de preenchimento (mediana) calculados usando os primeiros 70% dos dados.")
            else:  # mean
                fill_values = df_train_part.mean()
                logger.info("Valores de preenchimento (média) calculados usando os primeiros 70% dos dados.")
            df_wide = df_wide.fillna(fill_values)
            logger.info(f"Imputação com '{method}' (temporalmente segura) concluída.")
        elif method == "knn":
            logger.warning("⚠️ AVISO CRÍTICO: KNN imputation usa informação de TODOS os vizinhos "
                           "no dataset, incluindo dados futuros. Isso pode causar data leakage em "
                           "avaliação de séries temporais. Considere usar 'linear' ou 'ffill'.")
            imputer = KNNImputer(**cfg_imputation.params)
            df_imputed_values = imputer.fit_transform(df_wide)
            df_wide = pd.DataFrame(df_imputed_values, index=df_wide.index, columns=df_wide.columns)
            logger.info("Imputação com KNN concluída.")
        elif method == "iterative":
            logger.warning("⚠️ AVISO CRÍTICO: Iterative imputation usa informação de TODAS as "
                           "observações no dataset. Isso pode causar data leakage em séries temporais.")
            imputer = IterativeImputer(**cfg_imputation.params)
            df_imputed_values = imputer.fit_transform(df_wide)
            df_wide = pd.DataFrame(df_imputed_values, index=df_wide.index, columns=df_wide.columns)
            logger.info("Imputação com IterativeImputer (MICE) concluída.")
        elif method == "rf":
            logger.warning("⚠️ AVISO CRÍTICO: Random Forest imputation usa informação de TODAS as "
                           "observações no dataset. Isso pode causar data leakage em séries temporais.")
            logger.info("Iniciando imputação com IterativeImputer e RandomForestRegressor. Isso pode levar tempo...")
            rf_estimator = RandomForestRegressor(
                n_estimators=cfg_imputation.params.estimator.n_estimators,
                max_features=cfg_imputation.params.estimator.max_features,
                n_jobs=cfg_imputation.params.estimator.n_jobs,
                random_state=cfg_imputation.params.estimator.random_state
            )
            imputer = IterativeImputer(
                estimator=rf_estimator,
                max_iter=cfg_imputation.params.max_iter,
                random_state=cfg_imputation.params.random_state
            )
            df_imputed_values = imputer.fit_transform(df_wide)
            df_wide = pd.DataFrame(df_imputed_values, index=df_wide.index, columns=df_wide.columns)
            logger.info("Imputação com Random Forest concluída.")
        else:
            raise ValueError(f"Método de imputação '{method}' não suportado. "
                             f"Opções: 'linear', 'ffill', 'median', 'mean', 'knn', 'iterative', 'rf', 'saits'")
    df_long = _wide_to_station_long(df_wide, logger)
    df_filtered = filter_dataframe_by_period(
        df=df_long,
        start_date=cfg_data_source.start_date,
        end_date=cfg_data_source.end_date,
        exclude_covid=cfg_data_source.exclude_covid_period
    )
    return df_filtered.reset_index(drop=True)


@task(name="Create Features", cache_policy=robust_cache_policy, persist_result=True)
def create_features_task(df: pd.DataFrame, cfg_features: DictConfig, cfg_data_source: DictConfig) -> pd.DataFrame:
    logger = get_run_logger()
    feature_cols = cfg_features.get("use_cols", cfg_data_source.use_cols)
    essential_cols = ['Data e Hora', 'Estacao', cfg_data_source.target_col]
    final_cols = list(set(feature_cols + essential_cols))
    df_selected = df[final_cols]
    logger.info(f"Selecionado feature set '{cfg_features.name}' com {len(df_selected.columns)} colunas.")
    df_processed = df_selected.copy()
    if cfg_features.get('use_time_features', False):
        fourier_order = cfg_features.get('fourier_order', 0)
        logger.info(f"Adicionando features de tempo. Ordem de Fourier: {fourier_order}.")
        df_processed = add_time_features(df_processed, fourier_order=fourier_order)
    if cfg_features.get('use_lag_24', False):
        logger.info("Adicionando features de lag (24h).")
        df_processed = add_lag_features(df_processed, cfg_data_source.target_col, lags=list(range(1, 25)))
    df_final = df_processed.dropna().reset_index(drop=True)
    logger.info(f"Criação de features concluída. Shape final do dataset: {df_final.shape}")
    return df_final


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


def _get_image_artifact_as_base64(run_id: str, artifact_path: str) -> str:
    client = MlflowClient()
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            local_path = client.download_artifacts(run_id, artifact_path, tmpdir)
            with open(local_path, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read()).decode()
            return f"data:image/png;base64,{encoded_string}"
        except Exception:
            return None


@task(name="Create Consolidated Report")
def create_consolidated_report_task(experiment_name: str) -> str:
    logger = get_run_logger()
    logger.info(f"Buscando resultados no MLflow para o experimento: '{experiment_name}'")
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if not experiment:
            error_md = f"# Erro no Relatório\n\nExperimento '{experiment_name}' não encontrado."
            create_markdown_artifact(
                key="relatorio-consolidado-tcc",
                markdown=error_md,
                description="Falha na geração do relatório."
            )
            return error_md
        all_runs_df = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        if all_runs_df.empty:
            empty_md = f"# Relatório de Experimentos\n\nNenhuma execução (run) encontrada para análise no experimento '{experiment_name}'."
            create_markdown_artifact(
                key="relatorio-consolidado-tcc",
                markdown=empty_md,
                description="Relatório de campanha de experimentos."
            )
            return empty_md
        if "tags.mlflow.parentRunId" in all_runs_df.columns:
            parent_run_mask = all_runs_df["tags.mlflow.parentRunId"].isna()
            runs_df = all_runs_df[parent_run_mask].copy()
        else:
            runs_df = all_runs_df.copy()
        if 'params.model.name' in runs_df.columns:
            runs_df = runs_df[runs_df['params.model.name'].notna()].copy()
        if runs_df.empty:
            logger.warning("Nenhuma execução pai (parent run) válida encontrada para análise.")
            return "# Relatório de Experimentos\n\nNenhuma execução pai (parent run) válida foi encontrada."
        if 'start_time' in runs_df.columns and 'tags.mlflow.runName' in runs_df.columns:
            logger.info(f"Encontrados {len(runs_df)} runs pais. Removendo duplicatas e mantendo os mais recentes...")
            runs_df = runs_df.sort_values('start_time', ascending=False)
            runs_df = runs_df.drop_duplicates(subset=['tags.mlflow.runName'], keep='first')
            logger.info(f"Restaram {len(runs_df)} runs únicos para o relatório.")
        param_cols = {
            "params.model.name": "Modelo", "params.imputation.name": "Imputação",
            "params.feature_set.name": "Features", "params.experiment.name": "Janela",
            "params.period.name": "Período",
        }
        metric_cols = {
            "metrics.test/overall_mae": "MAE Modelo",
            "metrics.test/overall_rmse": "RMSE Modelo",
            "metrics.test/overall_r2": "R² Modelo",
            "metrics.baseline_test/overall_mae": "MAE Baseline",
        }
        all_expected_cols = ["run_id", "tags.mlflow.runName"] + list(param_cols.keys()) + list(metric_cols.keys())
        for col in all_expected_cols:
            if col not in runs_df.columns:
                runs_df[col] = pd.NA
        report_df = runs_df[all_expected_cols].copy()
        report_df.rename(columns={**param_cols, **metric_cols}, inplace=True)
        report_df.dropna(subset=["MAE Modelo"], inplace=True)
        if report_df.empty:
            logger.warning("Nenhuma execução válida encontrada para determinar o melhor modelo.")
            return "# Relatório de Experimentos\n\nNenhuma execução com métricas válidas foi encontrada."
        report_df = report_df.sort_values("MAE Modelo", ascending=True).reset_index(drop=True)
        best_run_row_report = report_df.iloc[0]
        best_run_id = best_run_row_report['run_id']
        best_run_row_original = runs_df[runs_df['run_id'] == best_run_id].iloc[0]
        best_run_name = best_run_row_original['tags.mlflow.runName']
        best_mae_model = best_run_row_report['MAE Modelo']
        best_mae_baseline = best_run_row_report['MAE Baseline']
        tracking_uri = mlflow.get_tracking_uri()
        mlflow_url = tracking_uri if tracking_uri.startswith("http") else "http://127.0.0.1:5000"
        champion_run_link = f"{mlflow_url}/#/experiments/{experiment.experiment_id}/runs/{best_run_id}"
        markdown_content = f"""
# Relatório Final de TCC - Campanha de Experimentos
## 🏆 **Melhor Modelo (Champion)**
- **Configuração:** `{best_run_name}`
- **MAE Médio (Modelo):** **{best_mae_model:.4f}**
- **MAE Geral (Baseline):** {best_mae_baseline:.4f}
- **Link para a melhor execução:** [Ver Run no MLflow]({champion_run_link})
---
## 📊 **Tabela Comparativa de Resultados**
A tabela a seguir mostra o desempenho de todas as configurações testadas, ordenadas pelo melhor MAE (Mean Absolute Error) médio entre as estações.
"""
        report_df_for_md = report_df.copy()
        report_df_for_md['Link MLflow'] = report_df_for_md['run_id'].apply(
            lambda x: f"[Ver Run]({mlflow_url}/#/experiments/{experiment.experiment_id}/runs/{x})"
        )
        cols_for_table = [
            "Modelo", "Imputação", "Features", "Janela", "Período",
            "MAE Modelo", "RMSE Modelo", "R² Modelo", "MAE Baseline", "Link MLflow"
        ]
        numeric_cols_to_format = ["MAE Modelo", "RMSE Modelo", "R² Modelo", "MAE Baseline"]
        for col in numeric_cols_to_format:
            if col in report_df_for_md.columns:
                report_df_for_md[col] = pd.to_numeric(report_df_for_md[col], errors='coerce').map('{:.4f}'.format)
        report_df_for_md.fillna('-', inplace=True)
        final_cols_for_table = [col for col in cols_for_table if col in report_df_for_md.columns]
        markdown_table = report_df_for_md[final_cols_for_table].to_markdown(index=False)
        markdown_content += f"\n\n{markdown_table}\n\n"
        attention_plot_base64 = _get_image_artifact_as_base64(best_run_id, "attention_heatmap_best_case.png")
        if attention_plot_base64:
            markdown_content += f"""
---
## 🖼️ **Análise Visual do Champion: Pesos de Atenção (Melhor Caso)**
A imagem abaixo mostra o heatmap dos pesos de atenção para a melhor previsão do modelo campeão, indicando quais passos de tempo de entrada foram mais importantes para cada passo de tempo de saída.
![Attention Heatmap]({attention_plot_base64})
"""
        create_markdown_artifact(
            key="relatorio-consolidado-tcc",
            markdown=markdown_content,
            description="Relatório consolidado da campanha de experimentos para o TCC.",
        )
        logger.info("Relatório final consolidado gerado com sucesso!")
        return markdown_content
    except Exception as e:
        msg = f"Ocorreu um erro grave ao gerar o relatório: {e}"
        logger.error(msg, exc_info=True)
        error_md = f"# Erro no Relatório\n\n{msg}"
        create_markdown_artifact(
            key="relatorio-consolidado-tcc",
            markdown=error_md,
            description="Falha na geração do relatório."
        )
        return error_md
