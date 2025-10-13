import os
import pandas as pd
from prefect import task, get_run_logger
from typing import List, Dict

# Importações necessárias para a política de cache
from prefect.cache_policies import INPUTS, TASK_SOURCE
from prefect.transactions import IsolationLevel
from prefect.locking.filesystem import FileSystemLockManager
from prefect.settings import PREFECT_HOME

# Configuração da política de cache robusta para evitar race conditions
locks_dir = PREFECT_HOME.value() / "locks"
os.makedirs(locks_dir, exist_ok=True)
robust_cache_policy = (INPUTS + TASK_SOURCE).configure(
    isolation_level=IsolationLevel.SERIALIZABLE,
    lock_manager=FileSystemLockManager(lock_files_directory=locks_dir),
)


@task(
    name="Consolidate and Clean Raw Data",
    cache_policy=robust_cache_policy,
    persist_result=True
)
def consolidate_and_clean_data_task(
        data_root: str,
        raw_files: Dict[str, str],
        use_cols: List[str],
        output_filename: str
) -> str:
    """
    Consolida múltiplos arquivos CSV brutos de estações de monitoramento em um
    único DataFrame pivotado (formato wide).

    Esta tarefa é cacheada de forma robusta para evitar reprocessamento
    desnecessário quando os mesmos arquivos de entrada e configurações são usados.
    """
    logger = get_run_logger()
    all_dfs = []

    logger.info("Iniciando consolidação dos dados brutos de cada estação...")

    for estacao, filename in raw_files.items():
        try:
            path = f"{data_root}/raw/{filename}"
            df = pd.read_csv(path, low_memory=False)
            logger.info(f"Lido arquivo '{filename}' para a estação '{estacao}'.")

            # Seleciona apenas as colunas de interesse
            available_cols = [col for col in use_cols if col in df.columns]
            df = df[available_cols]
            df['Estacao'] = estacao
            all_dfs.append(df)
        except FileNotFoundError:
            logger.error(f"Arquivo não encontrado: {path}")
            raise

    if not all_dfs:
        raise ValueError("Nenhum arquivo de dados brutos foi carregado.")

    df_consolidated = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Dados consolidados. Total de {len(df_consolidated)} registros.")

    # Converte para datetime e ordena para garantir a consistência
    df_consolidated['Data e Hora'] = pd.to_datetime(df_consolidated['Data e Hora'])
    df_consolidated.sort_values(by=['Estacao', 'Data e Hora'], inplace=True)
    df_consolidated.reset_index(drop=True, inplace=True)

    # Pivota o DataFrame para o formato wide
    df_wide = df_consolidated.pivot(index='Data e Hora', columns='Estacao',
                                    values=[col for col in use_cols if col != 'Data e Hora'])

    # Renomeia as colunas para o formato 'Variavel_Estacao'
    df_wide.columns = ['_'.join(col).strip() for col in df_wide.columns.values]

    # Reordena as colunas alfabeticamente para garantir consistência
    df_wide = df_wide.reindex(sorted(df_wide.columns), axis=1)

    # Salva o arquivo consolidado
    output_path = f"{data_root}/{output_filename}"
    df_wide.to_csv(output_path)

    logger.info(f"Dados brutos consolidados e pivotados salvos em: {output_path}")
    logger.info(f"Colunas geradas: {list(df_wide.columns)}")

    return output_path