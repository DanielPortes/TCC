import pandas as pd
from prefect import task, get_run_logger
from typing import List, Dict


@task(name="Consolidate and Clean Raw Data")
def consolidate_and_clean_data_task(
        data_root: str,
        raw_files: Dict[str, str],
        use_cols: List[str],
        output_filename: str
) -> str:
    logger = get_run_logger()
    all_dfs = []

    logger.info("Iniciando consolidação dos dados brutos de cada estação...")
    for estacao, filename in raw_files.items():
        try:
            path = f"{data_root}/raw/{filename}"
            # Certifique-se que o CSV bruto tenha 'Data e Hora' como coluna
            df = pd.read_csv(path, low_memory=False)
            logger.info(f"Lido arquivo '{filename}' para a estação '{estacao}'.")

            # Garante que as colunas existem antes de selecionar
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

    df_consolidated['Data e Hora'] = pd.to_datetime(df_consolidated['Data e Hora'])
    df_consolidated.sort_values(by=['Estacao', 'Data e Hora'], inplace=True)
    df_consolidated.reset_index(drop=True, inplace=True)

    # Pivotando o DataFrame para o formato wide
    df_wide = df_consolidated.pivot(index='Data e Hora', columns='Estacao',
                                    values=[col for col in use_cols if col != 'Data e Hora'])
    # Aplainando os MultiIndex das colunas: ('PM2.5', 'Cascata') -> 'PM2.5_Cascata'
    df_wide.columns = ['_'.join(col).strip() for col in df_wide.columns.values]

    # Reordenar colunas para consistência
    df_wide = df_wide.reindex(sorted(df_wide.columns), axis=1)

    output_path = f"{data_root}/{output_filename}"
    df_wide.to_csv(output_path)
    logger.info(f"Dados brutos consolidados e pivotados salvos em: {output_path}")
    logger.info(f"Colunas geradas: {list(df_wide.columns)}")

    return output_path