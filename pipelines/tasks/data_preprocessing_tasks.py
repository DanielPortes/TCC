import os
import hashlib
import json
import uuid
import pandas as pd
from prefect import task, get_run_logger
from typing import List, Dict, Any, Optional


def _resolve_raw_file_path(data_root: str, filename: str) -> str:
    """
    Resolve raw file path allowing either:
    - data_root/raw/filename (legacy)
    - data_root/filename (when raw_files already include subpaths like organized/...)
    - absolute path (filename is absolute)
    """
    if os.path.isabs(filename) and os.path.exists(filename):
        return filename

    candidates = [
        os.path.join(data_root, "raw", filename),
        os.path.join(data_root, filename),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    # Fallback for error reporting
    return candidates[0]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names to the canonical accented form expected by feature engineering.
    This keeps backward compatibility while allowing newer datasets with unaccented headers.
    """
    rename_map = {
        "Direcao do Vento": "Direção do Vento",
        "Precipitacao": "Precipitação",
        "Radiacao Solar": "Radiação Solar",
        "Pressao Atmosferica": "Pressão Atmosférica",
    }

    for src, dst in rename_map.items():
        if src in df.columns and dst not in df.columns:
            df = df.rename(columns={src: dst})
        elif src in df.columns and dst in df.columns:
            df = df.drop(columns=[src])

    return df


def _canonicalize_requested_col(col: str) -> str:
    rename_map = {
        "Direcao do Vento": "Direção do Vento",
        "Precipitacao": "Precipitação",
        "Radiacao Solar": "Radiação Solar",
        "Pressao Atmosferica": "Pressão Atmosférica",
    }
    return rename_map.get(str(col), str(col))


def _expected_consolidated_columns(raw_files: Dict[str, str], use_cols: List[str]) -> set[str]:
    value_cols = [
        _canonicalize_requested_col(col)
        for col in use_cols
        if _canonicalize_requested_col(col) != "Data e Hora"
    ]
    return {
        f"{col}_{estacao}"
        for estacao in raw_files.keys()
        for col in value_cols
    }


def _existing_consolidated_matches_config(
        output_path: str,
        raw_files: Dict[str, str],
        use_cols: List[str],
) -> tuple[bool, str]:
    try:
        df_check = pd.read_csv(output_path, index_col=0, nrows=5)
    except Exception as exc:
        return False, f"arquivo corrompido ou ilegivel: {exc}"

    if len(df_check) == 0:
        return False, "arquivo existente nao contem linhas"

    expected_cols = _expected_consolidated_columns(raw_files, use_cols)
    actual_cols = set(df_check.columns)
    extra_cols = sorted(actual_cols - expected_cols)
    missing_cols = sorted(expected_cols - actual_cols)

    if extra_cols or missing_cols:
        parts = []
        if extra_cols:
            parts.append(f"colunas extras={extra_cols}")
        if missing_cols:
            parts.append(f"colunas ausentes={missing_cols}")
        return False, "; ".join(parts)

    return True, "ok"


def _consolidation_cache_key_fn(context, params: Dict[str, Any]) -> str:
    """
    Cache key para consolidação usando Prefect 3.x cache_key_fn.

    Inclui:
    - Hash dos arquivos brutos de entrada
    - Hash das colunas selecionadas
    - Nome do arquivo de saída
    """
    data_root = params.get("data_root", "")
    raw_files = params.get("raw_files", {})
    use_cols = params.get("use_cols", [])
    output_filename = params.get("output_filename", "")
    disable_cache = bool(params.get("disable_cache", False)) or os.environ.get("DISABLE_DATASET_CACHE", "0") == "1"

    if disable_cache:
        return f"Consolidate_NoCache_{uuid.uuid4().hex}"

    # Hash dos arquivos de entrada
    file_hashes = []
    for estacao, filename in sorted(raw_files.items()):
        path = _resolve_raw_file_path(data_root, filename)
        if os.path.exists(path):
            sha256 = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha256.update(chunk)
            file_hashes.append(f"{estacao}:{sha256.hexdigest()[:12]}")
        else:
            file_hashes.append(f"{estacao}:missing")

    relevant = {
        "files": file_hashes,
        "use_cols": sorted(use_cols),
        "output": output_filename,
    }

    serialized = json.dumps(relevant, sort_keys=True)
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:20]

    return f"Consolidate_{digest}"


@task(
    name="Consolidate and Clean Raw Data",
    cache_key_fn=_consolidation_cache_key_fn,
    persist_result=True,
)
def consolidate_and_clean_data_task(
        data_root: str,
        raw_files: Dict[str, str],
        use_cols: List[str],
        output_filename: str,
        disable_cache: bool = False,
) -> str:
    """
    Consolida múltiplos arquivos CSV brutos de estações de monitoramento em um
    único DataFrame pivotado (formato wide).

    Cache nativo do Prefect 3.x:
    - cache_key_fn: Gera chave baseada no conteúdo dos arquivos + config
    - persist_result: Persiste o caminho do arquivo de saída
    - Arquivo físico: Também verifica se já existe no disco
    """
    logger = get_run_logger()
    output_path = f"{data_root}/{output_filename}"
    use_cols = [_canonicalize_requested_col(col) for col in use_cols]

    # Verificar se arquivo consolidado já existe no disco (backup extra)
    if not disable_cache and os.path.exists(output_path):
        is_valid, reason = _existing_consolidated_matches_config(output_path, raw_files, use_cols)
        if is_valid:
            logger.info(f"♻️  Arquivo consolidado já existe: {output_path}")
            return output_path
        logger.warning(
            "⚠️  Arquivo consolidado existente não bate com a configuração atual "
            f"({reason}). Reprocessando..."
        )

    logger.info("📦 Consolidando dados brutos...")

    all_dfs = []

    logger.info("Iniciando consolidação dos dados brutos de cada estação...")

    for estacao, filename in raw_files.items():
        try:
            path = _resolve_raw_file_path(data_root, filename)
            df = pd.read_csv(path, low_memory=False)
            logger.info(f"Lido arquivo '{filename}' para a estação '{estacao}'.")

            df = _normalize_columns(df)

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
    duplicate_mask = df_consolidated.duplicated(subset=['Data e Hora', 'Estacao'], keep=False)
    duplicate_count = int(duplicate_mask.sum())
    if duplicate_count:
        logger.warning(
            "Encontradas %s linhas com Data e Hora/Estacao duplicadas; mantendo o ultimo registro por chave.",
            duplicate_count,
        )
        df_consolidated = df_consolidated.drop_duplicates(
            subset=['Data e Hora', 'Estacao'],
            keep='last',
        )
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
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df_wide.to_csv(output_path)

    logger.info(f"Dados brutos consolidados e pivotados salvos em: {output_path}")
    logger.info(f"Colunas geradas: {list(df_wide.columns)}")

    return output_path
