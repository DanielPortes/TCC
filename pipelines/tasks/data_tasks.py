import os
import hashlib
import json
import re
import uuid
from typing import Dict, Any, List, Tuple
import pandas as pd
from prefect import task, get_run_logger
from omegaconf import DictConfig, OmegaConf
import mlflow
from src.data.processing import (
    add_time_features,
    add_lag_features,
    filter_dataframe_by_period,
    prepare_features,
    infer_end_training_date_for_holdout,
)
from src.data.imputation import (
    filter_wide_by_period,
    impute_wide_fit_train_transform_all,
)
from pipelines.utils.prefect_artifacts import create_markdown_artifact_on_root_flow
from pipelines.utils.disk_cache import (
    DiskCache,
    get_file_content_hash,
    _stable_hash,
)
import base64
from mlflow.tracking import MlflowClient
import tempfile
from prefect.settings import PREFECT_HOME
from pathlib import Path

# ============================================================================
# ESTRATÉGIA DE CACHE HÍBRIDA (Prefect 3.x + Disco)
# ============================================================================
# 1. cache_key_fn: Gera chave determinística para cache do Prefect
# 2. persist_result=True: Persiste resultado no storage do Prefect
# 3. Disco (backup): Para datasets processados finais (data/processed/)
#
# O cache_key_fn resolve o problema do DictConfig ter hash instável
# convertendo para dict Python puro antes de serializar.
# ============================================================================

# Cache em disco robusto (sobrevive a reinícios do worker)
_imputation_cache = DiskCache(namespace="imputation")
_features_cache = DiskCache(namespace="features")
DATA_PREP_CACHE_VERSION = "calendar_split_causal_v1"


def _dataset_cache_disabled(cfg_data_source: Any | None = None, *, explicit: Any | None = None) -> bool:
    if os.environ.get("DISABLE_DATASET_CACHE", "0") == "1":
        return True
    if explicit is not None:
        return bool(explicit)
    if cfg_data_source is None:
        return False
    if isinstance(cfg_data_source, DictConfig):
        return bool(cfg_data_source.get("disable_cache", False))
    if isinstance(cfg_data_source, dict):
        return bool(cfg_data_source.get("disable_cache", False))
    return False


def _normalize_cache_sequence(value: Any, *, sort_values: bool = False) -> list[Any]:
    if value is None:
        items: list[Any] = []
    elif isinstance(value, str):
        items = [value]
    else:
        items = list(value)

    if sort_values:
        return sorted(items)
    return items


def _infer_end_training_date(
    unique_dates,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    split_config: Dict[str, Any] | DictConfig | None = None,
):
    try:
        return infer_end_training_date_for_holdout(
            unique_dates,
            split_cfg=split_config,
            default_val_ratio=val_ratio,
            default_test_ratio=test_ratio,
        )
    except ValueError as exc:
        raise ValueError("Não foi possível inferir end_training_date (dataset muito pequeno).") from exc


def _make_stable_cache_key(context, params: Dict[str, Any]) -> str:
    """
    Gera chave de cache determinística para Prefect 3.x.

    Resolve o problema do DictConfig convertendo para dict Python
    e serializando com JSON ordenado.
    """
    task_name = context.task.name if hasattr(context, 'task') else "unknown"

    relevant = {}
    for key, value in params.items():
        # Pula campos não-determinísticos
        if key.startswith('_') or key in ('logger', 'context'):
            continue

        # Converte DictConfig para dict
        if isinstance(value, DictConfig):
            value = OmegaConf.to_container(value, resolve=True)
        elif isinstance(value, pd.DataFrame):
            # Hash do DataFrame baseado em conteúdo
            value = {
                'shape': value.shape,
                'columns': sorted(value.columns.tolist()),
                'hash': hashlib.sha256(
                    value.head(10).to_json().encode()
                ).hexdigest()[:12] if len(value) > 0 else 'empty'
            }
        elif isinstance(value, Path):
            value = str(value)

        relevant[key] = value

    # Serialização determinística
    serialized = json.dumps(relevant, sort_keys=True, default=str)
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:20]

    return f"{task_name}_{digest}"


def _parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        try:
            import fastparquet  # noqa: F401
            return True
        except Exception:
            return False


def _resolve_storage_cfg(storage_cfg: Dict[str, Any] | DictConfig | None) -> Dict[str, Any]:
    if storage_cfg is None:
        return {}
    if isinstance(storage_cfg, DictConfig):
        return OmegaConf.to_container(storage_cfg, resolve=True) or {}
    if isinstance(storage_cfg, dict):
        return storage_cfg
    return {}


def _resolve_dataset_format(storage_cfg: Dict[str, Any]) -> str:
    fmt = str(storage_cfg.get("format", "auto")).lower()
    if fmt == "auto":
        return "parquet" if _parquet_available() else "csv"
    if fmt in ("parquet", "csv", "pickle"):
        return fmt
    return "csv"


def _parse_wide_columns(columns: List[str], stations: List[str] | None = None) -> Tuple[List[str], List[Tuple[str, str]]]:
    parsed = []
    usable_cols = []
    stations_sorted = sorted(stations or [], key=len, reverse=True)
    for col in columns:
        if "_" not in col:
            continue
        variable = None
        station = None
        is_miss = False
        base_col = col
        if col.endswith("__miss"):
            base_col = col[:-6]
            is_miss = True
        if stations_sorted:
            for st in stations_sorted:
                suffix = f"_{st}"
                if base_col.endswith(suffix):
                    variable = base_col[: -len(suffix)]
                    station = st
                    break
        if variable is None or station is None:
            variable, station = base_col.rsplit("_", 1)
        if not variable:
            continue
        if is_miss:
            variable = f"{variable}__miss"
        usable_cols.append(col)
        parsed.append((variable, station))
    return usable_cols, parsed


def _wide_to_station_long(df_wide: pd.DataFrame, logger, stations: List[str] | None = None) -> pd.DataFrame:
    df_reset = df_wide.reset_index()
    if "Data e Hora" not in df_reset.columns:
        df_reset = df_reset.rename(columns={'index': 'Data e Hora'})

    df_reset["Data e Hora"] = pd.to_datetime(df_reset["Data e Hora"])
    value_cols = [col for col in df_reset.columns if col != "Data e Hora"]

    usable_cols, parsed = _parse_wide_columns(value_cols, stations=stations)
    if not parsed:
        raise ValueError("Nenhuma coluna no formato '<variavel>_<estacao>' foi encontrada.")

    multi_cols = pd.MultiIndex.from_tuples(parsed, names=["Variavel", "Estacao"])
    df_values = df_reset[usable_cols].copy()
    df_values.columns = multi_cols
    df_values.index = df_reset["Data e Hora"]

    df_long = (
        df_values
        .stack(level="Estacao", future_stack=True)
        .reset_index()
    )
    if stations:
        df_long = df_long[df_long["Estacao"].isin(stations)].copy()
    df_long = df_long.sort_values(["Data e Hora", "Estacao"]).drop_duplicates(
        subset=["Data e Hora", "Estacao"], keep="last"
    )
    return df_long


def _stable_dict_to_str(d: Dict[str, Any]) -> str:
    if not isinstance(d, dict):
        raise TypeError(f"Input must be a dict, but got {type(d)}")
    return json.dumps(d, sort_keys=True)


def _dataframe_signature_hash(df: pd.DataFrame | None) -> str:
    if isinstance(df, pd.DataFrame) and len(df) > 0:
        df_signature = f"{df.shape}:{sorted(df.columns.tolist())}:{df.iloc[:5].to_json()}"
        return hashlib.sha256(df_signature.encode()).hexdigest()[:12]
    return "empty"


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
    file_hash = _get_file_hash(data_path)
    config_payload = {
        "cache_version": DATA_PREP_CACHE_VERSION,
        "config": config,
    }
    config_str = _stable_dict_to_str(config_payload)
    combined_str = config_str + file_hash
    hash_obj = hashlib.sha256(combined_str.encode())
    return hash_obj.hexdigest()[:12]


def _imputation_cache_key_fn(context, params: Dict[str, Any]) -> str:
    """
    Cache key para imputação usando Prefect 3.x cache_key_fn.

    Inclui:
    - Hash do arquivo consolidado (conteúdo)
    - Hash da configuração de imputação
    - Hash dos campos relevantes de data_source
    """
    consolidated_path = params.get("consolidated_data_path", "")
    cfg_imputation = params.get("cfg_imputation", {})
    cfg_data_source = params.get("cfg_data_source", {})

    if _dataset_cache_disabled(cfg_data_source):
        return f"Impute_Data_NoCache_{uuid.uuid4().hex}"

    # Hash do arquivo
    file_hash = get_file_content_hash(consolidated_path)

    # Converter DictConfig para dict
    if isinstance(cfg_imputation, DictConfig):
        cfg_imputation = OmegaConf.to_container(cfg_imputation, resolve=True)
    if isinstance(cfg_data_source, DictConfig):
        cfg_data_source = OmegaConf.to_container(cfg_data_source, resolve=True)

    # Apenas campos relevantes para imputação
    relevant = {
        "cache_version": DATA_PREP_CACHE_VERSION,
        "file_hash": file_hash[:12],
        "imputation": cfg_imputation,
        "data_source": {
            "estacoes": _normalize_cache_sequence(cfg_data_source.get("estacoes"), sort_values=True),
            "start_date": cfg_data_source.get("start_date"),
            "end_date": cfg_data_source.get("end_date"),
            "exclude_covid_period": cfg_data_source.get("exclude_covid_period"),
            "end_training_date": cfg_data_source.get("end_training_date"),
            "val_ratio": cfg_data_source.get("val_ratio"),
            "test_ratio": cfg_data_source.get("test_ratio"),
            "split_strategy": cfg_data_source.get("split_strategy"),
            "train_years": _normalize_cache_sequence(cfg_data_source.get("train_years")),
            "val_years": _normalize_cache_sequence(cfg_data_source.get("val_years")),
            "test_years": _normalize_cache_sequence(cfg_data_source.get("test_years")),
        }
    }

    serialized = json.dumps(relevant, sort_keys=True, default=str)
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:20]

    return f"Impute_Data_{digest}"


@task(
    name="Impute Data",
    cache_key_fn=_imputation_cache_key_fn,
    persist_result=True,
)
def impute_data_task(
        consolidated_data_path: str,
        cfg_imputation: DictConfig,
        cfg_data_source: DictConfig,
) -> pd.DataFrame:
    """
    Task de imputação com cache nativo do Prefect 3.x.

    Estratégia de cache:
    1. cache_key_fn: Gera chave determinística baseada no conteúdo do arquivo + config
    2. persist_result: Persiste DataFrame no storage do Prefect
    3. Backup em disco: Via _imputation_cache para robustez extra
    """
    logger = get_run_logger()
    method_name = cfg_imputation.name

    logger.info(f"🔧 Processando imputação: {method_name}")

    # Carregar dados com DateTime Index explícito (necessário para interpolação)
    df_wide = pd.read_csv(consolidated_data_path, index_col=0, parse_dates=True)

    # Converter índice para datetime se não for
    if not isinstance(df_wide.index, pd.DatetimeIndex):
        df_wide.index = pd.to_datetime(df_wide.index)

    # Ordenar índice (crítico para métodos baseados em tempo)
    df_wide = df_wide.sort_index()

    # Filtra por período ANTES do fit, para evitar que o imputador "aprenda" fora do recorte experimental
    df_wide = filter_wide_by_period(
        df_wide=df_wide,
        start_date=cfg_data_source.get("start_date"),
        end_date=cfg_data_source.get("end_date"),
        exclude_covid=bool(cfg_data_source.get("exclude_covid_period", False)),
    )

    end_training_date = cfg_data_source.get("end_training_date", None)
    if end_training_date is None:
        # Fallback compatível com o split temporal do treino final:
        # reservamos validação e teste antes de imputar o bloco futuro.
        unique_dates = sorted(df_wide.index.unique())
        val_ratio = float(cfg_data_source.get("val_ratio", 0.15) or 0.15)
        test_ratio = float(cfg_data_source.get("test_ratio", 0.15) or 0.15)
        end_training_date = _infer_end_training_date(
            unique_dates,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            split_config=cfg_data_source,
        )
        logger.warning(
            "cfg_data_source.end_training_date ausente; inferindo automaticamente como "
            f"{pd.to_datetime(end_training_date).date()} "
            f"(val_ratio={val_ratio:.2f}, test_ratio={test_ratio:.2f} reservados ao futuro)."
        )

    params = cfg_imputation.get("params", {}) or {}
    result = impute_wide_fit_train_transform_all(
        df_wide=df_wide,
        method_name=method_name,
        end_training_date=end_training_date,
        params=params,
    )
    df_wide = result.df_imputed
    logger.info(f"Imputação aplicada com split interno (train_end={result.train_end.date()}).")

    # Converter para formato Long
    df_long = _wide_to_station_long(df_wide, logger, stations=cfg_data_source.get("estacoes"))

    # Filtrar período
    df_filtered = filter_dataframe_by_period(
        df=df_long,
        start_date=cfg_data_source.start_date,
        end_date=cfg_data_source.end_date,
        exclude_covid=cfg_data_source.exclude_covid_period
    )

    df_result = df_filtered.reset_index(drop=True)
    logger.info(f"✓ Imputação concluída: shape={df_result.shape}")

    return df_result


def _features_cache_key_fn(context, params: Dict[str, Any]) -> str:
    """
    Cache key para features usando Prefect 3.x cache_key_fn.

    Inclui:
    - Hash do DataFrame de entrada (shape + primeiras linhas)
    - Hash da configuração de features
    - Hash dos campos relevantes de data_source
    """
    df = params.get("df")
    cfg_features = params.get("cfg_features", {})
    cfg_data_source = params.get("cfg_data_source", {})

    if _dataset_cache_disabled(cfg_data_source):
        return f"Create_Features_NoCache_{uuid.uuid4().hex}"

    # Hash do DataFrame
    df_hash = _dataframe_signature_hash(df)

    # Converter DictConfig para dict
    if isinstance(cfg_features, DictConfig):
        cfg_features = OmegaConf.to_container(cfg_features, resolve=True)
    if isinstance(cfg_data_source, DictConfig):
        cfg_data_source = OmegaConf.to_container(cfg_data_source, resolve=True)

    relevant = {
        "cache_version": DATA_PREP_CACHE_VERSION,
        "df_hash": df_hash,
        "features": cfg_features,
        "data_source": {
            "estacoes": _normalize_cache_sequence(cfg_data_source.get("estacoes"), sort_values=True),
            "target_col": cfg_data_source.get("target_col"),
            "use_cols": _normalize_cache_sequence(cfg_data_source.get("use_cols")),
        }
    }

    serialized = json.dumps(relevant, sort_keys=True, default=str)
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:20]

    return f"Create_Features_{digest}"


@task(
    name="Create Features",
    cache_key_fn=_features_cache_key_fn,
    persist_result=True,
)
def create_features_task(df: pd.DataFrame, cfg_features: DictConfig, cfg_data_source: DictConfig) -> pd.DataFrame:
    """
    Task de feature engineering com cache nativo do Prefect 3.x.

    Estratégia de cache:
    1. cache_key_fn: Gera chave determinística baseada no DataFrame + config
    2. persist_result: Persiste DataFrame no storage do Prefect
    """
    logger = get_run_logger()
    feature_set_name = cfg_features.name

    logger.info(f"⚙️ Feature Engineering: Set '{feature_set_name}'. Shape inicial: {df.shape}")

    feature_cols = list(cfg_features.get("use_cols", cfg_data_source.use_cols))

    # FIX: A task recebe config, mas o log_target geralmente é definido no nível do experimento.
    # Vamos extrair de cfg_features se existir, senão default False.
    log_target = cfg_features.get("log_target", False)
    use_physics = cfg_features.get("use_physics_features", False)
    use_multistation = cfg_features.get("use_multistation_context", False)
    use_traffic = cfg_features.get("use_traffic_features", False)
    use_long_lags = cfg_features.get("use_long_lags", False)
    use_chemical = cfg_features.get("use_chemical_features", False)
    use_rolling = cfg_features.get("use_rolling_stats", False)
    rolling_windows = cfg_features.get("rolling_windows", None)
    use_missing = cfg_features.get("use_missingness_features", False)
    use_norm = cfg_features.get("use_normalization_features", False)
    use_causal_proxies = cfg_features.get("use_causal_meteo_proxies", False)
    causal_proxy_lag_hours = cfg_features.get("causal_proxy_lag_hours", 24)
    causal_proxy_short_lag_hours = cfg_features.get("causal_proxy_short_lag_hours", 1)
    causal_proxy_trend_lag_hours = cfg_features.get("causal_proxy_trend_lag_hours", 3)
    causal_proxy_columns = cfg_features.get("causal_proxy_columns", None)
    use_hist_compact = cfg_features.get("use_history_compaction", False)
    hist_window = cfg_features.get("history_compaction_window", 168)
    hist_block = cfg_features.get("history_compaction_block", 6)
    hist_cols = cfg_features.get("history_compaction_columns", None)

    df_final = prepare_features(
        df=df,
        target_col=cfg_data_source.target_col,
        feature_cols=feature_cols,
        use_time_features=cfg_features.get('use_time_features', False),
        fourier_order=cfg_features.get('fourier_order', 0),
        use_lag_24=cfg_features.get('use_lag_24', False),
        log_target=log_target,
        use_physics_features=use_physics,
        use_multistation_context=use_multistation,
        use_traffic_features=use_traffic,
        use_long_lags=use_long_lags,
        use_chemical_features=use_chemical,
        use_rolling_stats=use_rolling,
        rolling_windows=rolling_windows,
        use_missingness_features=use_missing,
        use_normalization_features=use_norm,
        use_causal_meteo_proxies=use_causal_proxies,
        causal_proxy_lag_hours=causal_proxy_lag_hours,
        causal_proxy_short_lag_hours=causal_proxy_short_lag_hours,
        causal_proxy_trend_lag_hours=causal_proxy_trend_lag_hours,
        causal_proxy_columns=causal_proxy_columns,
        use_history_compaction=use_hist_compact,
        history_compaction_window=hist_window,
        history_compaction_block=hist_block,
        history_compaction_columns=hist_cols
    )

    logger.info(f"✓ Features criadas. Shape final: {df_final.shape}")

    return df_final


def _save_processed_dataset_cache_key_fn(context, params: Dict[str, Any]) -> str:
    if _dataset_cache_disabled(explicit=params.get("disable_cache", False)):
        return f"Save_Processed_Dataset_NoCache_{uuid.uuid4().hex}"
    df_hash = _dataframe_signature_hash(params.get("df"))
    config_hash = params.get("config_hash", "")
    storage_fmt = _resolve_dataset_format(_resolve_storage_cfg(params.get("storage_cfg")))
    relevant = {
        "cache_version": DATA_PREP_CACHE_VERSION,
        "config_hash": config_hash,
        "format": storage_fmt,
        "df_hash": df_hash,
    }
    serialized = json.dumps(relevant, sort_keys=True, default=str)
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:20]
    return f"Save_Processed_Dataset_{digest}"


@task(
    name="Save Processed Dataset",
    cache_key_fn=_save_processed_dataset_cache_key_fn,
    retries=1,
    retry_delay_seconds=5,
    persist_result=True,
)
def save_processed_dataset_task(
        df: pd.DataFrame,
        config_hash: str,
        storage_cfg: Dict[str, Any] | DictConfig | None = None,
        disable_cache: bool = False,
) -> str:
    logger = get_run_logger()
    save_dir = "data/processed"
    os.makedirs(save_dir, exist_ok=True)
    storage_cfg = _resolve_storage_cfg(storage_cfg)
    fmt = _resolve_dataset_format(storage_cfg)
    compression = storage_cfg.get("compression", None)

    file_stem = f"dataset_{config_hash}"
    if fmt == "parquet":
        if not _parquet_available():
            raise RuntimeError("Formato parquet solicitado, mas pyarrow/fastparquet não está instalado.")
        file_path = os.path.join(save_dir, f"{file_stem}.parquet")
        df.to_parquet(file_path, index=False, compression=compression)
    elif fmt == "pickle":
        file_path = os.path.join(save_dir, f"{file_stem}.pkl")
        df.to_pickle(file_path)
    else:
        file_path = os.path.join(save_dir, f"{file_stem}.csv")
        df.to_csv(file_path, index=False)

    logger.info(f"Dataset salvo: {file_path} (format={fmt})")
    return file_path

def _get_image_artifact_as_base64(run_id: str, artifact_path: str) -> str | None:
    client = MlflowClient()
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            local_path = client.download_artifacts(run_id, artifact_path, tmpdir)
            with open(local_path, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read()).decode()
            return f"data:image/png;base64,{encoded_string}"
        except Exception:
            return None


def _format_metric_value(value: Any) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    try:
        return f"{float(value):.4f}"
    except Exception:
        return "N/A"


def _sanitize_model_name(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return sanitized or "tcc_pm25_champion"


def _register_champion_model(
    client: MlflowClient,
    experiment_name: str,
    run_id: str,
) -> Dict[str, Any]:
    info = {"model_name": None, "model_version": None, "alias": None}
    model_name = _sanitize_model_name(f"{experiment_name}_champion")
    model_uri = f"runs:/{run_id}/model"

    try:
        client.list_artifacts(run_id, "model")
    except Exception:
        return info

    try:
        client.get_registered_model(model_name)
    except Exception:
        try:
            client.create_registered_model(model_name)
        except Exception:
            pass

    existing_version = None
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        for mv in versions:
            if mv.run_id == run_id:
                existing_version = mv.version
                break
    except Exception:
        versions = []

    if existing_version is None:
        try:
            mv = client.create_model_version(
                name=model_name,
                source=model_uri,
                run_id=run_id,
            )
            existing_version = mv.version
        except Exception:
            return info

    info.update({"model_name": model_name, "model_version": str(existing_version)})

    try:
        client.set_registered_model_alias(model_name, "champion", str(existing_version))
        info["alias"] = "champion"
    except Exception:
        try:
            client.transition_model_version_stage(
                name=model_name,
                version=str(existing_version),
                stage="Production",
                archive_existing_versions=False,
            )
            info["alias"] = "Production"
        except Exception:
            pass

    return info


@task(name="Create Consolidated Report")
def create_consolidated_report_task(
    experiment_name: str,
    filter_tags: Dict[str, Any] | None = None,
    selection_metric: str = "test/overall_mae",
    selection_mode: str = "min",
) -> str:
    logger = get_run_logger()
    logger.info(f"Buscando resultados no MLflow para o experimento: '{experiment_name}'")
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if not experiment:
            error_md = f"# Erro no Relatório\n\nExperimento '{experiment_name}' não encontrado."
            create_markdown_artifact_on_root_flow(
                key="relatorio-consolidado-tcc",
                markdown=error_md,
                description="Falha na geração do relatório."
            )
            return error_md
        all_runs_df = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        if all_runs_df.empty:
            empty_md = f"# Relatório de Experimentos\n\nNenhuma execução (run) encontrada para análise no experimento '{experiment_name}'."
            create_markdown_artifact_on_root_flow(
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
        filter_tags = filter_tags or {}
        for tag_key, expected_value in filter_tags.items():
            tag_col = str(tag_key)
            if not tag_col.startswith("tags."):
                tag_col = f"tags.{tag_col}"
            if tag_col not in runs_df.columns:
                runs_df = runs_df.iloc[0:0].copy()
                break
            runs_df = runs_df[runs_df[tag_col].astype(str) == str(expected_value)].copy()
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
            "metrics.test/overall_mape": "MAPE Modelo",
            "metrics.test/overall_r2": "R² Modelo",
        }
        selection_metric_col = (
            selection_metric
            if str(selection_metric).startswith(("metrics.", "params.", "tags.", "attribute."))
            else f"metrics.{selection_metric}"
        )
        selection_report_col = metric_cols.get(selection_metric_col, "Métrica Seleção")
        metric_cols[selection_metric_col] = selection_report_col
        baseline_metric_col = None
        for candidate in ("metrics.baseline_overall_mae", "metrics.baseline_test/overall_mae"):
            if candidate in runs_df.columns:
                baseline_metric_col = candidate
                break
        if baseline_metric_col is None:
            baseline_metric_col = "metrics.baseline_overall_mae"
        metric_cols[baseline_metric_col] = "MAE Baseline"
        baseline_mape_col = None
        for candidate in ("metrics.baseline_overall_mape", "metrics.baseline_test/overall_mape"):
            if candidate in runs_df.columns:
                baseline_mape_col = candidate
                break
        if baseline_mape_col is None:
            baseline_mape_col = "metrics.baseline_overall_mape"
        metric_cols[baseline_mape_col] = "MAPE Baseline"
        all_expected_cols = ["run_id", "tags.mlflow.runName"] + list(param_cols.keys()) + list(metric_cols.keys())
        for col in all_expected_cols:
            if col not in runs_df.columns:
                runs_df[col] = pd.NA
        report_df = runs_df[all_expected_cols].copy()
        report_df.rename(columns={**param_cols, **metric_cols}, inplace=True)
        report_df.dropna(subset=[selection_report_col], inplace=True)
        if report_df.empty:
            logger.warning("Nenhuma execução válida encontrada para determinar o melhor modelo.")
            return "# Relatório de Experimentos\n\nNenhuma execução com métricas válidas foi encontrada."
        ascending = str(selection_mode).strip().lower() != "max"
        report_df = report_df.sort_values(selection_report_col, ascending=ascending).reset_index(drop=True)
        best_run_row_report = report_df.iloc[0]
        best_run_id = best_run_row_report['run_id']
        best_run_row_original = runs_df[runs_df['run_id'] == best_run_id].iloc[0]
        best_run_name = best_run_row_original['tags.mlflow.runName']
        best_mae_model = best_run_row_report['MAE Modelo']
        best_mae_baseline = best_run_row_report.get('MAE Baseline')
        best_selection_value = best_run_row_report[selection_report_col]
        tracking_uri = mlflow.get_tracking_uri()
        mlflow_url = tracking_uri if tracking_uri.startswith("http") else "http://127.0.0.1:5000"
        champion_run_link = f"{mlflow_url}/#/experiments/{experiment.experiment_id}/runs/{best_run_id}"
        champion_registry_info = {}
        try:
            client = MlflowClient()
            if "tags.tcc_champion" in runs_df.columns:
                previous = runs_df[runs_df["tags.tcc_champion"] == "true"]["run_id"].tolist()
                for run_id in previous:
                    if run_id != best_run_id:
                        client.set_tag(run_id, "tcc_champion", "false")
            client.set_tag(best_run_id, "tcc_champion", "true")
            client.set_tag(best_run_id, "tcc_champion_metric", str(selection_metric))
            client.set_tag(best_run_id, "tcc_champion_metric_value", f"{float(best_selection_value):.6f}")
            champion_registry_info = _register_champion_model(client, experiment_name, best_run_id)
        except Exception:
            champion_registry_info = {}

        best_mae_model_display = _format_metric_value(best_mae_model)
        best_mae_baseline_display = _format_metric_value(best_mae_baseline)
        best_selection_display = _format_metric_value(best_selection_value)
        markdown_content = f"""
# Relatório Final de TCC - Campanha de Experimentos
## 🏆 **Melhor Modelo (Champion)**
- **Configuração:** `{best_run_name}`
- **Critério de seleção:** `{selection_metric}` ({selection_mode})
- **Valor da seleção:** **{best_selection_display}**
- **MAE Médio (Modelo):** **{best_mae_model_display}**
- **MAE Geral (Baseline):** {best_mae_baseline_display}
- **Link para a melhor execução:** [Ver Run no MLflow]({champion_run_link})
"""
        if champion_registry_info.get("model_name"):
            alias_label = champion_registry_info.get("alias")
            alias_text = f" (alias: {alias_label})" if alias_label else ""
            markdown_content += (
                f"- **Modelo registrado:** `{champion_registry_info['model_name']}` "
                f"(versão {champion_registry_info.get('model_version', '-')}){alias_text}\n"
            )
        markdown_content += """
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
            selection_report_col, "MAE Modelo", "RMSE Modelo", "R² Modelo", "MAE Baseline", "Link MLflow"
        ]
        numeric_cols_to_format = [selection_report_col, "MAE Modelo", "RMSE Modelo", "R² Modelo", "MAE Baseline"]
        for col in numeric_cols_to_format:
            if col in report_df_for_md.columns:
                report_df_for_md[col] = (
                    pd.to_numeric(report_df_for_md[col], errors='coerce')
                    .apply(lambda x: f"{x:.4f}" if pd.notna(x) else "-")
                )
        report_df_for_md.fillna('-', inplace=True)
        final_cols_for_table = [col for col in cols_for_table if col in report_df_for_md.columns]
        markdown_table = report_df_for_md[final_cols_for_table].to_markdown(index=False)
        markdown_content += f"\n\n{markdown_table}\n\n"
        attention_plot_base64 = _get_image_artifact_as_base64(best_run_id, "plots/attention_heatmap_best_case.png")
        if attention_plot_base64:
            markdown_content += f"""
---
## 🖼️ **Análise Visual do Champion: Pesos de Atenção (Melhor Caso)**
A imagem abaixo mostra o heatmap dos pesos de atenção para a melhor previsão do modelo campeão, indicando quais passos de tempo de entrada foram mais importantes para cada passo de tempo de saída.
![Attention Heatmap]({attention_plot_base64})
"""
        report_dir = os.path.join("results", "reports")
        os.makedirs(report_dir, exist_ok=True)
        csv_path = os.path.join(report_dir, f"{_sanitize_model_name(experiment_name)}_summary.csv")
        report_df.to_csv(csv_path, index=False)
        markdown_content += f"\n\n---\n## 📄 **Saída Tabelada**\nCSV salvo em `{csv_path}`\n"
        create_markdown_artifact_on_root_flow(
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
        create_markdown_artifact_on_root_flow(
            key="relatorio-consolidado-tcc",
            markdown=error_md,
            description="Falha na geração do relatório."
        )
        return error_md
