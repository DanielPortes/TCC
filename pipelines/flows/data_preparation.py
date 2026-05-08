import os
from prefect import flow, get_run_logger
from omegaconf import DictConfig, OmegaConf
from pipelines.tasks.data_tasks import (
    get_data_config_hash_task,
    impute_data_task,
    create_features_task,
    save_processed_dataset_task,
)
from pipelines.tasks.data_preprocessing_tasks import consolidate_and_clean_data_task
from pipelines.utils.prefect_artifacts import create_markdown_artifact_on_root_flow
from pipelines.utils.disk_cache import get_file_content_hash, _stable_hash
from pipelines.utils.config_materialization import validate_concrete_config


def _compute_dataset_path_early(
    cfg_data_source: DictConfig,
    cfg_imputation: DictConfig,
    cfg_feature_set: DictConfig,
    consolidated_data_path: str,
    log_target: bool = False,
) -> tuple[str, str]:
    """
    Computa o caminho do dataset processado antecipadamente para verificar cache.
    Retorna (dataset_path, config_hash).
    """
    # IMPORTANTE: log_target afeta o dataset (aplica log1p ao target)
    data_config_dict = {
        "data_source": OmegaConf.to_container(cfg_data_source, resolve=True),
        "imputation": OmegaConf.to_container(cfg_imputation, resolve=True),
        "feature_set": OmegaConf.to_container(cfg_feature_set, resolve=True),
        "log_target": log_target,
    }
    file_hash = get_file_content_hash(consolidated_data_path)
    config_hash = _stable_hash(data_config_dict)[:12]
    full_hash = _stable_hash({"file": file_hash, "config": config_hash})[:12]

    # Tenta parquet primeiro, depois csv
    for ext in [".parquet", ".csv"]:
        path = f"data/processed/dataset_{full_hash}{ext}"
        if os.path.exists(path):
            return path, full_hash

    return f"data/processed/dataset_{full_hash}.parquet", full_hash


def _merge_data_source_overrides(cfg_data_source: DictConfig, overrides: dict) -> DictConfig:
    """Merge runtime-only data source keys without inheriting Hydra struct locks."""
    cfg_dict = OmegaConf.to_container(cfg_data_source, resolve=True) or {}
    cfg_unstructured = OmegaConf.create(cfg_dict)
    OmegaConf.set_struct(cfg_unstructured, False)
    return OmegaConf.merge(cfg_unstructured, OmegaConf.create(overrides))


@flow(name="Data Preparation", flow_run_name="data-prep-{cfg_full.run_name_tag}", log_prints=True)
def data_preparation_flow(cfg_full: DictConfig) -> str:
    """
    Subflow de preparação de dados:
    1. Consolidação de CSVs brutos
    2. Imputação de valores faltantes
    3. Engenharia de features
    4. Salvamento do dataset processado
    """
    logger = get_run_logger()
    validate_concrete_config(cfg_full)
    run_tag = cfg_full.get("run_name_tag", "data_prep")

    # Resolve o período efetivo (period.* ou period.data_source.* sobrescreve data_source.*).
    # Muitos configs definem start/end no bloco `period`, então garantimos que a preparação
    # e o cache usem o recorte correto.
    cfg_data_source_effective = cfg_full.data_source
    if cfg_full.get("period") is not None:
        period_overrides = {}
        for key in ("start_date", "end_date", "end_training_date", "exclude_covid_period"):
            if cfg_full.period.get(key, None) is not None:
                period_overrides[key] = cfg_full.period.get(key)

        period_ds = cfg_full.period.get("data_source")
        if period_ds is not None:
            period_ds_dict = OmegaConf.to_container(period_ds, resolve=True) or {}
            if isinstance(period_ds_dict, dict):
                period_overrides.update(period_ds_dict)

        if period_overrides:
            cfg_data_source_effective = _merge_data_source_overrides(
                cfg_full.data_source, period_overrides
            )

    if cfg_full.get("training") is not None:
        split_overrides = {}
        for key in ("val_ratio", "test_ratio", "split_strategy", "train_years", "val_years", "test_years"):
            if cfg_full.training.get(key, None) is not None:
                split_overrides[key] = cfg_full.training.get(key)
        if split_overrides:
            cfg_data_source_effective = _merge_data_source_overrides(
                cfg_data_source_effective, split_overrides
            )

    logger.info("=" * 50)
    logger.info("📁 PREPARAÇÃO DE DADOS")
    logger.info("=" * 50)
    logger.info(f"📋 Run: {run_tag}")
    logger.info(f"📊 Configuração:")
    logger.info(f"   - Período: {cfg_data_source_effective.start_date} → {cfg_data_source_effective.end_date}")
    logger.info(f"   - Estações: {cfg_data_source_effective.estacoes}")
    logger.info(f"   - Target: {cfg_data_source_effective.target_col}")
    logger.info(f"   - Imputação: {cfg_full.imputation.name}")
    logger.info(f"   - Feature set: {cfg_full.feature_set.name}")
    logger.info("-" * 50)

    # Etapa 1: Consolidação (com cache em disco)
    disable_cache = bool(cfg_data_source_effective.get("disable_cache", False)) or os.environ.get("DISABLE_DATASET_CACHE", "0") == "1"
    logger.info("📥 Etapa 1: Consolidando dados brutos...")
    consolidated_data_path = consolidate_and_clean_data_task(
        data_root=cfg_full.data_source.data_root,
        raw_files=cfg_full.data_source.raw_files,
        use_cols=cfg_full.data_source.use_cols,
        output_filename=cfg_full.data_source.consolidated_raw_name,
        disable_cache=disable_cache,
    )
    logger.info(f"   ✓ Dados consolidados: {consolidated_data_path}")

    # Hash da configuração para cache
    # IMPORTANTE: log_target afeta o dataset (aplica log1p ao target)
    log_target = cfg_full.get("log_target", False)
    data_config_dict = {
        "data_source": OmegaConf.to_container(cfg_data_source_effective, resolve=True),
        "imputation": OmegaConf.to_container(cfg_full.imputation, resolve=True),
        "feature_set": OmegaConf.to_container(cfg_full.feature_set, resolve=True),
        "log_target": log_target,
    }
    config_hash = get_data_config_hash_task(data_config_dict, consolidated_data_path)
    logger.info(f"   ✓ Config hash: {config_hash}")

    # ========================================
    # VERIFICAÇÃO DE CACHE ANTECIPADA
    # Se o dataset processado já existe, pular todas as etapas
    # ========================================
    if disable_cache:
        logger.info("⚠️  Cache desativado para este experimento (reprocessando dataset).")
    else:
        for ext in [".parquet", ".csv"]:
            cached_path = f"data/processed/dataset_{config_hash}{ext}"
            if os.path.exists(cached_path):
                try:
                    # Validar que o arquivo não está corrompido
                    import pandas as pd
                    df_check = pd.read_parquet(cached_path) if ext == ".parquet" else pd.read_csv(cached_path, nrows=5)
                    if len(df_check) > 0:
                        logger.info("=" * 50)
                        logger.info("♻️  CACHE HIT: Dataset processado já existe!")
                        logger.info("=" * 50)
                        logger.info(f"📁 Usando cache: {cached_path}")
                        logger.info("⏭️  Pulando etapas 2, 3 e 4...")
                        return cached_path
                except Exception as e:
                    logger.warning(f"⚠️  Arquivo cache existe mas falhou validação: {e}")

    # Etapa 2: Imputação
    logger.info(f"🔧 Etapa 2: Aplicando imputação ({cfg_full.imputation.name})...")
    df_imputed = impute_data_task(
        consolidated_data_path=consolidated_data_path,
        cfg_imputation=cfg_full.imputation,
        cfg_data_source=cfg_data_source_effective
    )
    logger.info(f"   ✓ Shape após imputação: {df_imputed.shape}")

    # Etapa 3: Feature Engineering
    logger.info(f"⚙️ Etapa 3: Criando features ({cfg_full.feature_set.name})...")
    
    # Injetar log_target no cfg_features temporariamente se estiver no root config
    log_target = cfg_full.get("log_target", False)
    if log_target:
        OmegaConf.update(cfg_full.feature_set, "log_target", True)

    df_featured = create_features_task(
        df=df_imputed,
        cfg_features=cfg_full.feature_set,
        cfg_data_source=cfg_data_source_effective
    )
    logger.info(f"   ✓ Shape após features: {df_featured.shape}")
    logger.info(f"   ✓ Colunas: {list(df_featured.columns)}")

    # Verificação: todas as estações esperadas estão presentes
    expected_stations = set(cfg_data_source_effective.estacoes or [])
    if expected_stations and "Estacao" in df_featured.columns:
        present_stations = set(df_featured["Estacao"].unique())
        missing_stations = expected_stations - present_stations
        if missing_stations:
            raise ValueError(
                f"Estacoes ausentes no dataset processado: {sorted(missing_stations)}. "
                f"Presentes: {sorted(present_stations)}. Verifique data_source.estacoes, "
                f"periodo e arquivos de entrada."
            )

    # Etapa 4: Salvamento
    logger.info("💾 Etapa 4: Salvando dataset processado...")
    dataset_path = save_processed_dataset_task(
        df=df_featured,
        config_hash=config_hash,
        storage_cfg=cfg_full.get("data_storage", None),
        disable_cache=disable_cache,
    )

    logger.info("=" * 50)
    logger.info("✅ PREPARAÇÃO DE DADOS CONCLUÍDA")
    logger.info("=" * 50)
    logger.info(f"📁 Dataset: {dataset_path}")
    logger.info(f"📊 Registros: {len(df_featured)}")
    logger.info(f"📈 Features: {len(df_featured.columns)}")

    # Criar artefato Prefect
    data_info_md = f"""
## 📁 Dataset Preparado: {run_tag}

### Configuração
| Parâmetro | Valor |
|-----------|-------|
| Período | `{cfg_data_source_effective.start_date}` → `{cfg_data_source_effective.end_date}` |
| Estações | `{cfg_data_source_effective.estacoes}` |
| Imputação | `{cfg_full.imputation.name}` |
| Feature Set | `{cfg_full.feature_set.name}` |

### Estatísticas
| Métrica | Valor |
|---------|-------|
| Registros | `{len(df_featured)}` |
| Features | `{len(df_featured.columns)}` |
| Config Hash | `{config_hash}` |

### Caminho
```
{dataset_path}
```
"""
    create_markdown_artifact_on_root_flow(
        key=f"data-prep-{config_hash}",
        markdown=data_info_md,
        description=f"Dataset preparado: {run_tag}"
    )

    return dataset_path
