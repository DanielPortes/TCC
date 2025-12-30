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


@flow(flow_run_name="data-prep-{cfg_full.run_name_tag}", log_prints=True)
def data_preparation_flow(cfg_full: DictConfig) -> str:
    """
    Subflow de preparação de dados:
    1. Consolidação de CSVs brutos
    2. Imputação de valores faltantes
    3. Engenharia de features
    4. Salvamento do dataset processado
    """
    logger = get_run_logger()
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
            cfg_data_source_effective = OmegaConf.merge(cfg_full.data_source, OmegaConf.create(period_overrides))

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

    # Etapa 1: Consolidação
    logger.info("📥 Etapa 1: Consolidando dados brutos...")
    consolidated_data_path = consolidate_and_clean_data_task(
        data_root=cfg_full.data_source.data_root,
        raw_files=cfg_full.data_source.raw_files,
        use_cols=cfg_full.data_source.use_cols,
        output_filename=cfg_full.data_source.consolidated_raw_name
    )
    logger.info(f"   ✓ Dados consolidados: {consolidated_data_path}")

    # Hash da configuração para cache
    data_config_dict = {
        "data_source": OmegaConf.to_container(cfg_data_source_effective, resolve=True),
        "imputation": OmegaConf.to_container(cfg_full.imputation, resolve=True),
        "feature_set": OmegaConf.to_container(cfg_full.feature_set, resolve=True),
    }
    config_hash = get_data_config_hash_task(data_config_dict, consolidated_data_path)
    logger.info(f"   ✓ Config hash: {config_hash}")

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
    df_featured = create_features_task(
        df=df_imputed,
        cfg_features=cfg_full.feature_set,
        cfg_data_source=cfg_data_source_effective
    )
    logger.info(f"   ✓ Shape após features: {df_featured.shape}")
    logger.info(f"   ✓ Colunas: {list(df_featured.columns)}")

    # Etapa 4: Salvamento
    logger.info("💾 Etapa 4: Salvando dataset processado...")
    dataset_path = save_processed_dataset_task(
        df=df_featured,
        config_hash=config_hash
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
