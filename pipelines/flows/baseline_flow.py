from prefect import flow, get_run_logger
from omegaconf import DictConfig
from pipelines.tasks.model_tasks import train_evaluate_xgboost_baseline_task
from typing import Dict, Optional
from pipelines.utils.config_materialization import validate_concrete_config


@flow(name="Baseline XGBoost", flow_run_name="baseline-{cfg_full.run_name_tag}", log_prints=True)
def baseline_flow(dataset_path: str, cfg_full: DictConfig, parent_run_id: str) -> Optional[Dict[str, float]]:
    """
    Subflow de treinamento do baseline XGBoost.
    Treina um único modelo XGBoost multi-output para os horizontes de previsão.
    """
    logger = get_run_logger()
    validate_concrete_config(cfg_full)
    run_tag = cfg_full.get("run_name_tag", "baseline")

    logger.info("=" * 50)
    logger.info("🌲 BASELINE XGBOOST")
    logger.info("=" * 50)
    logger.info(f"📋 Run: {run_tag}")
    logger.info(f"📁 Dataset: {dataset_path}")
    baseline_cfg = cfg_full.get("baseline", {})
    horizons = baseline_cfg.get("horizons") if baseline_cfg else None
    if horizons:
        logger.info(f"📊 Horizontes: {sorted(horizons)}")
    else:
        logger.info(f"📊 Horizontes: todos os {cfg_full.experiment.out_seq_len} passos")
    logger.info(f"🌲 Estratégia XGBoost: {baseline_cfg.get('multi_strategy', 'multi_output_tree')}")
    logger.info("-" * 50)

    if not parent_run_id:
        logger.error("❌ ID do Parent Run não foi fornecido. O baseline não será executado.")
        return None

    baseline_metrics_future = train_evaluate_xgboost_baseline_task.submit(
        dataset_path=dataset_path,
        cfg_full=cfg_full,
        mlflow_parent_run_id=parent_run_id
    )

    result = baseline_metrics_future.result()

    if result:
        logger.info("=" * 50)
        logger.info("✅ BASELINE CONCLUÍDO")
        logger.info("=" * 50)
        logger.info("📈 Métricas:")
        for k, v in sorted(result.items()):
            if isinstance(v, float):
                logger.info(f"   - {k}: {v:.4f}")

    return result
