from prefect import flow, get_run_logger
from omegaconf import DictConfig
from pipelines.tasks.model_tasks import (
    optimize_hyperparameters_task,
    train_final_model_task,
)
from typing import Dict
from pipelines.utils.config_materialization import validate_concrete_config
from pipelines.utils.prefect_artifacts import create_markdown_artifact_on_root_flow

@flow(name="Deep Learning Training", flow_run_name="model-training-{cfg_full.run_name_tag}", log_prints=True)
def model_training_flow(dataset_path: str, cfg_full: DictConfig, parent_run_id: str) -> Dict[str, float]:
    """
    Subflow de treinamento de modelo com Optuna HPO + treinamento final.
    O nome do flow é gerado dinamicamente baseado na configuração.
    """
    logger = get_run_logger()
    validate_concrete_config(cfg_full)
    model_name = cfg_full.model.name
    run_tag = cfg_full.get("run_name_tag", model_name)

    # Log detalhado do início
    logger.info("=" * 60)
    logger.info(f"🧠 TREINAMENTO: {model_name.upper()}")
    logger.info("=" * 60)
    logger.info(f"📋 Configuração: {run_tag}")
    logger.info(f"📁 Dataset: {dataset_path}")
    logger.info(f"🔧 Parâmetros do modelo:")
    logger.info(f"   - Modelo: {model_name}")
    logger.info(f"   - Imputação: {cfg_full.imputation.name}")
    logger.info(f"   - Features: {cfg_full.feature_set.name}")
    logger.info(f"   - Janela: in={cfg_full.experiment.in_seq_len}h, out={cfg_full.experiment.out_seq_len}h")
    logger.info(f"   - Período: {cfg_full.period.name}")
    logger.info("🎯 Configuração de Treinamento (HPO):")
    logger.info(f"   - Trials Optuna: {cfg_full.optimization.n_trials}")
    logger.info(f"   - Épocas/Trial: {cfg_full.optimization.max_epochs}")
    logger.info(f"   - CV Splits: {cfg_full.training.n_splits_validation}")
    logger.info(f"   - Early stopping (HPO): {cfg_full.training.get('patience_hpo', 'N/A')}")
    logger.info(f"   - Batch Train (HPO): {cfg_full.training.batch_size_train}")
    logger.info(f"   - Batch Val (HPO): {cfg_full.training.batch_size_val}")
    logger.info(f"   - Precision: {cfg_full.training.get('precision', 'auto')}")
    logger.info("-" * 60)

    # Fase 1: Otimização de Hiperparâmetros
    logger.info("📊 FASE 1: Otimização de Hiperparâmetros (Optuna)")
    best_params_future = optimize_hyperparameters_task.submit(
        dataset_path=dataset_path,
        cfg_full=cfg_full,
        mlflow_parent_run_id=parent_run_id
    )
    best_params = best_params_future.result()

    # Log dos melhores parâmetros encontrados
    logger.info(f"✅ Otimização concluída!")
    logger.info(f"🏆 Melhores hiperparâmetros encontrados:")
    for param_name, param_value in best_params.items():
        logger.info(f"   - {param_name}: {param_value}")
    logger.info("-" * 60)

    # Fase 2: Treinamento Final
    logger.info("🚀 FASE 2: Treinamento Final com Melhores Parâmetros")
    logger.info(f"   - Épocas máximas: {cfg_full.training.max_epochs_final}")
    logger.info(f"   - Early stopping (final): {cfg_full.training.patience_final}")
    logger.info(f"   - Batch Train (final): {cfg_full.training.batch_size_train}")
    logger.info(f"   - Batch Val (final): {cfg_full.training.batch_size_val}")
    logger.info(f"   - Batch Test (final): {cfg_full.training.batch_size_test}")
    logger.info(f"   - Precision: {cfg_full.training.get('precision', 'auto')}")

    final_metrics_future = train_final_model_task.submit(
        dataset_path=dataset_path,
        best_params=best_params,
        cfg_full=cfg_full,
        mlflow_parent_run_id=parent_run_id
    )

    final_metrics = final_metrics_future.result()

    if not final_metrics:
        logger.warning("⚠️ Nenhuma métrica final foi retornada do treinamento.")
        return {}

    # Log detalhado das métricas finais
    logger.info("=" * 60)
    logger.info(f"✅ TREINAMENTO CONCLUÍDO: {model_name.upper()}")
    logger.info("=" * 60)
    logger.info("📈 Métricas de Teste:")
    for metric_name, metric_value in sorted(final_metrics.items()):
        if isinstance(metric_value, float):
            logger.info(f"   - {metric_name}: {metric_value:.4f}")
        else:
            logger.info(f"   - {metric_name}: {metric_value}")

    # Criar artefato Prefect para rastreabilidade
    metrics_md = f"""
## 🧠 Resultado do Treinamento: {model_name}

### Configuração
| Parâmetro | Valor |
|-----------|-------|
| Modelo | `{model_name}` |
| Imputação | `{cfg_full.imputation.name}` |
| Features | `{cfg_full.feature_set.name}` |
| Janela Entrada | `{cfg_full.experiment.in_seq_len}h` |
| Janela Saída | `{cfg_full.experiment.out_seq_len}h` |
| Período | `{cfg_full.period.name}` |

### Melhores Hiperparâmetros (Optuna)
| Parâmetro | Valor |
|-----------|-------|
"""
    for param_name, param_value in best_params.items():
        metrics_md += f"| {param_name} | `{param_value}` |\n"

    metrics_md += "\n### Métricas de Teste\n| Métrica | Valor |\n|---------|-------|\n"
    for metric_name, metric_value in sorted(final_metrics.items()):
        if isinstance(metric_value, float):
            metrics_md += f"| {metric_name} | `{metric_value:.4f}` |\n"

    create_markdown_artifact_on_root_flow(
        key=f"training-result-{run_tag.replace('_', '-').lower()}",
        markdown=metrics_md,
        description=f"Resultado do treinamento: {run_tag}"
    )

    return final_metrics
