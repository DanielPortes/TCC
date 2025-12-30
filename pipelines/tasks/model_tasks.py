import os
import json
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb
import mlflow
from prefect import task, get_run_logger
from pipelines.utils.prefect_artifacts import create_markdown_artifact_on_root_flow
from omegaconf import DictConfig, OmegaConf
from typing import Dict, Any, List
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.training.trainer import run_optuna_study, run_final_model_training
from prefect.cache_policies import INPUTS, TASK_SOURCE
from prefect.transactions import IsolationLevel
from prefect.locking.filesystem import FileSystemLockManager
from prefect.settings import PREFECT_HOME

locks_dir = PREFECT_HOME.value() / "locks"
os.makedirs(locks_dir, exist_ok=True)
robust_cache_policy = (INPUTS + TASK_SOURCE).configure(
    isolation_level=IsolationLevel.SERIALIZABLE,
    lock_manager=FileSystemLockManager(lock_files_directory=locks_dir),
)


@task(name="Optuna HPO", cache_policy=robust_cache_policy, persist_result=True)
def optimize_hyperparameters_task(
        dataset_path: str,
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, Any]:
    """
    Task de otimização de hiperparâmetros usando Optuna com Cross-Validation.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    run_tag = cfg_full.get("run_name_tag", model_name)

    logger.info("=" * 50)
    logger.info(f"🔍 OPTUNA HPO: {model_name}")
    logger.info("=" * 50)
    logger.info(f"📋 Run: {run_tag}")
    logger.info(f"📊 Configuração da otimização:")
    logger.info(f"   - Número de trials: {cfg_full.optimization.n_trials}")
    logger.info(f"   - Épocas por trial: {cfg_full.optimization.max_epochs}")
    logger.info(f"   - Splits de CV: {cfg_full.training.n_splits_validation}")
    logger.info(f"   - Timeout: {cfg_full.optimization.timeout_seconds or 'Sem limite'}")
    logger.info("-" * 50)

    best_params = run_optuna_study(
        cfg=cfg_full,
        dataset_path=dataset_path,
        parent_run_id=mlflow_parent_run_id
    )

    logger.info("=" * 50)
    logger.info(f"✅ OPTUNA HPO CONCLUÍDO: {model_name}")
    logger.info("=" * 50)
    logger.info("🏆 Melhores hiperparâmetros:")
    for k, v in best_params.items():
        logger.info(f"   - {k}: {v}")

    return best_params


@task(name="Train Final Model", cache_policy=robust_cache_policy, persist_result=True)
def train_final_model_task(
        dataset_path: str,
        best_params: Dict[str, Any],
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, float]:
    """
    Task de treinamento final do modelo com os melhores hiperparâmetros.
    """
    logger = get_run_logger()
    model_name = cfg_full.model.name
    run_tag = cfg_full.get("run_name_tag", model_name)

    logger.info("=" * 50)
    logger.info(f"🚀 TREINAMENTO FINAL: {model_name}")
    logger.info("=" * 50)
    logger.info(f"📋 Run: {run_tag}")
    logger.info(f"📊 Configuração do treinamento:")
    logger.info(f"   - Épocas máximas: {cfg_full.training.max_epochs_final}")
    logger.info(f"   - Patience (early stop): {cfg_full.training.patience_final}")
    logger.info(f"   - Batch size treino: {cfg_full.training.batch_size_train}")
    logger.info(f"   - Batch size val: {cfg_full.training.batch_size_val}")
    logger.info(f"🔧 Hiperparâmetros aplicados:")
    for k, v in best_params.items():
        logger.info(f"   - {k}: {v}")
    logger.info("-" * 50)

    test_metrics = run_final_model_training(
        cfg=cfg_full,
        dataset_path=dataset_path,
        best_params=best_params,
        parent_run_id=mlflow_parent_run_id
    )

    logger.info("=" * 50)
    logger.info(f"✅ TREINAMENTO CONCLUÍDO: {model_name}")
    logger.info("=" * 50)
    logger.info("📈 Métricas de Teste:")
    for k, v in sorted(test_metrics.items()):
        if isinstance(v, float):
            logger.info(f"   - {k}: {v:.4f}")

    return test_metrics
def create_xgboost_features(df: pd.DataFrame, target_col: str, in_seq_len: int, out_seq_len: int):
    """Cria features de janela deslizante para XGBoost."""
    X_list, y_list = [], []
    non_feature_cols = ['Data e Hora', target_col, 'Estacao']
    for station, group in df.groupby('Estacao'):
        group = group.sort_values('Data e Hora').reset_index(drop=True)
        feature_cols = [col for col in group.columns if
                        col not in non_feature_cols and pd.api.types.is_numeric_dtype(group[col])]
        for i in range(len(group) - in_seq_len - out_seq_len + 1):
            x_window = group.loc[i: i + in_seq_len - 1, feature_cols].values.flatten()
            y_window = group.loc[i + in_seq_len: i + in_seq_len + out_seq_len - 1, target_col].values
            X_list.append(x_window)
            y_list.append(y_window)
    return np.array(X_list), np.array(y_list)


@task(name="XGBoost Baseline")
def train_evaluate_xgboost_baseline_task(
        dataset_path: str,
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, float]:
    """
    Task de treinamento e avaliação do baseline XGBoost.
    Treina um modelo separado para cada horizonte de previsão.
    """
    logger = get_run_logger()
    run_tag = cfg_full.get("run_name_tag", "xgboost_baseline")
    out_seq_len = cfg_full.experiment.out_seq_len

    logger.info("=" * 50)
    logger.info("🌲 BASELINE XGBOOST")
    logger.info("=" * 50)
    logger.info(f"📋 Run: {run_tag}")
    logger.info(f"📊 Configuração:")
    logger.info(f"   - Horizontes de previsão: {out_seq_len}")
    logger.info(f"   - Janela de entrada: {cfg_full.experiment.in_seq_len}h")
    logger.info(f"   - Target: {cfg_full.data_source.target_col}")
    logger.info("-" * 50)

    # Garante contexto do pai antes de criar o filho aninhado
    with mlflow.start_run(run_id=mlflow_parent_run_id):
        with mlflow.start_run(nested=True) as run:
            mlflow.set_tag("mlflow.runName", f"XGBoost_Baseline_{run_tag}")
            mlflow.set_tag("model_type", "xgboost_baseline")
            mlflow.set_tag("parent_run_tag", run_tag)

            # Log parâmetros do XGBoost
            xgb_params = {
                "n_estimators": 500,
                "learning_rate": 0.05,
                "max_depth": 5,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "early_stopping_rounds": 20,
                "tree_method": "hist"
            }
            mlflow.log_params({f"xgb_{k}": v for k, v in xgb_params.items()})

            df_full = pd.read_csv(dataset_path, parse_dates=["Data e Hora"])
        unique_dates = sorted(df_full["Data e Hora"].unique())
        n_test_dates = int(len(unique_dates) * 0.15)
        test_dates = unique_dates[-n_test_dates:]
        df_train = df_full[~df_full["Data e Hora"].isin(test_dates)]
        df_test = df_full[df_full["Data e Hora"].isin(test_dates)]

        target_col = cfg_full.data_source.target_col
        in_seq_len = cfg_full.experiment.in_seq_len

        X_train, y_train = create_xgboost_features(df_train, target_col, in_seq_len, out_seq_len)
        X_test, y_test = create_xgboost_features(df_test, target_col, in_seq_len, out_seq_len)

        logger.info(f"📊 Dados preparados:")
        logger.info(f"   - X_train: {X_train.shape}")
        logger.info(f"   - X_test: {X_test.shape}")
        logger.info(f"   - Datas de treino: {len(df_train['Data e Hora'].unique())}")
        logger.info(f"   - Datas de teste: {len(test_dates)}")

        if X_train.shape[0] == 0 or X_test.shape[0] == 0:
            logger.error("❌ Não foi possível criar janelas de treino/teste para o XGBoost.")
            return {}

        models: List[xgb.XGBRegressor] = []
        horizon_metrics = []

        logger.info("-" * 50)
        logger.info(f"🔄 Treinando {out_seq_len} modelos (um por horizonte)...")

        for i in range(out_seq_len):
            cpu_count = os.cpu_count() or 1
            model_t = xgb.XGBRegressor(
                objective='reg:squarederror',
                **xgb_params,
                random_state=cfg_full.seed,
                n_jobs=min(8, cpu_count // 2) if cpu_count > 1 else 1
            )
            split_idx = int(X_train.shape[0] * 0.9)
            X_train_part, X_val_part = X_train[:split_idx], X_train[split_idx:]
            y_train_part, y_val_part = y_train[:split_idx, i], y_train[split_idx:, i]

            model_t.fit(
                X_train_part, y_train_part,
                eval_set=[(X_val_part, y_val_part)],
                verbose=False
            )
            models.append(model_t)

            # Calcular métrica por horizonte
            y_pred_h = model_t.predict(X_test)
            mae_h = mean_absolute_error(y_test[:, i], y_pred_h)
            horizon_metrics.append({"horizon": i + 1, "mae": mae_h})
            logger.info(f"   ✓ Horizonte t+{i + 1}: MAE = {mae_h:.4f}")

        logger.info("-" * 50)
        logger.info("✅ Todos os modelos treinados!")

        # Predições finais
        y_pred_list = [model.predict(X_test) for model in models]
        y_pred = np.stack(y_pred_list, axis=1)

        mae_overall = mean_absolute_error(y_test, y_pred)
        rmse_overall = np.sqrt(mean_squared_error(y_test, y_pred))
        r2_overall = r2_score(y_test, y_pred)
        mbe_overall = np.mean(y_pred - y_test)  # Mean Bias Error

        metrics = {
            "test/overall_mae": mae_overall,
            "test/overall_rmse": rmse_overall,
            "test/overall_r2": r2_overall,
            "test/overall_mbe": mbe_overall,
        }

        # Log métricas no MLflow
        mlflow.log_metrics({
            "overall_mae": mae_overall,
            "overall_rmse": rmse_overall,
            "overall_r2": r2_overall,
            "overall_mbe": mbe_overall,
        })

        # Log métricas por horizonte
        for hm in horizon_metrics:
            mlflow.log_metric(f"horizon_{hm['horizon']}_mae", hm['mae'])

        # Salvar TODOS os modelos XGBoost (não apenas o primeiro!)
        logger.info("💾 Salvando modelos no MLflow...")
        for i, model in enumerate(models):
            horizon_label = f"h{i + 1}"
            signature = mlflow.models.infer_signature(X_test, model.predict(X_test))
            mlflow.xgboost.log_model(
                model,
                f"xgboost_model_{horizon_label}",
                signature=signature,
                input_example=X_test[:3, :]
            )
            logger.info(f"   ✓ Modelo horizonte {i + 1} salvo: xgboost_model_{horizon_label}")

        # Salvar métricas por horizonte como artefato CSV
        horizon_df = pd.DataFrame(horizon_metrics)
        horizon_path = "xgboost_horizon_metrics.csv"
        horizon_df.to_csv(horizon_path, index=False)
        mlflow.log_artifact(horizon_path, "baseline_outputs")
        os.remove(horizon_path)

        logger.info("=" * 50)
        logger.info("✅ BASELINE XGBOOST CONCLUÍDO")
        logger.info("=" * 50)
        logger.info("📈 Métricas Gerais:")
        logger.info(f"   - MAE: {mae_overall:.4f}")
        logger.info(f"   - RMSE: {rmse_overall:.4f}")
        logger.info(f"   - R²: {r2_overall:.4f}")
        logger.info(f"   - MBE: {mbe_overall:.4f}")

    # Criar artefato Prefect
    baseline_md = f"""
## 🌲 Resultado do Baseline XGBoost

### Configuração
| Parâmetro | Valor |
|-----------|-------|
| Horizontes | `{out_seq_len}` |
| Janela Entrada | `{in_seq_len}h` |
| n_estimators | `500` |
| learning_rate | `0.05` |
| max_depth | `5` |

### Métricas por Horizonte
| Horizonte | MAE |
|-----------|-----|
"""
    for hm in horizon_metrics:
        baseline_md += f"| t+{hm['horizon']} | `{hm['mae']:.4f}` |\n"

    baseline_md += f"""
### Métricas Gerais
| Métrica | Valor |
|---------|-------|
| MAE | `{mae_overall:.4f}` |
| RMSE | `{rmse_overall:.4f}` |
| R² | `{r2_overall:.4f}` |
| MBE | `{mbe_overall:.4f}` |
"""

    create_markdown_artifact_on_root_flow(
        key=f"baseline-xgboost-{run_tag.replace('_', '-').lower()}",
        markdown=baseline_md,
        description=f"Resultado do baseline XGBoost: {run_tag}"
    )

    return metrics
