import os
import pandas as pd
import numpy as np
import xgboost as xgb
import mlflow
from prefect import task, get_run_logger
from omegaconf import DictConfig
from typing import Dict, Any
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.training.trainer import run_optuna_study, run_final_model_training

# Imports para a refatoração de cache
from prefect.cache_policies import INPUTS, TASK_SOURCE
from prefect.transactions import IsolationLevel
from prefect.locking.filesystem import FileSystemLockManager
from prefect.settings import PREFECT_HOME

# --- CORREÇÃO APLICADA AQUI ---
# Caminho para os arquivos de lock
locks_dir = PREFECT_HOME.value() / "locks"
os.makedirs(locks_dir, exist_ok=True)

# Política de cache moderna, declarativa e robusta
# O argumento obrigatório 'lock_files_directory' foi adicionado.
robust_cache_policy = (INPUTS + TASK_SOURCE).configure(
    isolation_level=IsolationLevel.SERIALIZABLE,
    lock_manager=FileSystemLockManager(lock_files_directory=locks_dir),
)

@task(name="Optimize Hyperparameters", cache_policy=robust_cache_policy, persist_result=True)
def optimize_hyperparameters_task(
        dataset_path: str,
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, Any]:
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando otimização de hiperparâmetros para o modelo: {model_name}")
    best_params = run_optuna_study(
        cfg=cfg_full,
        dataset_path=dataset_path,
        parent_run_id=mlflow_parent_run_id
    )
    logger.info(f"Otimização concluída. Melhores parâmetros encontrados: {best_params}")
    return best_params

@task(name="Train Final Model", cache_policy=robust_cache_policy, persist_result=True)
def train_final_model_task(
        dataset_path: str,
        best_params: Dict[str, Any],
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, float]:
    logger = get_run_logger()
    model_name = cfg_full.model.name
    logger.info(f"Iniciando treinamento final para o modelo: {model_name} com os melhores parâmetros.")
    test_metrics = run_final_model_training(
        cfg=cfg_full,
        dataset_path=dataset_path,
        best_params=best_params,
        parent_run_id=mlflow_parent_run_id
    )
    logger.info(f"Treinamento final concluído. Métricas de teste: {test_metrics}")
    return test_metrics

def create_xgboost_features(df: pd.DataFrame, target_col: str, in_seq_len: int, out_seq_len: int):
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

@task(name="Train and Evaluate XGBoost Baseline")
def train_evaluate_xgboost_baseline_task(
        dataset_path: str,
        cfg_full: DictConfig,
        mlflow_parent_run_id: str
) -> Dict[str, float]:
    logger = get_run_logger()
    logger.info("Iniciando treinamento e avaliação do baseline XGBoost.")
    with mlflow.start_run(nested=True) as run:
        mlflow.set_tag("mlflow.runName", "XGBoost_Baseline")
        df_full = pd.read_csv(dataset_path, parse_dates=["Data e Hora"])
        unique_dates = sorted(df_full["Data e Hora"].unique())
        n_test_dates = int(len(unique_dates) * 0.15)
        test_dates = unique_dates[-n_test_dates:]
        df_train = df_full[~df_full["Data e Hora"].isin(test_dates)]
        df_test = df_full[df_full["Data e Hora"].isin(test_dates)]
        target_col = cfg_full.data_source.target_col
        in_seq_len = cfg_full.experiment.in_seq_len
        out_seq_len = cfg_full.experiment.out_seq_len
        X_train, y_train = create_xgboost_features(df_train, target_col, in_seq_len, out_seq_len)
        X_test, y_test = create_xgboost_features(df_test, target_col, in_seq_len, out_seq_len)
        logger.info(
            f"Dados transformados para XGBoost: X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
        if X_train.shape[0] == 0 or X_test.shape[0] == 0:
            logger.error(
                "Não foi possível criar janelas de treino/teste para o XGBoost. Verifique o tamanho dos dados.")
            return {}
        models = []
        for i in range(out_seq_len):
            logger.info(f"Treinando modelo para o horizonte t+{i + 1}...")
            model_t = xgb.XGBRegressor(
                objective='reg:squarederror', n_estimators=500, learning_rate=0.05,
                max_depth=5, subsample=0.8, colsample_bytree=0.8,
                random_state=cfg_full.seed, n_jobs=-1,
                early_stopping_rounds=20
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
        logger.info("Treinamento de todos os modelos do horizonte concluído.")
        y_pred_list = [model.predict(X_test) for model in models]
        y_pred = np.stack(y_pred_list, axis=1)
        mae_overall = mean_absolute_error(y_test, y_pred)
        rmse_overall = np.sqrt(mean_squared_error(y_test, y_pred))
        r2_overall = r2_score(y_test, y_pred)
        metrics = {
            "test/overall_mae": mae_overall,
            "test/overall_rmse": rmse_overall,
            "test/overall_r2": r2_overall,
        }
        logger.info(f"Métricas do Baseline XGBoost: {metrics}")
        mlflow.log_metrics({k.split('/')[-1]: v for k, v in metrics.items()})
        signature = mlflow.models.infer_signature(X_test, y_pred)
        mlflow.xgboost.log_model(
            models[0],
            "xgboost_baseline_model_h1",
            signature=signature,
            input_example=X_test[:5, :]
        )
    return metrics