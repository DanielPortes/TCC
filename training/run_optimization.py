import hydra
from omegaconf import DictConfig, OmegaConf
import optuna
import mlflow
import numpy as np
import os
import shutil
import warnings

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from optuna.integration import PyTorchLightningPruningCallback
from torch.utils.data import DataLoader

from data import processing, datasets
from src.models import lstm_recursive, seq2seq_basic
from src.models import seq2seq_attention, lstm_direct

# Suprime avisos de inferência de batch_size do Lightning
warnings.filterwarnings("ignore", "Trying to infer the `batch_size` from an ambiguous collection.*")

# Mapeia o nome do modelo (do config) para suas respectivas classes de Módulo e Dataset
MODEL_CLASSES = {
    "lstm_recursive": (lstm_recursive.RecursiveLSTMLightningModule, datasets.LSTMDataset),
    "lstm_direct": (lstm_direct.DirectLSTMLightningModule, datasets.LSTMDataset),
    "seq2seq_basic": (seq2seq_basic.Seq2SeqLightningModule, datasets.Seq2SeqDataset),
    "seq2seq_attention": (seq2seq_attention.Seq2SeqAttnScheduledLightningModule, datasets.Seq2SeqDataset),
}


def get_search_space(trial: optuna.Trial, model_name: str):
    """Define o espaço de busca de hiperparâmetros para cada tipo de modelo."""
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.05, 0.4),
    }

    if "lstm" in model_name:
        params["hidden_dim"] = trial.suggest_int("hidden_dim", 32, 128, log=True)
        params["num_layers"] = trial.suggest_int("num_layers", 1, 3)
    elif "seq2seq_basic" in model_name:
        params["hidden_dim"] = trial.suggest_int("hidden_dim", 32, 128, log=True)
        params["num_layers"] = trial.suggest_int("num_layers", 1, 2)
    elif "seq2seq_attention" in model_name:
        params["hidden_dim_encoder"] = trial.suggest_int("hidden_dim_encoder", 32, 128, log=True)
        params["hidden_dim_decoder"] = trial.suggest_int("hidden_dim_decoder", 32, 128, log=True)
        params["num_layers"] = trial.suggest_int("num_layers", 1, 2)

    return params


def objective(trial: optuna.Trial, cfg: DictConfig, df_train_val, splits, data_dims):
    """
    Função objetivo do Optuna. Treina um conjunto de hiperparâmetros em todos os splits
    de validação e retorna a métrica de desempenho média.
    """
    # Inicia um run aninhado no MLflow para este trial específico
    with mlflow.start_run(nested=True, log_system_metrics=True) as run:

        # 1. Sugerir e logar hiperparâmetros
        hparams_to_tune = get_search_space(trial, cfg.model.name)
        mlflow.log_params(hparams_to_tune)

        # Atualiza o objeto de configuração com os parâmetros do trial
        for key, value in hparams_to_tune.items():
            OmegaConf.update(cfg, f"model.{key}", value)

        # 2. Preparar para o treinamento walk-forward
        model_class, dataset_class = MODEL_CLASSES[cfg.model.name]
        split_val_losses = []

        # Para cada split, treinamos um modelo do zero para avaliar a performance
        # dos hiperparâmetros de forma imparcial.
        for i, (train_dates, val_dates) in enumerate(splits):
            # Instancia um novo modelo para cada split para garantir um começo limpo
            model_hparams = {**data_dims, **cfg.model}
            model = model_class(**model_hparams)

            # Prepara os dados para o split atual
            df_train_split = df_train_val[df_train_val["Data e Hora"].isin(train_dates)]
            df_val_split = df_train_val[df_train_val["Data e Hora"].isin(val_dates)]

            ds_train = dataset_class(df_train_split, cfg.data.in_seq_len, cfg.data.out_seq_len, cfg.data.target_col)
            ds_val = dataset_class(df_val_split, cfg.data.in_seq_len, cfg.data.out_seq_len, cfg.data.target_col)

            dl_train = DataLoader(ds_train, batch_size=cfg.training.batch_size_train, shuffle=True,
                                  num_workers=cfg.training.num_workers, persistent_workers=True if cfg.training.num_workers > 0 else False)
            dl_val = DataLoader(ds_val, batch_size=cfg.training.batch_size_val, shuffle=False,
                                num_workers=cfg.training.num_workers, persistent_workers=True if cfg.training.num_workers > 0 else False)

            # 3. Configurar e rodar o Trainer do Lightning
            checkpoint_callback = ModelCheckpoint(monitor="val/loss", mode="min")
            pruning_callback = PyTorchLightningPruningCallback(trial, monitor="val/loss")

            trainer = Trainer(
                max_epochs=cfg.optimization.max_epochs,
                logger=False,  # Desativa logs do Lightning para não poluir a saída
                callbacks=[checkpoint_callback, pruning_callback],
                enable_progress_bar=False,
                enable_model_summary=False,
                accelerator="auto",
                devices=1,
            )

            trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)

            # Coleta a melhor perda de validação para este split
            best_score = checkpoint_callback.best_model_score
            split_val_losses.append(best_score.item() if best_score is not None else float("inf"))

        # 4. Calcular métrica final, logar e retornar
        final_metric = np.mean([loss for loss in split_val_losses if not np.isinf(loss)])
        if np.isnan(final_metric):
            final_metric = float("inf")  # Penaliza trials que falharam

        mlflow.log_metric("avg_val_loss", final_metric)
        mlflow.set_tag("status", "completed")

        return final_metric


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def run_optimization(cfg: DictConfig):
    """
    Script principal para orquestrar a otimização de hiperparâmetros.
    """
    print("--- Iniciando Otimização de Hiperparâmetros ---")
    print(OmegaConf.to_yaml(cfg))
    seed_everything(cfg.seed)

    torch.set_float32_matmul_precision('medium')

    # 1. Carregar e processar os dados UMA VEZ
    df_full = processing.load_and_preprocess_data(
        cfg.data.data_root, cfg.data.imputed_csv_name, cfg.data.use_cols,
        cfg.data.estacoes, cfg.data.start_date
    )
    if cfg.data.use_lag_24:
        df_full = processing.add_lag_features(df_full, cfg.data.target_col, lags=list(range(1, 25)))
    df_full = processing.add_time_features(df_full, fourier_order=cfg.data.fourier_order)
    df_full = df_full.dropna().reset_index(drop=True)

    # 2. Preparar dados para validação (sem o conjunto de teste)
    unique_dates = sorted(df_full["Data e Hora"].unique())
    n_test_dates = int(len(unique_dates) * 0.15)
    test_dates = unique_dates[-n_test_dates:]
    df_train_val = df_full[~df_full["Data e Hora"].isin(test_dates)]

    splits = processing.create_walk_forward_splits(
        df_train_val, cfg.training.n_splits_validation, 0.15, 0.5
    )

    # 3. Calcular dimensões dos dados para passar ao modelo
    numeric_cols = [c for c in df_full.columns if c not in ["Data e Hora", "Estacao"]]
    num_stations = df_full["Estacao"].nunique()

    data_dims = {
        "encoder_input_dim": len(numeric_cols) + num_stations,
        "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": (len(numeric_cols) - 1) + num_stations,
        "out_seq_len": cfg.data.out_seq_len
    }

    # 4. Configurar estudo do Optuna e MLflow
    study_name = f"optuna_{cfg.model.name}"
    storage_path = f"sqlite:///{study_name}.db"
    study = optuna.create_study(
        direction="minimize",
        study_name=study_name,
        storage=storage_path,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner()
    )

    mlflow.set_experiment(cfg.mlflow.experiment_name)
    with mlflow.start_run(run_name=f"Optuna_{cfg.model.name}", log_system_metrics=True) as parent_run:
        mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))

        study.optimize(
            lambda trial: objective(trial, cfg, df_train_val, splits, data_dims),
            n_trials=cfg.optimization.n_trials,
            timeout=cfg.optimization.timeout_seconds,
            gc_after_trial=True
        )


        print(f"\n--- Otimização Concluída ---")
        print(f"Número de trials finalizados: {len(study.trials)}")

        best_trial = study.best_trial
        print(f"Melhor trial: #{best_trial.number}")
        print(f"  Valor (avg_val_loss): {best_trial.value:.6f}")
        print("  Parâmetros:")
        for key, value in best_trial.params.items():
            print(f"    {key}: {value}")

        mlflow.log_params({f"best_{k}": v for k, v in best_trial.params.items()})
        mlflow.log_metric("best_val_loss", best_trial.value)

        # Limpa o diretório temporário de checkpoints do Optuna, se existir
        temp_checkpoint_dir = f"./optuna_temp_checkpoints_{cfg.model.name}"
        if os.path.exists(temp_checkpoint_dir):
            shutil.rmtree(temp_checkpoint_dir)


if __name__ == "__main__":
    run_optimization()