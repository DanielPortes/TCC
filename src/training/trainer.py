import warnings
import numpy as np
import optuna
import mlflow
import lightning.pytorch as pl
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from optuna.integration import PyTorchLightningPruningCallback

# Importa de outros módulos dentro do pacote 'src'
from src.data import datasets
from src.models import lstm_recursive, lstm_direct, seq2seq_basic, seq2seq_attention

warnings.filterwarnings("ignore", "Trying to infer the `batch_size` from an ambiguous collection.*")

MODEL_CLASSES = {
    "lstm_recursive": (lstm_recursive.RecursiveLSTMLightningModule, datasets.LSTMDataset),
    "lstm_direct": (lstm_direct.DirectLSTMLightningModule, datasets.LSTMDataset),
    "seq2seq_basic": (seq2seq_basic.Seq2SeqLightningModule, datasets.Seq2SeqDataset),
    "seq2seq_attention": (seq2seq_attention.Seq2SeqAttnScheduledLightningModule, datasets.Seq2SeqDataset),
}


def get_search_space(trial: optuna.Trial, model_name: str) -> dict:
    """Define o espaço de busca de hiperparâmetros para o Optuna."""
    # ... (código da função get_search_space como no original) ...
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


def run_optuna_study(
        cfg: DictConfig,
        df_train_val,
        splits,
        data_dims,
        mlflow_parent_run_id: str
) -> dict:
    """
    Executa um estudo completo do Optuna para um determinado conjunto de configurações.

    Args:
        cfg: Configuração do Hydra.
        df_train_val: DataFrame para treinamento e validação.
        splits: Splits de validação walk-forward.
        data_dims: Dimensões dos dados para o modelo.
        mlflow_parent_run_id: ID do Run pai do MLflow para aninhar os trials.

    Returns:
        Um dicionário com os melhores hiperparâmetros encontrados.
    """

    def objective(trial: optuna.Trial) -> float:
        # Usa o ID do run pai para aninhar este trial
        with mlflow.start_run(run_id=mlflow_parent_run_id, nested=True) as run:
            hparams_to_tune = get_search_space(trial, cfg.model.name)
            mlflow.log_params(hparams_to_tune)

            # Cria uma cópia local da config para este trial
            trial_cfg = cfg.copy()
            for key, value in hparams_to_tune.items():
                OmegaConf.update(trial_cfg, f"model.{key}", value)

            model_class, dataset_class = MODEL_CLASSES[trial_cfg.model.name]
            split_val_losses = []

            for i, (train_dates, val_dates) in enumerate(splits):
                model_hparams = {**data_dims, **trial_cfg.model}
                model = model_class(**model_hparams)

                df_train_split = df_train_val[df_train_val["Data e Hora"].isin(train_dates)]
                df_val_split = df_train_val[df_train_val["Data e Hora"].isin(val_dates)]

                ds_train = dataset_class(df_train_split, trial_cfg.data.in_seq_len, trial_cfg.data.out_seq_len,
                                         trial_cfg.data.target_col)
                ds_val = dataset_class(df_val_split, trial_cfg.data.in_seq_len, trial_cfg.data.out_seq_len,
                                       trial_cfg.data.target_col)

                dl_train = DataLoader(ds_train, batch_size=trial_cfg.training.batch_size_train, shuffle=True,
                                      num_workers=trial_cfg.training.num_workers)
                dl_val = DataLoader(ds_val, batch_size=trial_cfg.training.batch_size_val, shuffle=False,
                                    num_workers=trial_cfg.training.num_workers)

                trainer = pl.Trainer(
                    max_epochs=trial_cfg.optimization.max_epochs,
                    logger=False,
                    callbacks=[PyTorchLightningPruningCallback(trial, monitor="val/loss")],
                    enable_progress_bar=False,
                    accelerator="auto",
                )
                trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)
                split_val_losses.append(trainer.callback_metrics["val/loss"].item())

            final_metric = np.mean(split_val_losses)
            mlflow.log_metric("avg_val_loss", final_metric)
            return final_metric

    study = optuna.create_study(direction="minimize", pruner=optuna.pruners.MedianPruner())
    study.optimize(
        objective,
        n_trials=cfg.optimization.n_trials,
        timeout=cfg.optimization.timeout_seconds,
        gc_after_trial=True
    )

    mlflow.log_params({f"best_{k}": v for k, v in study.best_trial.params.items()})
    mlflow.log_metric("best_val_loss", study.best_trial.value)

    return study.best_trial.params


def run_final_model_training(
        cfg: DictConfig,
        df_full,
        data_dims,
        mlflow_parent_run_id: str
) -> dict:
    """
    Executa o treinamento final e teste de um modelo com hiperparâmetros definidos.

    Args:
        cfg: Configuração Hydra (já com os melhores hiperparâmetros).
        df_full: DataFrame completo com todos os dados.
        data_dims: Dimensões dos dados para o modelo.
        mlflow_parent_run_id: ID do Run pai do MLflow para aninhar o run de treino.

    Returns:
        Um dicionário com as métricas finais do conjunto de teste.
    """
    with mlflow.start_run(run_id=mlflow_parent_run_id, nested=True) as run:
        mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))

        # Split final dos dados
        unique_dates = sorted(df_full["Data e Hora"].unique())
        n_test_dates = int(len(unique_dates) * 0.15)
        test_dates = unique_dates[-n_test_dates:]
        df_test = df_full[df_full["Data e Hora"].isin(test_dates)]
        df_train_val = df_full[~df_full["Data e Hora"].isin(test_dates)]
        splits = create_walk_forward_splits(df_train_val, cfg.training.n_splits_validation, 0.15, 0.5)

        model_class, dataset_class = MODEL_CLASSES[cfg.model.name]
        model_hparams = {**data_dims, **cfg.model}
        model = model_class(**model_hparams)

        # Callbacks e Logger
        checkpoint_cb = ModelCheckpoint(monitor="val/loss", mode="min", save_top_k=1)
        early_stop_cb = EarlyStopping(monitor="val/loss", patience=cfg.training.patience_final, mode="min")
        mlf_logger = pl.loggers.MLFlowLogger(
            experiment_name=mlflow.get_experiment(mlflow.active_run().info.experiment_id).name, run_id=run.info.run_id)

        trainer = pl.Trainer(
            max_epochs=cfg.training.max_epochs_final,
            logger=mlf_logger,
            callbacks=[checkpoint_cb, early_stop_cb],
            accelerator="auto"
        )

        # Loop de treinamento walk-forward
        for i, (train_dates, val_dates) in enumerate(splits):
            df_train_split = df_train_val[df_train_val["Data e Hora"].isin(train_dates)]
            df_val_split = df_train_val[df_train_val["Data e Hora"].isin(val_dates)]
            ds_train = dataset_class(df_train_split, cfg.data.in_seq_len, cfg.data.out_seq_len, cfg.data.target_col)
            ds_val = dataset_class(df_val_split, cfg.data.in_seq_len, cfg.data.out_seq_len, cfg.data.target_col)
            dl_train = DataLoader(ds_train, batch_size=cfg.training.batch_size_train, shuffle=True,
                                  num_workers=cfg.training.num_workers)
            dl_val = DataLoader(ds_val, batch_size=cfg.training.batch_size_val, shuffle=False,
                                num_workers=cfg.training.num_workers)

            trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)
            if trainer.should_stop:
                trainer.should_stop = False  # Reset para o próximo split

        # Teste final
        ds_test = dataset_class(df_test, cfg.data.in_seq_len, cfg.data.out_seq_len, cfg.data.target_col,
                                return_dates=True)
        dl_test = DataLoader(ds_test, batch_size=cfg.training.batch_size_test, collate_fn=datasets.test_collate_fn,
                             num_workers=cfg.training.num_workers)

        test_results = trainer.test(model, dataloaders=dl_test, ckpt_path="best")

        # Log do modelo no MLflow Registry
        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="model",
            registered_model_name=cfg.model.name
        )

        # Retorna as métricas do teste para a tarefa do Prefect
        final_metrics = {k: v for k, v in trainer.callback_metrics.items() if "test" in k}
        return final_metrics