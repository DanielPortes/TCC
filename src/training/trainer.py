# File: src/training/trainer.py
import warnings
from typing import Dict, Any
import lightning.pytorch as pl
import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from lightning.pytorch.callbacks import (EarlyStopping, ModelCheckpoint,
                                         RichProgressBar, LearningRateMonitor)
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf
# Removido PruningCallback para evitar problemas com CV
from torch.utils.data import DataLoader
from src.data import datasets, processing
from src.models import (lstm_direct, lstm_recursive, seq2seq_attention, seq2seq_attention_residual,
                        seq2seq_basic)
from src.training.callbacks import TeacherForcingRatioLogger

warnings.filterwarnings("ignore", "Trying to infer the `batch_size` from an ambiguous collection.*")

MODEL_CLASSES = {
    "lstm_recursive": (lstm_recursive.RecursiveLSTMLightningModule, datasets.LSTMDataset),
    "lstm_direct": (lstm_direct.DirectLSTMLightningModule, datasets.LSTMDataset),
    "seq2seq_basic": (seq2seq_basic.Seq2SeqLightningModule, datasets.Seq2SeqDataset),
    "seq2seq_attention": (seq2seq_attention.Seq2SeqAttnScheduledLightningModule, datasets.Seq2SeqDataset),
    "seq2seq_attention_no_ss": (seq2seq_attention.Seq2SeqAttnScheduledLightningModule, datasets.Seq2SeqDataset),
    # Mapeia para o mesmo
    "seq2seq_attention_bilstm": (seq2seq_attention.Seq2SeqAttnScheduledLightningModule, datasets.Seq2SeqDataset),
    # Mapeia para o mesmo
    "seq2seq_attention_residual": (seq2seq_attention_residual.Seq2SeqAttnResidualLightningModule,
                                   datasets.Seq2SeqDataset),
}


def get_search_space(trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
    # Otimização de espaço de busca para TCC
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "dropout": trial.suggest_float("dropout", 0.1, 0.4)
    }

    if "lstm" in model_name or "seq2seq_basic" in model_name:
        params["hidden_dim"] = trial.suggest_int("hidden_dim", 48, 128, step=16)
        params["num_layers"] = trial.suggest_int("num_layers", 1, 2)
    elif "seq2seq_attention" in model_name:
        # Atenção costuma ser mais pesada, limitando um pouco para a 3070
        params["hidden_dim_encoder"] = trial.suggest_int("hidden_dim_encoder", 48, 112, step=16)
        params["hidden_dim_decoder"] = trial.suggest_int("hidden_dim_decoder", 32, 96, step=16)
        # Bidirectional hardcoded no config ou testado aqui? Vamos deixar pelo config

    return params


def _objective(trial: optuna.Trial, cfg: DictConfig, df_train_val, splits, data_dims, parent_run_id):
    hparams_to_tune = get_search_space(trial, cfg.model.name)
    temp_cfg = cfg.copy()
    OmegaConf.update(temp_cfg, "model", {**temp_cfg.model, **hparams_to_tune})

    model_class, dataset_class = MODEL_CLASSES[temp_cfg.model.name]

    # IMPORTANTE: Ordenar colunas numéricas igual ao Dataset para calcular estatísticas corretamente
    numeric_cols = sorted([c for c in df_train_val.columns if
                           c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df_train_val[c])])

    # Normalização
    normalization_cfg = temp_cfg.get("normalization", OmegaConf.create({"strategy": "station_train_only"}))
    normalization_strategy = normalization_cfg.get("strategy", "station_train_only")

    station_stats_global = None
    if normalization_strategy == "global_train_only":
        station_stats_global = processing.compute_station_stats(df_train_val, numeric_cols)

    split_val_losses = []

    # Logger por trial
    mlf_logger = MLFlowLogger(
        experiment_name=temp_cfg.mlflow.experiment_name,
        run_name=f"trial_{trial.number}",
        tags={"mlflow.parentRunId": parent_run_id, "trial_number": str(trial.number)}
    )
    mlf_logger.log_hyperparams(hparams_to_tune)

    # Cross-Validation loop
    for i, (train_dates, val_dates) in enumerate(splits):
        # Reiniciar modelo a cada fold
        model = model_class(**{**data_dims, **temp_cfg.model, "scheduler": temp_cfg.training.scheduler})

        df_train_split = df_train_val[df_train_val["Data e Hora"].isin(train_dates)]
        df_val_split = df_train_val[df_train_val["Data e Hora"].isin(val_dates)]

        if station_stats_global:
            station_stats = station_stats_global
        else:
            station_stats = processing.compute_station_stats(df_train_split, numeric_cols)

        ds_train = dataset_class(df_train_split, temp_cfg.experiment.in_seq_len, temp_cfg.experiment.out_seq_len,
                                 temp_cfg.data_source.target_col, station_stats)
        ds_val = dataset_class(df_val_split, temp_cfg.experiment.in_seq_len, temp_cfg.experiment.out_seq_len,
                               temp_cfg.data_source.target_col, station_stats)

        dl_train = DataLoader(ds_train, batch_size=temp_cfg.training.batch_size_train, shuffle=True,
                              num_workers=temp_cfg.training.num_workers,
                              persistent_workers=True if temp_cfg.training.num_workers > 0 else False)
        dl_val = DataLoader(ds_val, batch_size=temp_cfg.training.batch_size_val, shuffle=False,
                            num_workers=temp_cfg.training.num_workers,
                            persistent_workers=True if temp_cfg.training.num_workers > 0 else False)

        trainer = pl.Trainer(
            max_epochs=temp_cfg.optimization.max_epochs,
            logger=mlf_logger,
            callbacks=[
                EarlyStopping(monitor="val/loss", patience=3, mode="min"),  # Fail fast na otimização
            ],
            accelerator="gpu",
            devices=1,
            enable_progress_bar=False,
            enable_model_summary=False,  # Reduz log
            gradient_clip_val=temp_cfg.training.get("gradient_clip_val", 1.0)
        )

        trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)

        val_loss = trainer.callback_metrics.get("val/loss")
        if val_loss is not None:
            split_val_losses.append(val_loss.item())
        else:
            split_val_losses.append(float("inf"))

    # Métrica final da trial é a média dos folds
    final_metric = np.mean([loss for loss in split_val_losses if not np.isinf(loss)]) if split_val_losses else float(
        "inf")

    # Log manual da métrica final no MLflow para facilitar comparação
    mlf_logger.log_metrics({"cv_val_loss_mean": final_metric})

    return final_metric


def run_optuna_study(cfg: DictConfig, dataset_path: str, parent_run_id: str) -> Dict[str, Any]:
    pl.seed_everything(cfg.seed)

    # Leitura e Preparação
    df_full = pd.read_csv(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())

    # Hold-out Test set
    n_test_dates = int(len(unique_dates) * 0.15)
    test_dates = unique_dates[-n_test_dates:]
    df_train_val = df_full[~df_full["Data e Hora"].isin(test_dates)]

    # TimeSeries CV splits
    splits = processing.create_walk_forward_splits(df_train_val, cfg.training.n_splits_validation, 0.15, 0.5)

    # Dimensões
    numeric_cols = sorted([c for c in df_full.columns if
                           c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df_full[c])])
    num_numeric = len(numeric_cols)
    num_stations = df_full["Estacao"].nunique()

    data_dims = {
        "input_dim": num_numeric + num_stations,
        "encoder_input_dim": num_numeric + num_stations,
        "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": (num_numeric - 1) + num_stations,  # -1 remove o target
        "out_seq_len": cfg.experiment.out_seq_len,
        "target_idx_in_numeric": numeric_cols.index(cfg.data_source.target_col)
    }

    # Optuna Setup
    storage_name = "sqlite:///optuna_studies.db"
    study_name = f"optuna_{cfg.run_name_tag}"

    study = optuna.create_study(
        direction="minimize",
        study_name=study_name,
        storage=storage_name,
        load_if_exists=True,
        # Sem Pruner para garantir estabilidade no CV
    )

    study.optimize(
        lambda trial: _objective(trial, cfg, df_train_val, splits, data_dims, parent_run_id),
        n_trials=cfg.optimization.n_trials,
        timeout=cfg.optimization.timeout_seconds,
        gc_after_trial=True
    )

    return study.best_trial.params


def run_final_model_training(cfg: DictConfig, dataset_path: str, best_params: Dict[str, Any], parent_run_id: str) -> \
Dict[str, float]:
    pl.seed_everything(cfg.seed, workers=True)
    final_cfg = cfg.copy()
    OmegaConf.update(final_cfg, "model", {**final_cfg.model, **best_params})

    df_full = pd.read_csv(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())

    # Divisão Cronológica Estrita
    test_ratio = 0.15
    val_ratio = 0.15
    n_test = int(len(unique_dates) * test_ratio)
    n_val = int(len(unique_dates) * val_ratio)

    test_dates = unique_dates[-n_test:]
    val_dates = unique_dates[-(n_test + n_val):-n_test]
    train_dates = unique_dates[:-(n_test + n_val)]

    df_train = df_full[df_full["Data e Hora"].isin(train_dates)]
    df_val = df_full[df_full["Data e Hora"].isin(val_dates)]
    df_test = df_full[df_full["Data e Hora"].isin(test_dates)]

    # Stats calculados APENAS no treino final
    numeric_cols = sorted([c for c in df_full.columns if
                           c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df_full[c])])
    station_stats = processing.compute_station_stats(df_train, numeric_cols)

    # Configuração do Modelo
    model_class, dataset_class = MODEL_CLASSES[final_cfg.model.name]

    num_numeric = len(numeric_cols)
    num_stations = df_full["Estacao"].nunique()

    model_hparams = {
        "input_dim": num_numeric + num_stations,
        "encoder_input_dim": num_numeric + num_stations,
        "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": (num_numeric - 1) + num_stations,
        "out_seq_len": final_cfg.experiment.out_seq_len,
        "target_idx_in_numeric": numeric_cols.index(final_cfg.data_source.target_col),
        **final_cfg.model,
        "scheduler": final_cfg.training.scheduler
    }

    model = model_class(**model_hparams)

    # Callbacks
    callbacks = [
        ModelCheckpoint(monitor="val/loss", save_top_k=1, filename="best_model", mode="min"),
        EarlyStopping(monitor="val/loss", patience=final_cfg.training.patience_final, mode="min"),
        RichProgressBar(),
        LearningRateMonitor(logging_interval='epoch'),
        TeacherForcingRatioLogger()
    ]

    mlf_logger = MLFlowLogger(experiment_name=final_cfg.mlflow.experiment_name, run_id=parent_run_id)

    trainer = pl.Trainer(
        max_epochs=final_cfg.training.max_epochs_final,
        logger=mlf_logger,
        callbacks=callbacks,
        accelerator="gpu",
        devices=1,
        precision=final_cfg.training.precision,
        gradient_clip_val=final_cfg.training.get("gradient_clip_val", 1.0),
        deterministic=final_cfg.training.get("deterministic", False),
        accumulate_grad_batches=final_cfg.training.accumulate_grad_batches
    )

    # DataLoaders
    ds_train = dataset_class(df_train, final_cfg.experiment.in_seq_len, final_cfg.experiment.out_seq_len,
                             final_cfg.data_source.target_col, station_stats)
    ds_val = dataset_class(df_val, final_cfg.experiment.in_seq_len, final_cfg.experiment.out_seq_len,
                           final_cfg.data_source.target_col, station_stats)
    ds_test = dataset_class(df_test, final_cfg.experiment.in_seq_len, final_cfg.experiment.out_seq_len,
                            final_cfg.data_source.target_col, station_stats, return_dates=True)

    # Otimização de Workers
    use_persistent_workers = True if final_cfg.training.num_workers > 0 else False

    dl_train = DataLoader(ds_train, batch_size=final_cfg.training.batch_size_train, shuffle=True,
                          num_workers=final_cfg.training.num_workers, persistent_workers=use_persistent_workers,
                          pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size=final_cfg.training.batch_size_val, shuffle=False,
                        num_workers=final_cfg.training.num_workers, persistent_workers=use_persistent_workers,
                        pin_memory=True)
    dl_test = DataLoader(ds_test, batch_size=final_cfg.training.batch_size_test,
                         num_workers=final_cfg.training.num_workers, collate_fn=datasets.test_collate_fn)

    # Fit & Test
    trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)

    # Avalia no melhor checkpoint
    test_metrics = trainer.test(model, dataloaders=dl_test, ckpt_path="best")[0]

    # Salva modelo final no MLflow
    if trainer.checkpoint_callback.best_model_path:
        best_model = model_class.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
        # Remover log de modelo pesado se espaço for problema, mas bom para TCC
        # mlflow.pytorch.log_model(pytorch_model=best_model, artifact_path="model_artifact")

    return test_metrics