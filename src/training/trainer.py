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
from optuna.integration import PyTorchLightningPruningCallback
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
    "seq2seq_attention_residual": (seq2seq_attention_residual.Seq2SeqAttnResidualLightningModule,
                                   datasets.Seq2SeqDataset),
}


def get_search_space(trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
    """Define o espaço de busca de hiperparâmetros para o Optuna."""
    params = {"lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
              "dropout": trial.suggest_float("dropout", 0.05, 0.4)}
    if "lstm" in model_name or "seq2seq_basic" in model_name:
        params["hidden_dim"] = trial.suggest_int("hidden_dim", 32, 128, log=True)
        params["num_layers"] = trial.suggest_int("num_layers", 1, 3)
    elif "seq2seq_attention" in model_name:
        params["hidden_dim_encoder"] = trial.suggest_int("hidden_dim_encoder", 32, 128, log=True)
        params["hidden_dim_decoder"] = trial.suggest_int("hidden_dim_decoder", 32, 128, log=True)
        params["num_layers"] = trial.suggest_int("num_layers", 1, 2)
    return params


def _objective(trial: optuna.Trial, cfg: DictConfig, df_train_val, splits, data_dims, parent_run_id):
    """Função objetivo para a otimização com Optuna, usando validação cruzada walk-forward."""
    hparams_to_tune = get_search_space(trial, cfg.model.name)
    temp_cfg = cfg.copy()
    OmegaConf.update(temp_cfg, "model", {**temp_cfg.model, **hparams_to_tune})

    model_class, dataset_class = MODEL_CLASSES[temp_cfg.model.name]
    numeric_cols = [c for c in df_train_val.columns if
                    c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df_train_val[c])]

    normalization_cfg = temp_cfg.get("normalization")
    if normalization_cfg is None:
        warnings.warn("Config is missing `normalization` block. Defaulting to station-level stats.")
        normalization_cfg = OmegaConf.create({"strategy": "station_train_only"})
    normalization_strategy = normalization_cfg.get("strategy", "station_train_only")
    if "strategy" not in normalization_cfg:
        warnings.warn("Config is missing `normalization.strategy`. Defaulting to 'station_train_only'.")

    station_stats_global = None
    if normalization_strategy == "global_train_only":
        station_stats_global = processing.compute_station_stats(df_train_val, numeric_cols)

    split_val_losses = []
    mlf_logger = MLFlowLogger(experiment_name=temp_cfg.mlflow.experiment_name, run_name=f"trial_{trial.number}",
                              tags={"mlflow.parentRunId": parent_run_id})
    mlf_logger.log_hyperparams(hparams_to_tune)

    for i, (train_dates, val_dates) in enumerate(splits):
        model = model_class(**{**data_dims, **temp_cfg.model, "scheduler": temp_cfg.training.scheduler})

        df_train_split = df_train_val[df_train_val["Data e Hora"].isin(train_dates)]
        df_val_split = df_train_val[df_train_val["Data e Hora"].isin(val_dates)]

        if station_stats_global:
            station_stats = station_stats_global
        else:  # station_train_only
            station_stats = processing.compute_station_stats(df_train_split, numeric_cols)

        ds_train = dataset_class(df_train_split, temp_cfg.experiment.in_seq_len, temp_cfg.experiment.out_seq_len,
                                 temp_cfg.data_source.target_col, station_stats)
        ds_val = dataset_class(df_val_split, temp_cfg.experiment.in_seq_len, temp_cfg.experiment.out_seq_len,
                               temp_cfg.data_source.target_col, station_stats)

        dl_train = DataLoader(ds_train, batch_size=temp_cfg.training.batch_size_train, shuffle=True,
                              num_workers=temp_cfg.training.num_workers)
        dl_val = DataLoader(ds_val, batch_size=temp_cfg.training.batch_size_val, shuffle=False,
                            num_workers=temp_cfg.training.num_workers)

        trainer = pl.Trainer(
            max_epochs=temp_cfg.optimization.max_epochs,
            logger=mlf_logger,
            callbacks=[
                ModelCheckpoint(monitor="val/loss"),
                PyTorchLightningPruningCallback(trial, monitor="val/loss")
            ],
            accelerator="gpu",
            devices=1,
            enable_progress_bar=False,
            gradient_clip_val=temp_cfg.training.get("gradient_clip_val", 0.0)
        )
        trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)
        split_val_losses.append(trainer.callback_metrics.get("val/loss", torch.tensor(float("inf"))).item())
        if trial.should_prune(): break

    final_metric = np.mean([loss for loss in split_val_losses if not np.isinf(loss)]) if split_val_losses else float(
        "inf")
    return final_metric


def run_optuna_study(cfg: DictConfig, dataset_path: str, parent_run_id: str) -> Dict[str, Any]:
    """Orquestra o estudo de otimização de hiperparâmetros com Optuna."""
    pl.seed_everything(cfg.seed)
    df_full = pd.read_csv(dataset_path, parse_dates=["Data e Hora"])

    # Usa 85% dos dados para a busca de hiperparâmetros (treino+validação)
    unique_dates = sorted(df_full["Data e Hora"].unique())
    n_test_dates = int(len(unique_dates) * 0.15)
    test_dates = unique_dates[-n_test_dates:]
    df_train_val = df_full[~df_full["Data e Hora"].isin(test_dates)]

    splits = processing.create_walk_forward_splits(df_train_val, cfg.training.n_splits_validation, 0.15, 0.5)

    numeric_cols = [c for c in df_full.columns if c not in ["Data e Hora", "Estacao"]]
    data_dims = {"input_dim": len(numeric_cols) + df_full["Estacao"].nunique(),
                 "encoder_input_dim": len(numeric_cols) + df_full["Estacao"].nunique(),
                 "decoder_input_dim_target_only": 1,
                 "decoder_exog_dim": (len(numeric_cols) - 1) + df_full["Estacao"].nunique(),
                 "out_seq_len": cfg.experiment.out_seq_len,
                 "target_idx_in_numeric": numeric_cols.index(cfg.data_source.target_col)}

    study = optuna.create_study(direction="minimize", study_name=f"optuna_{cfg.run_name_tag}",
                                storage="sqlite:///optuna_studies.db", load_if_exists=True,
                                pruner=optuna.pruners.MedianPruner())

    study.optimize(lambda trial: _objective(trial, cfg, df_train_val, splits, data_dims, parent_run_id),
                   n_trials=cfg.optimization.n_trials, timeout=cfg.optimization.timeout_seconds, gc_after_trial=True)

    return study.best_trial.params


def run_final_model_training(cfg: DictConfig, dataset_path: str, best_params: Dict[str, Any], parent_run_id: str) -> \
        Dict[str, float]:
    """
    Executa o treinamento final do modelo com os melhores hiperparâmetros.
    Utiliza uma divisão cronológica estrita de treino/validação/teste para evitar vazamento de dados.
    """
    pl.seed_everything(cfg.seed, workers=True)
    final_cfg = cfg.copy()
    OmegaConf.update(final_cfg, "model", {**final_cfg.model, **best_params})

    df_full = pd.read_csv(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())

    # --- INÍCIO DA CORREÇÃO: Divisão estrita de treino, validação e teste ---
    test_ratio = 0.15
    val_ratio = 0.15

    n_test_dates = int(len(unique_dates) * test_ratio)
    n_val_dates = int(len(unique_dates) * val_ratio)

    test_dates = unique_dates[-n_test_dates:]
    val_dates = unique_dates[-(n_test_dates + n_val_dates):-n_test_dates]
    train_dates = unique_dates[:-(n_test_dates + n_val_dates)]

    df_train = df_full[df_full["Data e Hora"].isin(train_dates)]
    df_val = df_full[df_full["Data e Hora"].isin(val_dates)]
    df_test = df_full[df_full["Data e Hora"].isin(test_dates)]
    # --- FIM DA CORREÇÃO ---

    numeric_cols = [c for c in df_full.columns if c not in ["Data e Hora", "Estacao"]]

    # CORREÇÃO: Calcular estatísticas APENAS no conjunto de treino
    station_stats = processing.compute_station_stats(df_train, numeric_cols)

    model_class, dataset_class = MODEL_CLASSES[final_cfg.model.name]
    model_hparams = {"input_dim": len(numeric_cols) + df_full["Estacao"].nunique(),
                     "encoder_input_dim": len(numeric_cols) + df_full["Estacao"].nunique(),
                     "decoder_input_dim_target_only": 1,
                     "decoder_exog_dim": (len(numeric_cols) - 1) + df_full["Estacao"].nunique(),
                     "out_seq_len": final_cfg.experiment.out_seq_len,
                     "target_idx_in_numeric": numeric_cols.index(final_cfg.data_source.target_col), **final_cfg.model,
                     "scheduler": final_cfg.training.scheduler}
    model = model_class(**model_hparams)

    callbacks = [ModelCheckpoint(monitor="val/loss", save_top_k=1, filename="best_model"),
                 EarlyStopping(monitor="val/loss", patience=final_cfg.training.patience_final), RichProgressBar(),
                 LearningRateMonitor(logging_interval='epoch'), TeacherForcingRatioLogger()]

    mlf_logger = MLFlowLogger(experiment_name=final_cfg.mlflow.experiment_name, run_id=parent_run_id)

    trainer = pl.Trainer(
        max_epochs=final_cfg.training.max_epochs_final,
        logger=mlf_logger,
        callbacks=callbacks,
        accelerator="gpu",
        devices=1,
        precision=final_cfg.training.precision,
        gradient_clip_val=final_cfg.training.get("gradient_clip_val", 0.0),
        deterministic=final_cfg.training.get("deterministic", False),
        accumulate_grad_batches=final_cfg.training.accumulate_grad_batches
    )

    # CORREÇÃO: Usar os DataFrames corretos para cada Dataset
    ds_train = dataset_class(df_train, final_cfg.experiment.in_seq_len, final_cfg.experiment.out_seq_len,
                             final_cfg.data_source.target_col, station_stats)
    ds_val = dataset_class(df_val, final_cfg.experiment.in_seq_len, final_cfg.experiment.out_seq_len,
                           final_cfg.data_source.target_col, station_stats)
    ds_test_full = dataset_class(df_test, final_cfg.experiment.in_seq_len, final_cfg.experiment.out_seq_len,
                                 final_cfg.data_source.target_col, station_stats, return_dates=True)

    use_persistent_workers = True if final_cfg.training.num_workers > 0 else False
    pin_memory = final_cfg.training.get("pin_memory", False) and use_persistent_workers

    dl_train = DataLoader(ds_train, batch_size=final_cfg.training.batch_size_train, shuffle=True,
                          num_workers=final_cfg.training.num_workers,
                          persistent_workers=use_persistent_workers,
                          pin_memory=pin_memory)
    dl_val = DataLoader(ds_val, batch_size=final_cfg.training.batch_size_val, shuffle=False,
                        num_workers=final_cfg.training.num_workers,
                        persistent_workers=use_persistent_workers,
                        pin_memory=pin_memory)
    dl_test = DataLoader(ds_test_full, batch_size=final_cfg.training.batch_size_test,
                         num_workers=final_cfg.training.num_workers, collate_fn=datasets.test_collate_fn)

    # Treinamento usa dl_train e dl_val
    trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)

    # Teste final usa dl_test no melhor checkpoint encontrado na validação
    trainer.test(model, dataloaders=dl_test, ckpt_path="best")

    if trainer.checkpoint_callback.best_model_path:
        best_model = model_class.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
        mlflow.pytorch.log_model(pytorch_model=best_model, artifact_path="model_artifact",
                                 registered_model_name=final_cfg.model.name)

    return {k: v.item() for k, v in trainer.callback_metrics.items() if k.startswith("test/")}
