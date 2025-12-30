# File: src/training/trainer.py
import os
import json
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
    # Aumentei o range de dropout pois redes profundas precisam de mais regularização
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5)
    }

    # Range unificado e justo, mas seguro para 8GB VRAM
    # LSTMs convencionais raramente passam de 3 camadas sem residual
    # Com residual, podem ir a 4 ou 5, mas vamos testar até 3 ou 4 para ser viável.
    MAX_LAYERS = 5  # Sugestão segura. Se quiser arriscar, ponha 4.

    if "lstm" in model_name or "seq2seq_basic" in model_name:
        params["hidden_dim"] = trial.suggest_int("hidden_dim", 64, 128, step=16)
        params["num_layers"] = trial.suggest_int("num_layers", 1, MAX_LAYERS)

    elif "seq2seq_attention" in model_name:
        # Modelos com attention gastam mais memória, cuidado ao aumentar muito
        params["hidden_dim_encoder"] = trial.suggest_int("hidden_dim_encoder", 64, 128, step=16)
        params["hidden_dim_decoder"] = trial.suggest_int("hidden_dim_decoder", 64, 128, step=16)

        # Aqui está o pulo do gato: Se for residual, damos uma colher de chá a mais?
        # Cientificamente melhor: Igualdade.
        params["num_layers"] = trial.suggest_int("num_layers", 1, MAX_LAYERS)

    return params

def _objective(trial: optuna.Trial, cfg: DictConfig, df_train_val, splits, data_dims, parent_run_id):
    hparams_to_tune = get_search_space(trial, cfg.model.name)
    temp_cfg = cfg.copy()
    OmegaConf.update(temp_cfg, "model", {**temp_cfg.model, **hparams_to_tune})

    model_class, dataset_class = MODEL_CLASSES[temp_cfg.model.name]

    # Guardrail: falhar cedo com erro claro se faltar dimensão obrigatória.
    if temp_cfg.model.name == "seq2seq_basic":
        required_keys = ("encoder_input_dim", "decoder_input_dim", "out_seq_len")
    elif "seq2seq_attention" in temp_cfg.model.name:
        required_keys = ("encoder_input_dim", "decoder_input_dim_target_only", "decoder_exog_dim", "out_seq_len")
    else:
        required_keys = ("input_dim", "out_seq_len")

    missing_keys = [k for k in required_keys if k not in data_dims]
    if missing_keys:
        raise ValueError(
            f"Dimensões faltando para o modelo '{temp_cfg.model.name}': {missing_keys}. "
            f"data_dims={sorted(list(data_dims.keys()))}"
        )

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

    # Use CSVLogger/None instead of MLFlowLogger to avoid run spam in UI
    # We will log the optimization progress to the parent run manually
    logger_internal = False # or pl.loggers.CSVLogger("logs", name=f"trial_{trial.number}")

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

        # MELHORIA AQUI: Configuração robusta do DataLoader
        # Se temos workers, usamos persistent_workers para não recriar processos a cada epoch
        use_persistent_workers = True if temp_cfg.training.num_workers > 0 else False

        dl_train = DataLoader(
            ds_train,
            batch_size=temp_cfg.training.batch_size_train,
            shuffle=True,
            num_workers=temp_cfg.training.num_workers,
            persistent_workers=use_persistent_workers,
            pin_memory=True  # Força pin_memory para transferência rápida CPU->GPU
        )
        dl_val = DataLoader(
            ds_val,
            batch_size=temp_cfg.training.batch_size_val,
            shuffle=False,
            num_workers=temp_cfg.training.num_workers,
            persistent_workers=use_persistent_workers,
            pin_memory=True
        )

        trainer = pl.Trainer(
            max_epochs=temp_cfg.optimization.max_epochs,
            logger=logger_internal,
            callbacks=[
                EarlyStopping(monitor="val/loss", patience=3, mode="min"),
            ],
            accelerator="gpu",
            devices=1,
            enable_progress_bar=False,
            enable_model_summary=False,
            gradient_clip_val=temp_cfg.training.get("gradient_clip_val", 1.0),
            # Desabilitar check de sanidade no Optuna economiza tempo
            num_sanity_val_steps=0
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

    # Log manual da métrica final no MLflow Parent Run (Visualization of HPO progress)
    try:
        mlflow.log_metric("optuna_trial_val_loss", final_metric, step=trial.number)
        # Also log params for this step if desired, but might be too much.
        # Instead, Optuna stores this. We just want to see the curve improving.
    except Exception:
        pass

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
        # Para Seq2Seq básico, o decoder recebe [target_t, exógenas_t] em cada passo.
        # Para modelos com atenção, usamos a decomposição target-only + exógenas.
        "decoder_input_dim": (1 + (num_numeric - 1) + num_stations),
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

    # Ensure we are in the parent context for the lambda logging
    # Note: Optuna runs sequentially by default so this is safe
    with mlflow.start_run(run_id=parent_run_id):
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
        "decoder_input_dim": (1 + (num_numeric - 1) + num_stations),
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
        accumulate_grad_batches=final_cfg.training.accumulate_grad_batches,
        # Benchmark ajuda a encontrar o melhor algoritmo de convolução/RNN para o hardware
        benchmark=True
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
    dl_test = DataLoader(
        ds_test,
        batch_size=final_cfg.training.batch_size_test,
        num_workers=final_cfg.training.num_workers,
        collate_fn=datasets.test_collate_fn,
        # Test loader geralmente não precisa de persistent workers se rodar uma vez só
        persistent_workers=use_persistent_workers,
        pin_memory=True
    )

    # Fit & Test
    trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)

    # Avalia no melhor checkpoint
    test_metrics = trainer.test(model, dataloaders=dl_test, ckpt_path="best")[0]

    # Salva modelo final no MLflow
    if trainer.checkpoint_callback.best_model_path:
        best_model = model_class.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)

        # Log do modelo PyTorch no MLflow (importante para reprodutibilidade)
        try:
            # Garante que estamos no contexto do run correto para logar artefatos via MLflow API puro
            with mlflow.start_run(run_id=parent_run_id):
                # Log da configuração completa como artefato JSON
                config_dict = OmegaConf.to_container(final_cfg, resolve=True)
                config_path = "model_config.json"
                with open(config_path, 'w') as f:
                    json.dump(config_dict, f, indent=2, default=str)
                mlflow.log_artifact(config_path, artifact_path="config")
                os.remove(config_path)

                # Log dos hiperparâmetros finais usados
                mlflow.log_params({
                    "final_hidden_dim": best_params.get("hidden_dim", best_params.get("hidden_dim_encoder", "N/A")),
                    "final_lr": best_params.get("lr", "N/A"),
                    "final_dropout": best_params.get("dropout", "N/A"),
                    "final_num_layers": best_params.get("num_layers", "N/A"),
                })

                # Log informações de treinamento
                mlflow.log_metrics({
                    "epochs_trained": trainer.current_epoch,
                    "best_val_loss": float(trainer.callback_metrics.get("val/loss", 0)),
                })

                # ---------------------------------------------------------
                # CORREÇÃO: Usar log_model para registro correto no MLflow
                # ---------------------------------------------------------
                print("Salvando modelo completo com mlflow.pytorch.log_model...")
                mlflow.pytorch.log_model(
                    pytorch_model=best_model,
                    artifact_path="model",
                    registered_model_name=final_cfg.run_name_tag  # Opcional: já registra no Registry
                )
                # ---------------------------------------------------------

        except Exception as e:
            print(f"AVISO: Falha ao salvar artefatos do modelo no MLflow: {e}")

    return test_metrics
