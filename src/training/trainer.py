import os
import shutil
import warnings
from typing import Dict, Any

import lightning.pytorch as pl
import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from lightning.pytorch.callbacks import (EarlyStopping, ModelCheckpoint,
                                         RichProgressBar)
from lightning.pytorch.loggers import MLFlowLogger
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf
from optuna.integration import PyTorchLightningPruningCallback
from torch.utils.data import DataLoader
from src.data import datasets, processing
from src.models import (lstm_direct, lstm_recursive, seq2seq_attention,
                        seq2seq_basic)
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import plotly.graph_objects as go

warnings.filterwarnings("ignore", "Trying to infer the `batch_size` from an ambiguous collection.*")

MODEL_CLASSES = {
    "lstm_recursive": (lstm_recursive.RecursiveLSTMLightningModule, datasets.LSTMDataset),
    "lstm_direct": (lstm_direct.DirectLSTMLightningModule, datasets.LSTMDataset),
    "seq2seq_basic": (seq2seq_basic.Seq2SeqLightningModule, datasets.Seq2SeqDataset),
    "seq2seq_attention": (seq2seq_attention.Seq2SeqAttnScheduledLightningModule, datasets.Seq2SeqDataset),
}


def get_search_space(trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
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


def _objective(trial: optuna.Trial, cfg: DictConfig, df_train_val, splits, data_dims, parent_run_id):
    with mlflow.start_run(nested=True) as run:
        trial_run_id = run.info.run_id
        mlflow.set_tag("mlflow.runName", f"trial_{trial.number}")

        hparams_to_tune = get_search_space(trial, cfg.model.name)
        mlflow.log_params(hparams_to_tune)

        temp_cfg = cfg.copy()
        for key, value in hparams_to_tune.items():
            OmegaConf.update(temp_cfg, f"model.{key}", value)

        model_class, dataset_class = MODEL_CLASSES[temp_cfg.model.name]

        split_val_losses = []
        for i, (train_dates, val_dates) in enumerate(splits):
            model_hparams = {**data_dims, **temp_cfg.model}
            model = model_class(**model_hparams)

            df_train_split = df_train_val[df_train_val["Data e Hora"].isin(train_dates)]
            df_val_split = df_train_val[df_train_val["Data e Hora"].isin(val_dates)]

            ds_train = dataset_class(df_train_split, temp_cfg.experiment.in_seq_len, temp_cfg.experiment.out_seq_len,
                                     temp_cfg.data_source.target_col)
            ds_val = dataset_class(df_val_split, temp_cfg.experiment.in_seq_len, temp_cfg.experiment.out_seq_len,
                                   temp_cfg.data_source.target_col)

            dl_train = DataLoader(ds_train, batch_size=temp_cfg.training.batch_size_train, shuffle=True,
                                  num_workers=temp_cfg.training.num_workers,
                                  persistent_workers=True if temp_cfg.training.num_workers > 0 else False)
            dl_val = DataLoader(ds_val, batch_size=temp_cfg.training.batch_size_val, shuffle=False,
                                num_workers=temp_cfg.training.num_workers,
                                persistent_workers=True if temp_cfg.training.num_workers > 0 else False)

            mlf_logger = MLFlowLogger(
                experiment_name=temp_cfg.mlflow.experiment_name,
                run_id=trial_run_id
            )

            checkpoint_callback = ModelCheckpoint(monitor="val/loss", mode="min")
            pruning_callback = PyTorchLightningPruningCallback(trial, monitor="val/loss")

            trainer = pl.Trainer(
                max_epochs=temp_cfg.optimization.max_epochs,
                logger=mlf_logger,
                callbacks=[checkpoint_callback, pruning_callback],
                enable_progress_bar=False,
                enable_model_summary=False,
                accelerator="auto",
            )

            trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)

            best_score = checkpoint_callback.best_model_score
            split_val_losses.append(best_score.item() if best_score is not None else float("inf"))

            if trial.should_prune():
                break

        final_metric = np.mean([loss for loss in split_val_losses if not np.isinf(loss)])
        if np.isnan(final_metric) or not split_val_losses:
            final_metric = float("inf")

        mlflow.log_metric("avg_val_loss", final_metric)
        mlflow.set_tag("status", "completed")
        return final_metric


def run_optuna_study(cfg: DictConfig, dataset_path: str, parent_run_id: str) -> Dict[str, Any]:
    pl.seed_everything(cfg.seed)
    torch.set_float32_matmul_precision('medium')

    df_full = pd.read_csv(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())
    n_test_dates = int(len(unique_dates) * 0.15)
    test_dates = unique_dates[-n_test_dates:]
    df_train_val = df_full[~df_full["Data e Hora"].isin(test_dates)]

    splits = processing.create_walk_forward_splits(
        df_train_val, cfg.training.n_splits_validation, 0.15, 0.5
    )

    numeric_cols = [c for c in df_full.columns if c not in ["Data e Hora", "Estacao"]]
    num_stations = df_full["Estacao"].nunique()
    decoder_input_dim = 1 + (len(numeric_cols) - 1) + num_stations

    data_dims = {
        "input_dim": len(numeric_cols) + num_stations,
        "encoder_input_dim": len(numeric_cols) + num_stations,
        "decoder_input_dim": decoder_input_dim,
        "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": (len(numeric_cols) - 1) + num_stations,
        "out_seq_len": cfg.experiment.out_seq_len,
        "target_idx_in_numeric": numeric_cols.index(cfg.data_source.target_col)
    }

    study_name = f"optuna_{cfg.model.name}_{cfg.feature_set.name}_{cfg.imputation.name}_{cfg.period.name}"
    storage_path = f"sqlite:///optuna_studies/{study_name}.db"
    os.makedirs("optuna_studies", exist_ok=True)
    study = optuna.create_study(
        direction="minimize",
        study_name=study_name,
        storage=storage_path,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner()
    )

    study.optimize(
        lambda trial: _objective(trial, cfg, df_train_val, splits, data_dims, parent_run_id),
        n_trials=cfg.optimization.n_trials,
        timeout=cfg.optimization.timeout_seconds,
        gc_after_trial=True
    )

    print(f"\n--- Otimização Concluída para {cfg.model.name} ---")
    print(f"Melhor trial: #{study.best_trial.number}")
    print(f"  Valor (avg_val_loss): {study.best_trial.value:.6f}")
    print("  Parâmetros:")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")

    return study.best_trial.params


def _flatten_dict(d, parent_key='', sep='.'):
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def run_final_model_training(cfg: DictConfig, dataset_path: str, best_params: Dict[str, Any], parent_run_id: str) -> \
        Dict[str, float]:
    # O ID do run final agora é o mesmo do "Parent Run" para centralizar todos os logs.
    final_run_id = parent_run_id

    pl.seed_everything(cfg.seed)
    torch.set_float32_matmul_precision('medium')

    # Atualiza a configuração com os melhores hiperparâmetros encontrados pelo Optuna.
    final_cfg = cfg.copy()
    for key, value in best_params.items():
        OmegaConf.update(final_cfg, f"model.{key}", value)

    # Loga os parâmetros do modelo no "Parent Run" ativo.
    model_params_flat = _flatten_dict(OmegaConf.to_container(final_cfg.model, resolve=True))
    # mlflow.log_params(model_params_flat)
    with mlflow.start_run(run_id=parent_run_id):
        mlflow.log_params(model_params_flat)

    # Preparação dos dados de treino, validação e teste.
    df_full = pd.read_csv(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())
    n_test_dates = int(len(unique_dates) * 0.15)
    test_dates = unique_dates[-n_test_dates:]
    df_test = df_full[df_full["Data e Hora"].isin(test_dates)]
    df_train_val = df_full[~df_full["Data e Hora"].isin(test_dates)]

    splits = processing.create_walk_forward_splits(
        df_train_val, final_cfg.training.n_splits_validation, 0.15, 0.5
    )

    # Determinação das dimensões e hiperparâmetros do modelo.
    model_class, dataset_class = MODEL_CLASSES[final_cfg.model.name]
    numeric_cols = [c for c in df_full.columns if c not in ["Data e Hora", "Estacao"]]
    num_stations = df_full["Estacao"].nunique()
    decoder_input_dim = 1 + (len(numeric_cols) - 1) + num_stations
    model_hparams = {
        "input_dim": len(numeric_cols) + num_stations,
        "encoder_input_dim": len(numeric_cols) + num_stations,
        "decoder_input_dim": decoder_input_dim,
        "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": (len(numeric_cols) - 1) + num_stations,
        "out_seq_len": final_cfg.experiment.out_seq_len,
        "target_idx_in_numeric": numeric_cols.index(final_cfg.data_source.target_col),
        **final_cfg.model
    }
    model = model_class(**model_hparams)

    # Configuração dos callbacks do PyTorch Lightning.
    progress_bar_callback = RichProgressBar()
    checkpoint_callback = ModelCheckpoint(monitor="val/loss", mode="min", save_top_k=1, filename="best_model")
    early_stop_callback = EarlyStopping(monitor="val/loss", patience=final_cfg.training.patience_final, mode="min")

    # Configura o MLFlowLogger para logar diretamente no "Parent Run" existente.
    mlf_logger = MLFlowLogger(
        experiment_name=final_cfg.mlflow.experiment_name,
        run_id=final_run_id  # AQUI ESTÁ A MUDANÇA CRUCIAL
    )

    trainer = pl.Trainer(
        max_epochs=final_cfg.training.max_epochs_final,
        logger=mlf_logger,
        callbacks=[checkpoint_callback, early_stop_callback, progress_bar_callback],
        accelerator="auto"
    )

    # Loop de treinamento Walk-Forward.
    for i, (train_dates, val_dates) in enumerate(splits):
        print(f"--- Treinando no Split Final {i + 1}/{len(splits)} ---")
        df_train_split = df_train_val[df_train_val["Data e Hora"].isin(train_dates)]
        df_val_split = df_train_val[df_train_val["Data e Hora"].isin(val_dates)]
        ds_train = dataset_class(df_train_split, final_cfg.experiment.in_seq_len, final_cfg.experiment.out_seq_len,
                                 final_cfg.data_source.target_col)
        ds_val = dataset_class(df_val_split, final_cfg.experiment.in_seq_len, final_cfg.experiment.out_seq_len,
                               final_cfg.data_source.target_col)
        dl_train = DataLoader(ds_train, batch_size=final_cfg.training.batch_size_train, shuffle=True,
                              num_workers=final_cfg.training.num_workers,
                              persistent_workers=True if final_cfg.training.num_workers > 0 else False)
        dl_val = DataLoader(ds_val, batch_size=final_cfg.training.batch_size_val, shuffle=False,
                            num_workers=final_cfg.training.num_workers,
                            persistent_workers=True if final_cfg.training.num_workers > 0 else False)

        ckpt_path = "last" if i > 0 else None
        trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val, ckpt_path=ckpt_path)

        if trainer.should_stop:
            print("Early stopping acionado. Movendo para o próximo split ou para o teste.")
            trainer.should_stop = False

    # Execução do teste final.
    print("--- Executando Teste Final ---")
    ds_test = dataset_class(df_test, final_cfg.experiment.in_seq_len, final_cfg.experiment.out_seq_len,
                            final_cfg.data_source.target_col, return_dates=True)
    dl_test = DataLoader(ds_test, batch_size=final_cfg.training.batch_size_test,
                         num_workers=final_cfg.training.num_workers,
                         persistent_workers=True if final_cfg.training.num_workers > 0 else False,
                         collate_fn=datasets.test_collate_fn)

    trainer.test(model, dataloaders=dl_test, ckpt_path="best")

    # Log do modelo e gerenciamento de aliases no MLflow.
    best_model_path = checkpoint_callback.best_model_path
    if best_model_path and os.path.exists(best_model_path):
        best_model = model_class.load_from_checkpoint(best_model_path)
        input_example = None
        signature = None
        try:
            input_example_batch = next(iter(dl_test))
            if model_class in [seq2seq_basic.Seq2SeqLightningModule,
                               seq2seq_attention.Seq2SeqAttnScheduledLightningModule]:
                input_example = input_example_batch["encoder_input"][0:1]
            else:
                input_example = input_example_batch["input"][0:1]

            with torch.no_grad():
                device = next(best_model.parameters()).device
                input_example_on_device = input_example.to(device)
                output_example = best_model(input_example_on_device)
            signature = mlflow.models.infer_signature(input_example.cpu().numpy(), output_example.cpu().numpy())
        except StopIteration:
            print("AVISO: Dataloader de teste vazio, não foi possível gerar input_example para o modelo.")
        except Exception as e:
            print(f"AVISO: Falha ao inferir a assinatura do modelo. Erro: {e}")

        model_info = mlflow.pytorch.log_model(
            pytorch_model=best_model,
            artifact_path="model_artifact",
            registered_model_name=final_cfg.model.name,
            signature=signature,
            input_example=input_example.cpu().numpy() if input_example is not None else None
        )
        print(f"Modelo registrado: {model_info.model_uri}")
        test_mae = trainer.callback_metrics.get('test/overall_mae', torch.tensor(9999.0)).item()
        _manage_model_aliases(final_cfg.model.name, str(model_info.registered_model_version), test_mae)
    else:
        print("AVISO: Melhor checkpoint não encontrado. O modelo não será logado ou registrado.")

    # Retorna as métricas de teste para o fluxo principal.
    test_metrics = {k: v.item() for k, v in trainer.callback_metrics.items() if k.startswith("test/")}
    return test_metrics

def _manage_model_aliases(model_name: str, new_version: str, test_mae: float):
    client = MlflowClient()
    client.set_model_version_tag(
        name=model_name,
        version=new_version,
        key="test_mae",
        value=f"{test_mae:.4f}"
    )
    print(f"Versão {new_version} tagueada com test_mae: {test_mae:.4f}")

    try:
        current_champion = client.get_model_version_by_alias(name=model_name, alias="champion")
        current_champion_mae = float(current_champion.tags.get("test_mae", "9999.0"))
        print(f"Campeão atual: Versão {current_champion.version} com MAE de {current_champion_mae:.4f}")

        if test_mae < current_champion_mae:
            print(f"Novo modelo (MAE: {test_mae:.4f}) é melhor. Promovendo para 'champion'.")
            client.set_registered_model_alias(name=model_name, alias="challenger", version=current_champion.version)
            client.set_registered_model_alias(name=model_name, alias="champion", version=new_version)
        else:
            print("Novo modelo não superou o campeão. Será marcado como 'challenger'.")
            client.set_registered_model_alias(name=model_name, alias="challenger", version=new_version)
    except MlflowException as e:
        if "RESOURCE_DOES_NOT_EXIST" in str(e) or "alias champion not found" in str(e).lower():
            print("Nenhum 'champion' encontrado. Promovendo o novo modelo como o primeiro campeão.")
            client.set_registered_model_alias(name=model_name, alias="champion", version=new_version)
        else:
            raise e