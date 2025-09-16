from datetime import datetime
import hydra
import torch
from omegaconf import DictConfig, OmegaConf
import mlflow
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import MLFlowLogger
from torch.utils.data import DataLoader
from data import processing, datasets
from src.models import lstm_recursive, seq2seq_basic
from src.models import seq2seq_attention, lstm_direct
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException
MODEL_CLASSES = {
    "lstm_recursive": (lstm_recursive.RecursiveLSTMLightningModule, datasets.LSTMDataset),
    "lstm_direct": (lstm_direct.DirectLSTMLightningModule, datasets.LSTMDataset),
    "seq2seq_basic": (seq2seq_basic.Seq2SeqLightningModule, datasets.Seq2SeqDataset),
    "seq2seq_attention": (seq2seq_attention.Seq2SeqAttnScheduledLightningModule, datasets.Seq2SeqDataset),
}
@hydra.main(config_path="../configs", config_name="config", version_base=None)
def run_final_training(cfg: DictConfig):
    pl.seed_everything(cfg.seed)
    torch.set_float32_matmul_precision('medium')
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    run_name = f"{cfg.model.name}_Final_Training_{datetime.now().strftime('%Y%m%d_%H%M')}"
    with mlflow.start_run(run_name=run_name, log_system_metrics=True) as run:
        print(f"MLflow Run ID: {run.info.run_id}")
        mlflow.log_params(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
        df_full = processing.load_and_preprocess_data(cfg.data.data_root, cfg.data.imputed_csv_name, cfg.data.use_cols,
                                                      cfg.data.estacoes, cfg.data.start_date)
        if cfg.data.use_lag_24:
            df_full = processing.add_lag_features(df_full, cfg.data.target_col, lags=list(range(1, 25)))
        df_full = processing.add_time_features(df_full, fourier_order=cfg.data.fourier_order)
        df_full = df_full.dropna().reset_index(drop=True)
        unique_dates = sorted(df_full["Data e Hora"].unique())
        n_test_dates = int(len(unique_dates) * 0.15)
        test_dates = unique_dates[-n_test_dates:]
        df_test = df_full[df_full["Data e Hora"].isin(test_dates)]
        df_train_val = df_full[~df_full["Data e Hora"].isin(test_dates)]
        splits = processing.create_walk_forward_splits(df_train_val, cfg.training.n_splits_validation, 0.15, 0.5)
        model_class, dataset_class = MODEL_CLASSES[cfg.model.name]
        numeric_cols = [c for c in df_full.columns if c not in ["Data e Hora", "Estacao"]]
        num_stations = df_full["Estacao"].nunique()
        encoder_input_dim = len(numeric_cols) + num_stations
        decoder_exog_dim = (len(numeric_cols) - 1) + num_stations
        model_hparams = {
            "encoder_input_dim": encoder_input_dim,
            "decoder_input_dim_target_only": 1,
            "decoder_exog_dim": decoder_exog_dim,
            "out_seq_len": cfg.data.out_seq_len,
            **cfg.model
        }
        model = model_class(**model_hparams)
        progress_bar_callback = RichProgressBar()
        checkpoint_callback = ModelCheckpoint(monitor="val/loss", mode="min", save_top_k=1, filename="best_model")
        early_stop_callback = EarlyStopping(monitor="val/loss", patience=cfg.training.patience_final, mode="min")
        mlf_logger = MLFlowLogger(experiment_name=cfg.mlflow.experiment_name, run_id=run.info.run_id)
        trainer = pl.Trainer(
            max_epochs=cfg.training.max_epochs_final,
            logger=mlf_logger,
            callbacks=[checkpoint_callback, early_stop_callback, progress_bar_callback],
            accelerator="auto"
        )
        for i, (train_dates, val_dates) in enumerate(splits):
            print(f"--- Training Split {i + 1}/{len(splits)} ---")
            df_train_split = df_train_val[df_train_val["Data e Hora"].isin(train_dates)]
            df_val_split = df_train_val[df_train_val["Data e Hora"].isin(val_dates)]
            ds_train = dataset_class(df_train_split, cfg.data.in_seq_len, cfg.data.out_seq_len, cfg.data.target_col)
            ds_val = dataset_class(df_val_split, cfg.data.in_seq_len, cfg.data.out_seq_len, cfg.data.target_col)
            dl_train = DataLoader(ds_train, batch_size=cfg.training.batch_size_train, shuffle=True,
                                  num_workers=cfg.training.num_workers,
                                  persistent_workers=True if cfg.training.num_workers > 0 else False)
            dl_val = DataLoader(ds_val, batch_size=cfg.training.batch_size_val, shuffle=False,
                                num_workers=cfg.training.num_workers,
                                persistent_workers=True if cfg.training.num_workers > 0 else False)
            trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)
            if trainer.should_stop:
                print("Early stopping triggered. Moving to next split or testing.")
                trainer.should_stop = False
        print("--- Final Testing ---")
        ds_test = dataset_class(df_test, cfg.data.in_seq_len, cfg.data.out_seq_len, cfg.data.target_col,
                                return_dates=True)
        dl_test = DataLoader(ds_test, batch_size=cfg.training.batch_size_test,
                             num_workers=cfg.training.num_workers,
                             persistent_workers=True if cfg.training.num_workers > 0 else False,
                             collate_fn=datasets.test_collate_fn)
        trainer.test(model, dataloaders=dl_test, ckpt_path="best")
        print("--- Registering Model in MLflow Registry ---")
        best_model_path = checkpoint_callback.best_model_path
        print(f"Best model saved at: {best_model_path}")
        best_model = model_class.load_from_checkpoint(best_model_path)
        input_example = None
        ds_test_sample = dataset_class(df_test, cfg.data.in_seq_len, cfg.data.out_seq_len, cfg.data.target_col)
        if len(ds_test_sample) > 0:
            dl_sample = DataLoader(ds_test_sample, batch_size=1)
            sample_batch = next(iter(dl_sample))
            if cfg.model.name in ["lstm_recursive", "lstm_direct"]:
                input_key = "input"
            else:
                input_key = "encoder_input"
            input_example = sample_batch[input_key].cpu().numpy()
        model_info = mlflow.pytorch.log_model(
            pytorch_model=best_model,
            name="model",
            input_example=input_example,
            registered_model_name=cfg.model.name
        )
        print("--- Managing Model Aliases and Tags ---")
        client = MlflowClient()
        new_version_number = model_info.registered_model_version
        test_mae = trainer.callback_metrics['test/overall_mae'].item()
        client.set_model_version_tag(
            name=cfg.model.name,
            version=new_version_number,
            key="test_mae",
            value=f"{test_mae:.4f}"
        )
        print(f"Tagged version {new_version_number} with test_mae: {test_mae:.4f}")
        try:
            current_champion = client.get_model_version_by_alias(name=cfg.model.name, alias="champion")
            current_champion_mae = float(current_champion.tags.get("test_mae", "9999.0"))
            print(f"Current champion is version {current_champion.version} with MAE: {current_champion_mae:.4f}")
            if test_mae < current_champion_mae:
                print(f"New model (MAE: {test_mae:.4f}) is better than current champion. Promoting...")
                client.set_registered_model_alias(name=cfg.model.name, alias="champion", version=new_version_number)
            else:
                print("New model did not outperform the current champion. Not promoting.")
        except MlflowException as e:
            if "alias champion not found" in str(e):
                print("No 'champion' alias found. Promoting new model to be the first champion.")
                client.set_registered_model_alias(name=cfg.model.name, alias="champion", version=new_version_number)
            else:
                raise e
if __name__ == "__main__":
    run_final_training()