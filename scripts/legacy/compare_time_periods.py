
import os
import torch
import lightning.pytorch as pl
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, BatchSampler, SequentialSampler, RandomSampler
from src.models.seq2seq_attention import Seq2SeqAttnScheduledLightningModule
from src.data.processing import prepare_features, compute_station_stats
from src.data.datasets import FastTensorDataset

# Configurações fixas
STATION = "Cascata"
DATA_PATH = "data/dataset_imputado_final_desde_2016.csv"
TARGET_COL = "PM2.5"
SEQ_LEN_IN = 24
SEQ_LEN_OUT = 24
BATCH_SIZE = 128
EPOCHS = 10
SEED = 42

pl.seed_everything(SEED)

def get_data_for_period(end_train_date, val_start_date, val_end_date):
    df_wide = pd.read_csv(DATA_PATH, index_col=0)
    df_wide.index = pd.to_datetime(df_wide.index)
    df_wide.index.name = "Data e Hora"
    df_wide = df_wide.reset_index()
    
    all_cols = [c for c in df_wide.columns if "_" in c]
    base_features = sorted(list(set([c.split("_")[0] for c in all_cols])))
    
    df = pd.wide_to_long(df_wide, stubnames=base_features, i="Data e Hora", j="Estacao", sep="_", suffix="\\w+").reset_index()
    df = df[df['Estacao'] == STATION].copy()
    
    feature_cols = [c for c in ['PM2.5', 'Temperatura', 'Umidade Relativa', 'Velocidade do Vento'] if c in df.columns]
    
    df_processed = prepare_features(
        df=df, target_col=TARGET_COL, feature_cols=feature_cols,
        use_time_features=False, fourier_order=0, log_target=True, use_missingness_features=False
    )
    
    numeric_cols = [c for c in df_processed.columns if c not in ['Data e Hora', 'Estacao']]
    station_stats = compute_station_stats(df_processed, numeric_cols)
    
    df_train = df_processed[df_processed['Data e Hora'] <= pd.to_datetime(end_train_date)]
    df_val = df_processed[(df_processed['Data e Hora'] >= pd.to_datetime(val_start_date)) & 
                          (df_processed['Data e Hora'] <= pd.to_datetime(val_end_date))]
    
    train_ds = FastTensorDataset(df_train, SEQ_LEN_IN, SEQ_LEN_OUT, TARGET_COL, station_stats, model_type="seq2seq", device="cpu")
    val_ds = FastTensorDataset(df_val, SEQ_LEN_IN, SEQ_LEN_OUT, TARGET_COL, station_stats, model_type="seq2seq", device="cpu")
    
    def identity_collate(batch): return batch[0] if isinstance(batch, list) else batch
    
    train_loader = DataLoader(train_ds, batch_sampler=BatchSampler(RandomSampler(train_ds), batch_size=BATCH_SIZE, drop_last=True), collate_fn=identity_collate)
    val_loader = DataLoader(val_ds, batch_sampler=BatchSampler(SequentialSampler(val_ds), batch_size=BATCH_SIZE, drop_last=False), collate_fn=identity_collate)
    
    return train_loader, val_loader, numeric_cols

def train_model(train_loader, val_loader, numeric_cols, name):
    print(f"\n>>> Iniciando Treinamento: {name}")
    sample_batch = next(iter(train_loader))
    enc_in_dim = sample_batch['encoder_input'].shape[2]
    dec_exog_dim = sample_batch['decoder_input'].shape[2] - 1
    
    model = Seq2SeqAttnScheduledLightningModule(
        encoder_input_dim=enc_in_dim, decoder_input_dim_target_only=1, decoder_exog_dim=dec_exog_dim,
        hidden_dim_encoder=61, hidden_dim_decoder=37, num_layers=2, out_seq_len=SEQ_LEN_OUT,
        lr=0.0032, dropout=0.2, residual_learning=True, log_target=True,
        scheduled_sampling_params={"enabled": False}, loss_config={"type": "mse"}
    )
    
    trainer = pl.Trainer(max_epochs=EPOCHS, logger=False, enable_checkpointing=False, enable_progress_bar=True, accelerator="auto", devices=1)
    trainer.fit(model, train_loader, val_loader)
    
    metrics = trainer.callback_metrics
    val_loss = metrics.get("val/loss", torch.tensor(float('nan'))).item()
    val_mae = metrics.get("val/mae", torch.tensor(float('nan'))).item()
    
    return val_loss, val_mae

if __name__ == "__main__":
    results = []
    
    # Períodos de teste
    periods = [
        ("2019-12-31", "2020-01-01", "2020-12-31", "Limpo (Até 2019)"),
        ("2020-12-31", "2021-01-01", "2021-12-31", "Original (Até 2020)"),
        ("2021-12-31", "2022-05-01", "2022-12-31", "Longo (Inclui Falha 2022)")
    ]
    
    for end_train, v_start, v_end, label in periods:
        try:
            t_loader, v_loader, n_cols = get_data_for_period(end_train, v_start, v_end)
            loss, mae = train_model(t_loader, v_loader, n_cols, label)
            results.append({"Cenário": label, "Val Loss": loss, "Val MAE": mae})
        except Exception as e:
            print(f"Erro no cenário {label}: {e}")

    print("\n" + "="*50)
    print("COMPARATIVO DE PERÍODOS TEMPORAIS")
    print(f"{'Cenário':<25} | {'Val Loss':<10} | {'Val MAE':<10}")
    print("-" * 50)
    for r in results:
        print(f"{r['Cenário']:<25} | {r['Val Loss']:<10.4f} | {r['Val MAE']:<10.4f}")
    print("="*50)
