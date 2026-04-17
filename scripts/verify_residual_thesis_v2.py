
import os
import torch
import torch.nn as nn
import lightning.pytorch as pl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

# Imports reais do projeto
from src.models.seq2seq_attention import Seq2SeqAttnScheduledLightningModule
from src.data.processing import prepare_features, compute_station_stats
from src.data.datasets import FastTensorDataset

# Configurações do experimento comparativo
STATION = "Cascata"
DATA_PATH = "data/dataset_imputado_final_desde_2016.csv"
TARGET_COL = "PM2.5"
SEQ_LEN_IN = 24
SEQ_LEN_OUT = 24
BATCH_SIZE = 128
EPOCHS = 15
SEED = 42

pl.seed_everything(SEED)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def prepare_real_data():
    print(f"Lendo dataset real (Wide): {DATA_PATH}")
    df_wide = pd.read_csv(DATA_PATH, index_col=0)
    df_wide.index = pd.to_datetime(df_wide.index)
    df_wide.index.name = "Data e Hora"
    df_wide = df_wide.reset_index()
    
    # Converter de Wide para Long (Ex: PM2.5_Cascata -> PM2.5 na Estacao Cascata)
    # Pegar os nomes base das colunas (ex: PM2.5) a partir do formato "Feature_Station"
    all_cols = [c for c in df_wide.columns if "_" in c]
    base_features = sorted(list(set([c.split("_")[0] for c in all_cols])))
    
    print(f"Features base encontradas: {base_features}")
    
    # Faz o melt para o formato Long que o projeto usa
    df = pd.wide_to_long(
        df_wide,
        stubnames=base_features,
        i="Data e Hora",
        j="Estacao",
        sep="_",
        suffix="\\w+"
    ).reset_index()
    
    # Filtrar apenas a estação desejada
    df = df[df['Estacao'] == STATION].copy()
    
    # Configuração de features (baseado em fs_base_meteo.yaml)
    # Note: Algumas colunas podem não estar no dataset imputado
    feature_cols = [c for c in ['PM2.5', 'Temperatura', 'Precipitação', 'Umidade Relativa', 
                               'Velocidade do Vento', 'Direção do Vento', 'Pressão Atmosférica'] if c in df.columns]
    
    print(f"Usando features: {feature_cols}")
    print("Aplicando prepare_features (Fourier, Log, Lags)...")
    
    df_processed = prepare_features(
        df=df,
        target_col=TARGET_COL,
        feature_cols=feature_cols,
        use_time_features=False,
        fourier_order=0,
        log_target=True,
        use_missingness_features=False # Já está imputado
    )
    
    # Estatísticas por estação para o FastTensorDataset
    numeric_cols = [c for c in df_processed.columns if c not in ['Data e Hora', 'Estacao']]
    station_stats = compute_station_stats(df_processed, numeric_cols)
    
    # Split temporal
    split_idx = int(len(df_processed) * 0.8)
    df_train = df_processed.iloc[:split_idx]
    df_val = df_processed.iloc[split_idx:]
    
    # Instanciar o Dataset REAL do projeto
    train_ds = FastTensorDataset(
        df=df_train,
        in_seq_len=SEQ_LEN_IN,
        out_seq_len=SEQ_LEN_OUT,
        target_col=TARGET_COL,
        station_stats=station_stats,
        model_type="seq2seq",
        device="cpu" # Mantendo em CPU para evitar issues de memória no script, Lightning move depois
    )
    
    val_ds = FastTensorDataset(
        df=df_val,
        in_seq_len=SEQ_LEN_IN,
        out_seq_len=SEQ_LEN_OUT,
        target_col=TARGET_COL,
        station_stats=station_stats,
        model_type="seq2seq",
        device="cpu"
    )
    
    return train_ds, val_ds, numeric_cols

def run_comparison():
    train_ds, val_ds, numeric_cols = prepare_real_data()
    
    # O FastTensorDataset do projeto é otimizado para retornar batches inteiros.
    # Usamos um BatchSampler para passar a lista de índices para o __getitem__.
    from torch.utils.data import BatchSampler, SequentialSampler, RandomSampler
    
    train_sampler = BatchSampler(RandomSampler(train_ds), batch_size=BATCH_SIZE, drop_last=True)
    val_sampler = BatchSampler(SequentialSampler(val_ds), batch_size=BATCH_SIZE, drop_last=False)
    
    # batch_size=None indica que o dataset já retorna o batch (via BatchSampler)
    # A collate_fn deve apenas retornar o batch, pois o FastTensorDataset já o monta.
    def identity_collate(batch):
        return batch[0] if isinstance(batch, list) and len(batch) == 1 else batch
    
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=identity_collate)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=identity_collate)
    
    # Pegar dimensões reais
    sample_batch = train_ds.get_batch(torch.arange(BATCH_SIZE))
    enc_in_dim = sample_batch['encoder_input'].shape[2] # [batch, seq, features]
    dec_exog_dim = sample_batch['decoder_input'].shape[2] - 1
    
    common_params = {
        "encoder_input_dim": enc_in_dim,
        "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": dec_exog_dim,
        "out_seq_len": SEQ_LEN_OUT,
        "lr": 0.0032, # LR do SOTA
        "dropout": 0.2,
        "scheduled_sampling_params": {"enabled": False},
        "loss_config": {"type": "mse"}, # MSE puro para ver o colapso mais fácil
        "numeric_cols": numeric_cols,
        "target_idx_in_numeric": numeric_cols.index(TARGET_COL),
        "log_target": True
    }

    # 1. ABSOLUTE BIG MODEL (Collapse candidate)
    print("\n--- Treinando Modelo ABSOLUTO (GRANDE) ---")
    model_abs = Seq2SeqAttnScheduledLightningModule(
        hidden_dim_encoder=256,
        hidden_dim_decoder=256,
        num_layers=4,
        residual_learning=False,
        **common_params
    )
    print(f"Parâmetros: {count_parameters(model_abs):,}")
    
    # 2. RESIDUAL SMALL MODEL (Modern Residual)
    print("\n--- Treinando Modelo RESIDUAL (PEQUENO) ---")
    model_res = Seq2SeqAttnScheduledLightningModule(
        hidden_dim_encoder=61,
        hidden_dim_decoder=37,
        num_layers=2,
        residual_learning=True,
        **common_params
    )
    print(f"Parâmetros: {count_parameters(model_res):,}")

    # Treinamento
    trainer_abs = pl.Trainer(max_epochs=EPOCHS, logger=False, enable_checkpointing=False, 
                             enable_progress_bar=True, accelerator="auto", devices=1)
    trainer_abs.fit(model_abs, train_loader)
    
    trainer_res = pl.Trainer(max_epochs=EPOCHS, logger=False, enable_checkpointing=False, 
                             enable_progress_bar=True, accelerator="auto", devices=1)
    trainer_res.fit(model_res, train_loader)

    # AVALIAÇÃO FINAL
    model_abs.eval()
    model_res.eval()
    
    batch = next(iter(val_loader))
    with torch.no_grad():
        preds_abs, _ = model_abs.predict_step(batch)
        preds_res, _ = model_res.predict_step(batch)
    
    y_true = batch['target_normalized']
    
    # Calcular STD das previsões (Métrica de variabilidade/achatamento)
    std_true = y_true.std().item()
    std_abs = preds_abs.std().item()
    std_res = preds_res.std().item()
    
    print("\n" + "="*50)
    print("RESULTADOS DA COMPARAÇÃO (Espaço Log-Normalizado)")
    print(f"{'Modelo':<20} | {'Variabilidade (STD)':<20} | {'Status'}")
    print("-" * 60)
    print(f"{'Real (Dataset)':<20} | {std_true:<20.4f} | Referência")
    
    status_abs = "ACHATADO (Médio)" if std_abs < std_true * 0.4 else "DINÂMICO"
    print(f"{'Absolute Big':<20} | {std_abs:<20.4f} | {status_abs}")
    
    status_res = "ACHATADO (Médio)" if std_res < std_true * 0.4 else "DINÂMICO"
    print(f"{'Modern Residual':<20} | {std_res:<20.4f} | {status_res}")
    print("="*50)

    # Gráfico
    plt.figure(figsize=(12, 6))
    idx = 0 # Primeira amostra do batch
    plt.plot(y_true[idx].cpu(), 'k--', label="Real", alpha=0.5)
    plt.plot(preds_abs[idx].cpu(), 'r', label=f"Absolute Big (~{count_parameters(model_abs)//1000}k)")
    plt.plot(preds_res[idx].cpu(), 'g', label=f"Modern Residual (~{count_parameters(model_res)//1000}k)")
    plt.title(f"TCC Proof: Modern Residual vs Absolute Big (Station: {STATION})")
    plt.ylabel("PM2.5 (Log-Normalized)")
    plt.legend()
    plt.savefig("analysis/tcc_residual_proof_v2.png")
    print("\nVisualização salva em: analysis/tcc_residual_proof_v2.png")

if __name__ == "__main__":
    run_comparison()
