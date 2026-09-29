
import os
import torch
import torch.nn as nn
import lightning.pytorch as pl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset
from src.models.seq2seq_attention import Seq2SeqAttnScheduledLightningModule
from omegaconf import DictConfig

# Configurações para o teste
STATION = "Cascata"
DATA_PATH = "data/ibirite/estacoes/cascata_consolidado.csv"
SEQ_LEN_IN = 24
SEQ_LEN_OUT = 24
BATCH_SIZE = 64
EPOCHS = 20
SEED = 42

pl.seed_everything(SEED)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class SimpleTSDataset(Dataset):
    def __init__(self, x_enc, x_dec, y):
        self.x_enc = torch.tensor(x_enc, dtype=torch.float32)
        self.x_dec = torch.tensor(x_dec, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return {
            "encoder_input": self.x_enc[idx],
            "decoder_input": self.x_dec[idx],
            "target_normalized": self.y[idx],
            "target_missing_mask": torch.zeros_like(self.y[idx]),
            "mean_target": torch.tensor(0.0),
            "std_target": torch.tensor(1.0)
        }

def prepare_data():
    print("Carregando e processando dados...")
    df = pd.read_csv(DATA_PATH, usecols=['Data e Hora', 'PM2.5'])
    df['Data e Hora'] = pd.to_datetime(df['Data e Hora'])
    df = df.sort_values('Data e Hora')
    
    # Remover NaNs apenas de PM2.5
    df = df.dropna(subset=['PM2.5'])
    
    if len(df) < 500:
        raise ValueError(f"Poucos dados em {DATA_PATH} ({len(df)} linhas).")
            
    print(f"Usando {len(df)} pontos de dados.")
    
    target = df['PM2.5'].values
    # Normalização simples (Z-score)
    mean, std = target.mean(), target.std()
    target_norm = (target - mean) / std
    
    # Criar janelas
    x_enc, x_dec, y = [], [], []
    for i in range(len(target_norm) - SEQ_LEN_IN - SEQ_LEN_OUT):
        x_enc.append(target_norm[i:i+SEQ_LEN_IN].reshape(-1, 1))
        # Decoder input: valor anterior + zeros (simplificado para o teste)
        dec_in = target_norm[i+SEQ_LEN_IN-1:i+SEQ_LEN_IN+SEQ_LEN_OUT-1].reshape(-1, 1)
        x_dec.append(dec_in)
        y.append(target_norm[i+SEQ_LEN_IN:i+SEQ_LEN_IN+SEQ_LEN_OUT])
    
    x_enc = np.array(x_enc)
    x_dec = np.array(x_dec)
    y = np.array(y)
    
    # Split
    split = int(len(y) * 0.8)
    train_ds = SimpleTSDataset(x_enc[:split], x_dec[:split], y[:split])
    val_ds = SimpleTSDataset(x_enc[split:], x_dec[split:], y[split:])
    
    return train_ds, val_ds, mean, std

def run_comparison():
    train_ds, val_ds, data_mean, data_std = prepare_data()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    
    common_kwargs = {
        "encoder_input_dim": 1,
        "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": 0,
        "out_seq_len": SEQ_LEN_OUT,
        "lr": 0.001,
        "dropout": 0.2,
        "scheduled_sampling_params": {"enabled": False},
        "loss_config": {"type": "mse"},
        "numeric_cols": ["PM2.5"],
        "target_idx_in_numeric": 0
    }
    
    # 1. ABSOLUTE BIG MODEL
    print("\n--- Treinando Modelo ABSOLUTO (GRANDE) ---")
    model_abs = Seq2SeqAttnScheduledLightningModule(
        hidden_dim_encoder=256,
        hidden_dim_decoder=256,
        num_layers=4,
        residual_learning=False,
        **common_kwargs
    )
    print(f"Parâmetros: {count_parameters(model_abs):,}")
    
    trainer_abs = pl.Trainer(max_epochs=EPOCHS, enable_checkpointing=False, logger=False, enable_progress_bar=True)
    trainer_abs.fit(model_abs, train_loader)
    
    # 2. RESIDUAL SMALL MODEL
    print("\n--- Treinando Modelo RESIDUAL (PEQUENO) ---")
    model_res = Seq2SeqAttnScheduledLightningModule(
        hidden_dim_encoder=61,
        hidden_dim_decoder=37,
        num_layers=2,
        residual_learning=True,
        **common_kwargs
    )
    print(f"Parâmetros: {count_parameters(model_res):,}")
    
    trainer_res = pl.Trainer(max_epochs=EPOCHS, enable_checkpointing=False, logger=False, enable_progress_bar=True)
    trainer_res.fit(model_res, train_loader)
    
    # AVALIAÇÃO
    print("\nGerando visualizações e métricas...")
    model_abs.eval()
    model_res.eval()
    
    sample = next(iter(val_loader))
    with torch.no_grad():
        pred_abs = model_abs.predict_step(sample)[0]
        pred_res = model_res.predict_step(sample)[0]
    
    y_true = sample["target_normalized"]
    
    # Plot de uma amostra
    idx = 0
    plt.figure(figsize=(12, 6))
    plt.plot(y_true[idx].cpu(), 'k--', label="Real (Ground Truth)", alpha=0.8)
    plt.plot(pred_abs[idx].cpu(), 'r', label=f"Absolute Big (~{count_parameters(model_abs)//1000}k params)")
    plt.plot(pred_res[idx].cpu(), 'g', label=f"Residual Small (~{count_parameters(model_res)//1000}k params)")
    plt.title("Comparação: Modelo Absoluto vs Residual (Aprendizado de Delta)")
    plt.legend()
    plt.savefig("analysis/residual_vs_absolute_proof.png")
    print("Gráfico salvo em: analysis/residual_vs_absolute_proof.png")
    
    # Cálculo de métrica de "achatamento" (STD)
    std_true = y_true.std().item()
    std_abs = pred_abs.std().item()
    std_res = pred_res.std().item()
    
    print(f"\nRESULTADOS (Escala Normalizada):")
    print(f"{'Modelo':<20} | {'Params':<10} | {'Pred STD (Variabilidade)':<20} | {'Status'}")
    print("-" * 70)
    print(f"{'Real':<20} | {'-':<10} | {std_true:<20.4f} | {'Referência'}")
    
    status_abs = "ACHATADO (Baixa variância)" if std_abs < std_true * 0.3 else "OK"
    print(f"{'Absolute Big':<20} | {count_parameters(model_abs)//1000:<9}k | {std_abs:<20.4f} | {status_abs}")
    
    status_res = "ACHATADO (Baixa variância)" if std_res < std_true * 0.3 else "OK"
    print(f"{'Residual Small':<20} | {count_parameters(model_res)//1000:<9}k | {std_res:<20.4f} | {status_res}")

    if std_res > std_abs * 1.5 and count_parameters(model_res) < count_parameters(model_abs) * 0.2:
        print("\nCONCLUSÃO: A tese é VERDADEIRA. O modelo residual capturou melhor a dinâmica com muito menos parâmetros.")
    else:
        print("\nCONCLUSÃO: Os resultados são inconclusivos ou a tese não se sustentou neste subconjunto.")

if __name__ == "__main__":
    run_comparison()
