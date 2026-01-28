import sys
import os
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from argparse import Namespace

# Adicionar P-sLSTM ao path para importar o modelo
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
p_slstm_path = os.path.join(root_dir, "P-sLSTM")
if p_slstm_path not in sys.path:
    sys.path.append(p_slstm_path)

try:
    from models.Autoformer import Model as AutoformerModel
except ImportError:
    # Fallback se a estrutura de pastas for diferente no runtime
    try:
        from P_sLSTM.models.Autoformer import Model as AutoformerModel
    except ImportError:
        print("Warning: Could not import Autoformer model. Ensure P-sLSTM is in python path.")
        AutoformerModel = None

from src.models.base import BaseLightningModule

class AutoformerConfig:
    def __init__(self, **kwargs):
        self.seq_len = kwargs.get("seq_len", 96)
        self.label_len = kwargs.get("label_len", 48)
        self.pred_len = kwargs.get("pred_len", 24)
        self.output_attention = kwargs.get("output_attention", False)
        self.moving_avg = kwargs.get("moving_avg", 25)
        self.enc_in = kwargs.get("enc_in", 7)
        self.dec_in = kwargs.get("dec_in", 7)
        self.d_model = kwargs.get("d_model", 512)
        self.embed = kwargs.get("embed", "timeF")
        self.freq = kwargs.get("freq", "h")
        self.dropout = kwargs.get("dropout", 0.05)
        self.factor = kwargs.get("factor", 1)
        self.n_heads = kwargs.get("n_heads", 8)
        self.d_ff = kwargs.get("d_ff", 2048)
        self.activation = kwargs.get("activation", "gelu")
        self.e_layers = kwargs.get("e_layers", 2)
        self.d_layers = kwargs.get("d_layers", 1)
        self.c_out = kwargs.get("c_out", 7)
        self.embed_type = kwargs.get("embed_type", 0) # 0: fixed, 1: learnable, ...

class AutoformerLightningModule(BaseLightningModule):
    def __init__(
        self,
        seq_len: int,
        out_seq_len: int,
        input_dim: int,
        label_len: int = 48,
        d_model: int = 512,
        n_heads: int = 8,
        e_layers: int = 2,
        d_layers: int = 1,
        d_ff: int = 2048,
        factor: int = 1,
        dropout: float = 0.05,
        moving_avg: int = 25,
        activation: str = "gelu",
        embed: str = "timeF",
        freq: str = "h",
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Configuração para o Autoformer
        self.config = AutoformerConfig(
            seq_len=seq_len,
            label_len=label_len,
            pred_len=out_seq_len,
            enc_in=input_dim,
            dec_in=input_dim,
            c_out=input_dim, # Multivariate prediction (predicts all, selects one)
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            d_layers=d_layers,
            d_ff=d_ff,
            factor=factor,
            dropout=dropout,
            moving_avg=moving_avg,
            activation=activation,
            embed=embed,
            freq=freq,
            embed_type=0 if embed != 'timeF' else 4, # Adjust based on implementation details if needed
            output_attention=False
        )
        
        if AutoformerModel is None:
            raise ImportError("Autoformer Model could not be imported.")
            
        self.model = AutoformerModel(self.config)
        self.target_idx = kwargs.get("target_idx_in_numeric", 0)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        output = self.model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return output

    def predict_step(self, batch):
        # Prepare inputs
        x_enc = batch["encoder_input"] # [B, Seq, Feat]
        
        # Time features
        if "time_features_enc" in batch:
            x_mark_enc = batch["time_features_enc"]
            x_mark_tar = batch["time_features_tar"]
        else:
            # Fallback if no time features (should not happen with config set)
            # Create dummy time features
            B, S, _ = x_enc.shape
            pred_len = self.hparams.out_seq_len
            device = x_enc.device
            x_mark_enc = torch.zeros((B, S, 5), device=device)
            x_mark_tar = torch.zeros((B, pred_len, 5), device=device)

        # Prepare Decoder Input
        # x_dec: [B, label_len + pred_len, Feat]
        # x_mark_dec: [B, label_len + pred_len, 5]
        
        label_len = self.hparams.label_len
        pred_len = self.hparams.out_seq_len
        
        # Slice for label
        x_enc_label = x_enc[:, -label_len:, :]
        x_mark_enc_label = x_mark_enc[:, -label_len:, :]
        
        # Zero pad for prediction part
        x_dec_pred = torch.zeros((x_enc.shape[0], pred_len, x_enc.shape[2]), device=x_enc.device)
        
        x_dec = torch.cat([x_enc_label, x_dec_pred], dim=1)
        x_mark_dec = torch.cat([x_mark_enc_label, x_mark_tar], dim=1)
        
        # Forward
        # Output: [B, pred_len, c_out] (where c_out = input_dim)
        output = self.model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        # Select target channel
        # output is [B, L, D]
        means = output[:, :, self.target_idx] # [B, pred_len]
        
        stds = torch.zeros_like(means) # Placeholder
        
        return means, stds

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)

