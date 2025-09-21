# Arquivo Refatorado: src/models/lstm_direct.py

import torch
import torch.nn as nn
from .base import BaseLightningModule
import torch.nn.functional as F


class DirectLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_seq_len, num_layers=1, dropout=0.1):
        super().__init__()
        self.output_seq_len = output_seq_len
        self.layernorm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.output_layer = nn.Linear(hidden_dim, output_seq_len * 2)

    def forward(self, x):
        x_norm = self.layernorm(x)
        lstm_out, _ = self.lstm(x_norm)
        last_time_step_out = lstm_out[:, -1, :]
        output = self.output_layer(last_time_step_out)
        output = output.view(-1, self.output_seq_len, 2)
        means = F.softplus(output[:, :, 0])
        stds = torch.sqrt(torch.exp(output[:, :, 1]))  # Retornar stds para consistência
        return means, stds


class DirectLSTMLightningModule(BaseLightningModule):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, lr, out_seq_len, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.model = DirectLSTM(
            input_dim=self.hparams.input_dim,
            hidden_dim=self.hparams.hidden_dim,
            output_seq_len=self.hparams.out_seq_len,
            num_layers=self.hparams.num_layers,
            dropout=self.hparams.dropout
        )

    # ALTERAÇÃO: Adicionar o método forward
    def forward(self, x):
        """
        Método forward para inferência direta, compatível com MLflow.
        Recebe um tensor de input e retorna apenas as médias da predição.
        """
        # Garante que o modelo esteja em modo de avaliação
        self.eval()
        with torch.no_grad():
            means_norm, _ = self.model(x)
        return means_norm

    def predict_step(self, batch):
        x = batch["input"]
        means_norm, stds_norm = self.model(x)
        return means_norm, stds_norm