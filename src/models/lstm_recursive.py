# Arquivo Refatorado: src/models/lstm_recursive.py

import torch
import torch.nn as nn
from .base import BaseLightningModule
import torch.nn.functional as F


class RecursiveLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.output_layer = nn.Linear(hidden_dim, 2)

    def forward(self, x, hidden_cell=None):
        x_norm = self.layernorm(x)
        lstm_out, (hidden, cell) = self.lstm(x_norm, hidden_cell)
        last_time_step_out = lstm_out[:, -1, :]
        output = self.output_layer(last_time_step_out)
        mean = F.softplus(output[:, 0])
        logvar = output[:, 1]
        return mean, logvar, (hidden, cell)


class RecursiveLSTMLightningModule(BaseLightningModule):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, lr, out_seq_len, target_idx_in_numeric, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.model = RecursiveLSTM(
            input_dim=self.hparams.input_dim,
            hidden_dim=self.hparams.hidden_dim,
            num_layers=self.hparams.num_layers,
            dropout=self.hparams.dropout
        )

    # ALTERAÇÃO: Adicionar o método forward
    def forward(self, x):
        """
        Método forward para inferência direta, compatível com MLflow.
        Recebe um tensor de input e retorna as médias da predição.
        """
        self.eval()
        with torch.no_grad():
            means_norm, _ = self.predict_step({"input": x})
        return means_norm

    def predict_step(self, batch):
        x_initial_input = batch["input"]
        current_input_window = x_initial_input.clone()
        hidden_cell_state = None
        predictions_norm = []
        logvars_norm = []

        for t in range(self.hparams.out_seq_len):
            mean_norm_t, logvar_norm_t, hidden_cell_state = self.model(
                current_input_window, hidden_cell_state
            )
            predictions_norm.append(mean_norm_t)
            logvars_norm.append(logvar_norm_t)

            if t < self.hparams.out_seq_len - 1:
                next_input_features = current_input_window[:, 1:, :]
                new_last_step = current_input_window[:, -1:, :].clone()
                new_last_step[:, 0, self.hparams.target_idx_in_numeric] = mean_norm_t.detach()
                current_input_window = torch.cat([next_input_features, new_last_step], dim=1)

        means_norm = torch.stack(predictions_norm, dim=1)
        stds_norm = torch.sqrt(torch.exp(torch.stack(logvars_norm, dim=1)))
        return means_norm, stds_norm