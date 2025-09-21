# Arquivo Refatorado: src/models/seq2seq_basic.py

import torch
import torch.nn as nn
from .base import BaseLightningModule
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

    def forward(self, x):
        x_norm = self.layernorm(x)
        _, (hidden, cell) = self.lstm(x_norm)
        return hidden, cell


class Decoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc_out = nn.Linear(hidden_dim, 2)

    def forward(self, x_step, hidden, cell):
        x_step_norm = self.layernorm(x_step)
        output, (hidden, cell) = self.lstm(x_step_norm, (hidden, cell))
        params = self.fc_out(output.squeeze(1))
        mean = F.softplus(params[:, 0])
        logvar = params[:, 1]
        return mean, logvar, hidden, cell


class Seq2SeqBasic(nn.Module):
    def __init__(self, encoder, decoder, out_seq_len):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.out_seq_len = out_seq_len
        # Teacher forcing é um comportamento de treinamento, não de inferência.
        # Será controlado pelo LightningModule.

    def forward(self, encoder_input, decoder_input, target_normalized=None, teacher_forcing=False):
        hidden, cell = self.encoder(encoder_input)

        means_norm = []
        logvars_norm = []

        current_step_input = decoder_input[:, 0, :].unsqueeze(1)

        for t in range(self.out_seq_len):
            mean_t, logvar_t, hidden, cell = self.decoder(current_step_input, hidden, cell)
            means_norm.append(mean_t)
            logvars_norm.append(logvar_t)

            if t < self.out_seq_len - 1:
                if teacher_forcing and target_normalized is not None:
                    next_target = target_normalized[:, t].unsqueeze(1)
                else:
                    next_target = mean_t.detach().unsqueeze(1)

                next_exog = decoder_input[:, t + 1, 1:]
                current_step_input = torch.cat([next_target, next_exog], dim=1).unsqueeze(1)

        means_norm = torch.stack(means_norm, dim=1)
        stds_norm = torch.sqrt(torch.exp(torch.stack(logvars_norm, dim=1)))
        return means_norm, stds_norm


class Seq2SeqLightningModule(BaseLightningModule):
    def __init__(self, encoder_input_dim, decoder_input_dim, hidden_dim, num_layers, dropout, lr, out_seq_len,
                 **kwargs):
        super().__init__()
        self.save_hyperparameters()

        encoder = Encoder(
            input_dim=encoder_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
        decoder = Decoder(
            input_dim=decoder_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
        self.model = Seq2SeqBasic(encoder, decoder, out_seq_len)

    def forward(self, batch):
        """
        Método forward para inferência direta, compatível com MLflow.
        Recebe um dicionário (batch) e retorna apenas as médias da predição.
        """
        self.eval()
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]
        with torch.no_grad():
            means_norm, _ = self.model(encoder_input, decoder_input, teacher_forcing=False)
        return means_norm

    def predict_step(self, batch):
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]
        target_normalized = batch["target_normalized"] if self.training else None

        teacher_forcing = self.training  # Ativa teacher forcing apenas durante o treino
        means_norm, stds_norm = self.model(encoder_input, decoder_input, target_normalized, teacher_forcing)

        return means_norm, stds_norm