# File: models/seq2seq_attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from .base import BaseLightningModule


# -----------------------------------------------------------------------------
# 1. Helper Class: Teacher Forcing Scheduler
# -----------------------------------------------------------------------------

class TeacherForcingScheduler:
    """
    Calcula a taxa de teacher forcing com base na época atual,
    permitindo um decaimento gradual do uso de dados reais para
    o uso das próprias previsões do modelo durante o treinamento.
    """

    def __init__(self, initial_ratio, min_ratio, decay_type, decay_rate, start_decay_epoch, **kwargs):
        self.initial_ratio = initial_ratio
        self.min_ratio = min_ratio
        self.decay_type = decay_type
        self.decay_rate = decay_rate
        self.start_decay_epoch = start_decay_epoch

    def get_ratio(self, current_epoch: int) -> float:
        """Retorna a taxa de teacher forcing para a época atual."""
        if current_epoch < self.start_decay_epoch:
            return self.initial_ratio

        relative_epoch = current_epoch - self.start_decay_epoch

        if self.decay_type == 'exponential':
            ratio = self.initial_ratio * ((1 - self.decay_rate) ** relative_epoch)
        elif self.decay_type == 'linear':
            ratio = self.initial_ratio - self.decay_rate * relative_epoch
        else:
            raise NotImplementedError(f"Decay type '{self.decay_type}' not implemented.")

        return max(self.min_ratio, ratio)


# -----------------------------------------------------------------------------
# 2. Módulos nn.Module para a Arquitetura
# -----------------------------------------------------------------------------

class Attention(nn.Module):
    """Mecanismo de Atenção Aditiva (Bahdanau-style)."""

    def __init__(self, hidden_dim_encoder: int, hidden_dim_decoder: int):
        super().__init__()
        self.attn_W_h = nn.Linear(hidden_dim_decoder, hidden_dim_decoder, bias=False)
        self.attn_W_s = nn.Linear(hidden_dim_encoder, hidden_dim_decoder, bias=False)
        self.attn_v = nn.Linear(hidden_dim_decoder, 1, bias=False)

    def forward(self, decoder_hidden_state_t: torch.Tensor, encoder_outputs: torch.Tensor) -> torch.Tensor:
        seq_len = encoder_outputs.shape[1]
        decoder_hidden_state_t_expanded = decoder_hidden_state_t.unsqueeze(1).repeat(1, seq_len, 1)

        energy = torch.tanh(self.attn_W_h(decoder_hidden_state_t_expanded) + self.attn_W_s(encoder_outputs))
        attention_scores = self.attn_v(energy).squeeze(2)

        return F.softmax(attention_scores, dim=1)


class EncoderWithAttention(nn.Module):
    """Encoder LSTM que retorna todas as saídas de hidden state."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.layernorm = nn.LayerNorm(input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = self.layernorm(x)
        encoder_outputs, (hidden, cell) = self.lstm(x_norm)
        return encoder_outputs, hidden, cell


class DecoderWithAttention(nn.Module):
    """Decoder LSTM que usa atenção a cada passo de tempo."""

    def __init__(self, input_dim_decoder_step: int, hidden_dim_decoder: int, hidden_dim_encoder: int, num_layers: int,
                 dropout: float):
        super().__init__()
        self.attention = Attention(hidden_dim_encoder, hidden_dim_decoder)

        lstm_input_dim = input_dim_decoder_step + hidden_dim_encoder
        self.lstm = nn.LSTM(
            lstm_input_dim, hidden_dim_decoder, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc_out = nn.Linear(hidden_dim_decoder + hidden_dim_encoder, 2)  # Saída: mean, logvar
        self.layernorm_input = nn.LayerNorm(lstm_input_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x_step_full: torch.Tensor, prev_decoder_hidden: torch.Tensor,
                prev_decoder_cell: torch.Tensor, encoder_outputs: torch.Tensor) -> tuple:
        query_hidden = prev_decoder_hidden[-1]  # Usa o último layer para a query
        attention_weights = self.attention(query_hidden, encoder_outputs)

        context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)

        lstm_input = torch.cat((x_step_full, context_vector), dim=2)
        lstm_input_norm = self.layernorm_input(lstm_input)

        decoder_output, (hidden, cell) = self.lstm(lstm_input_norm, (prev_decoder_hidden, prev_decoder_cell))

        output_fc_input = torch.cat((decoder_output.squeeze(1), context_vector.squeeze(1)), dim=1)
        output_fc_input_dropout = self.dropout_layer(output_fc_input)

        prediction_params = self.fc_out(output_fc_input_dropout)
        mean, logvar = prediction_params[:, 0], prediction_params[:, 1]

        return mean, logvar, hidden, cell, attention_weights


# -----------------------------------------------------------------------------
# 3. Módulo Lightning Principal (Refatorado)
# -----------------------------------------------------------------------------

class Seq2SeqAttnScheduledLightningModule(BaseLightningModule):
    def __init__(self, encoder_input_dim, decoder_input_dim_target_only, decoder_exog_dim,
                 hidden_dim_encoder, hidden_dim_decoder, num_layers, dropout, lr,
                 scheduled_sampling_params, **kwargs):
        super().__init__()
        self.save_hyperparameters()

        self.encoder = EncoderWithAttention(encoder_input_dim, hidden_dim_encoder, num_layers, dropout)

        input_dim_decoder_step = decoder_input_dim_target_only + decoder_exog_dim
        self.decoder = DecoderWithAttention(
            input_dim_decoder_step, hidden_dim_decoder, hidden_dim_encoder, num_layers, dropout
        )

        if hidden_dim_encoder != hidden_dim_decoder:
            self.fc_transform_hidden = nn.Linear(hidden_dim_encoder, hidden_dim_decoder)
            self.fc_transform_cell = nn.Linear(hidden_dim_encoder, hidden_dim_decoder)
        else:
            self.fc_transform_hidden = None

        self.use_scheduled_sampling = scheduled_sampling_params.get('enabled', False)
        if self.use_scheduled_sampling:
            self.teacher_forcing_scheduler = TeacherForcingScheduler(**scheduled_sampling_params)

        self.attention_weights_history = []

    def predict_step(self, batch):
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]

        teacher_forcing_ratio = 0.0  # Padrão para validação/teste
        if self.training and self.use_scheduled_sampling:
            teacher_forcing_ratio = self.teacher_forcing_scheduler.get_ratio(self.current_epoch)
            self.log("train/teacher_forcing_ratio", teacher_forcing_ratio, on_step=False, on_epoch=True)
        elif self.training:  # Teacher forcing completo se SS não estiver habilitado
            teacher_forcing_ratio = 1.0

        encoder_outputs, hidden, cell = self.encoder(encoder_input)

        if self.fc_transform_hidden:
            hidden = self.fc_transform_hidden(hidden)
            cell = self.fc_transform_cell(cell)

        means_norm = []
        logvars_norm = []

        current_step_input = decoder_input[:, 0, :].unsqueeze(1)

        for t in range(self.hparams.out_seq_len):
            mean_t, logvar_t, hidden, cell, attn_weights_t = self.decoder(
                current_step_input, hidden, cell, encoder_outputs
            )
            means_norm.append(mean_t)
            logvars_norm.append(logvar_t)

            # Coleta pesos de atenção para visualização (apenas em val/test)
            if not self.training:
                self.attention_weights_history.append(attn_weights_t.detach().cpu())

            if t < self.hparams.out_seq_len - 1:
                use_teacher_force = torch.rand(1).item() < teacher_forcing_ratio

                if use_teacher_force:
                    next_target = batch["target_normalized"][:, t].unsqueeze(1)
                else:
                    next_target = mean_t.detach().unsqueeze(1)

                next_exog = decoder_input[:, t + 1, self.hparams.decoder_input_dim_target_only:]
                current_step_input = torch.cat([next_target, next_exog], dim=1).unsqueeze(1)

        means_norm = torch.stack(means_norm, dim=1)
        stds_norm = torch.sqrt(torch.exp(torch.stack(logvars_norm, dim=1)))

        return means_norm, stds_norm

    def on_validation_epoch_start(self):
        self.attention_weights_history = []

    def on_validation_epoch_end(self):
        # A lógica de cálculo de perda da validação é herdada. Aqui só adicionamos o plot.
        super().on_validation_epoch_end()
        if self.attention_weights_history and self.logger and self.trainer:
            try:
                # Agrupa os pesos de atenção por batch e pega a primeira amostra do último batch
                num_samples_in_last_batch = self.attention_weights_history[-1].shape[0]
                num_steps = len(self.attention_weights_history) // num_samples_in_last_batch
                last_batch_attn = torch.stack(self.attention_weights_history[-num_steps:], dim=1)
                last_batch_attn_sample0 = last_batch_attn[0].numpy()

                fig, ax = plt.subplots(figsize=(8, 5))
                cax = ax.matshow(last_batch_attn_sample0, cmap='viridis', aspect='auto')
                fig.colorbar(cax)
                ax.set_xlabel("Encoder Timesteps (Input History)")
                ax.set_ylabel("Decoder Timesteps (Output Forecast)")
                ax.set_title(f"Attention Weights - Val Epoch {self.current_epoch}")
                # self.logger.experiment.add_figure("Attention_Weights_Validation", fig, self.global_step)
                run_id = self.logger.run_id
                self.logger.experiment.log_figure(run_id, fig, "attention_weights.png")

                plt.close(fig)
            except Exception as e:
                print(f"Erro ao plotar pesos de atenção na validação: {e}")