import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from .base import BaseLightningModule


# --- Helper Classes ---

class TeacherForcingScheduler:
    """
    Gerencia a taxa de teacher forcing durante o treinamento, permitindo um decaimento
    ao longo das épocas.
    """

    def __init__(self, initial_ratio, min_ratio, decay_type, decay_rate, start_decay_epoch, **kwargs):
        self.initial_ratio = initial_ratio
        self.min_ratio = min_ratio
        self.decay_type = decay_type
        self.decay_rate = decay_rate
        self.start_decay_epoch = start_decay_epoch

    def get_ratio(self, current_epoch: int) -> float:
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


# --- Core Model Components ---

class Attention(nn.Module):
    """
    Mecanismo de atenção de Bahdanau (Additive Attention).
    """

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
    """
    Encoder LSTM que pode ser unidirecional ou bidirecional.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float, bidirectional: bool):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        self.layernorm = nn.LayerNorm(input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = self.layernorm(x)
        encoder_outputs, (hidden, cell) = self.lstm(x_norm)
        return encoder_outputs, hidden, cell


class DecoderWithAttention(nn.Module):
    """
    Decoder LSTM que utiliza atenção para focar em partes relevantes da entrada.
    """

    def __init__(self, input_dim_decoder_step: int, hidden_dim_decoder: int, hidden_dim_encoder: int, num_layers: int,
                 dropout: float, bidirectional_encoder: bool):
        super().__init__()

        # A dimensão da saída do encoder muda se for bidirecional
        encoder_output_dim = hidden_dim_encoder * 2 if bidirectional_encoder else hidden_dim_encoder

        self.attention = Attention(encoder_output_dim, hidden_dim_decoder)

        lstm_input_dim = input_dim_decoder_step + encoder_output_dim
        self.lstm = nn.LSTM(
            lstm_input_dim, hidden_dim_decoder, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc_out = nn.Linear(hidden_dim_decoder + encoder_output_dim, 2)
        self.layernorm_input = nn.LayerNorm(lstm_input_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x_step_full: torch.Tensor, prev_decoder_hidden: torch.Tensor,
                prev_decoder_cell: torch.Tensor, encoder_outputs: torch.Tensor) -> tuple:
        query_hidden = prev_decoder_hidden[-1]  # Usa o estado oculto da última camada como query
        attention_weights = self.attention(query_hidden, encoder_outputs)

        context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)

        lstm_input = torch.cat((x_step_full, context_vector), dim=2)
        lstm_input_norm = self.layernorm_input(lstm_input)

        decoder_output, (hidden, cell) = self.lstm(lstm_input_norm, (prev_decoder_hidden, prev_decoder_cell))

        output_fc_input = torch.cat((decoder_output.squeeze(1), context_vector.squeeze(1)), dim=1)
        output_fc_input_dropout = self.dropout_layer(output_fc_input)

        prediction_params = self.fc_out(output_fc_input_dropout)

        # REFACTOR: Removido F.softplus da média para permitir previsões negativas no espaço normalizado.
        mean, logvar = prediction_params[:, 0], prediction_params[:, 1]

        return mean, logvar, hidden, cell, attention_weights


class Seq2SeqAttention(nn.Module):
    """
    Combina o Encoder e o Decoder em uma arquitetura Seq2Seq completa.
    """

    def __init__(self, encoder, decoder, fc_transform_hidden, fc_transform_cell, out_seq_len,
                 decoder_input_dim_target_only):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.fc_transform_hidden = fc_transform_hidden
        self.fc_transform_cell = fc_transform_cell
        self.out_seq_len = out_seq_len
        self.decoder_input_dim_target_only = decoder_input_dim_target_only

    def forward(self, encoder_input, decoder_input, target_normalized=None, teacher_forcing_ratio=0.0):
        attention_weights_list = []
        encoder_outputs, hidden, cell = self.encoder(encoder_input)

        if self.fc_transform_hidden:
            # REFACTOR: Lida com a saída do encoder bidirecional
            if self.encoder.lstm.bidirectional:
                # Shape de `hidden`: (num_layers * 2, batch, hidden_dim)
                # Remodela para concatenar os estados forward e backward de cada camada
                # 1. View para (num_layers, 2, batch, hidden_dim)
                hidden = hidden.view(self.encoder.lstm.num_layers, 2, -1, self.encoder.lstm.hidden_size)
                # 2. Concatena as direções (dim=2) -> (num_layers, batch, hidden_dim * 2)
                hidden = torch.cat((hidden[:, 0, :, :], hidden[:, 1, :, :]), dim=2)

                # Faz o mesmo para o estado da célula
                cell = cell.view(self.encoder.lstm.num_layers, 2, -1, self.encoder.lstm.hidden_size)
                cell = torch.cat((cell[:, 0, :, :], cell[:, 1, :, :]), dim=2)

            hidden = self.fc_transform_hidden(hidden)
            cell = self.fc_transform_cell(cell)

        means_norm = []
        logvars_norm = []
        current_step_input = decoder_input[:, 0, :].unsqueeze(1)

        for t in range(self.out_seq_len):
            mean_t, logvar_t, hidden, cell, attn_weights_t = self.decoder(
                current_step_input, hidden, cell, encoder_outputs
            )
            means_norm.append(mean_t)
            logvars_norm.append(logvar_t)
            attention_weights_list.append(attn_weights_t)

            if t < self.out_seq_len - 1:
                use_teacher_force = torch.rand(1).item() < teacher_forcing_ratio
                if use_teacher_force and target_normalized is not None:
                    next_target = target_normalized[:, t].unsqueeze(1)
                else:
                    next_target = mean_t.detach().unsqueeze(1)

                next_exog = decoder_input[:, t + 1, self.decoder_input_dim_target_only:]
                current_step_input = torch.cat([next_target, next_exog], dim=1).unsqueeze(1)

        means_norm = torch.stack(means_norm, dim=1)
        stds_norm = torch.sqrt(torch.exp(torch.stack(logvars_norm, dim=1)))
        attention_weights_tensor = torch.stack(attention_weights_list).permute(1, 0, 2)

        return means_norm, stds_norm, attention_weights_tensor


# --- PyTorch Lightning Module ---

class Seq2SeqAttnScheduledLightningModule(BaseLightningModule):
    """
    O módulo Lightning que encapsula todo o treinamento, validação e teste.
    """

    def __init__(self, encoder_input_dim, decoder_input_dim_target_only, decoder_exog_dim,
                 hidden_dim_encoder, hidden_dim_decoder, num_layers, dropout, lr, out_seq_len,
                 scheduled_sampling_params, bidirectional_encoder=False, **kwargs):
        super().__init__()
        self.save_hyperparameters()

        encoder = EncoderWithAttention(
            encoder_input_dim, hidden_dim_encoder, num_layers, dropout,
            bidirectional=self.hparams.bidirectional_encoder
        )

        input_dim_decoder_step = decoder_input_dim_target_only + decoder_exog_dim
        decoder = DecoderWithAttention(
            input_dim_decoder_step, hidden_dim_decoder, hidden_dim_encoder, num_layers, dropout,
            bidirectional_encoder=self.hparams.bidirectional_encoder
        )

        fc_transform_hidden = None
        fc_transform_cell = None

        # REFACTOR: A dimensão do estado oculto do encoder agora depende se é bidirecional
        encoder_hidden_dim_for_transform = hidden_dim_encoder * 2 if self.hparams.bidirectional_encoder else hidden_dim_encoder

        # A transformação é necessária se as dimensões não batem OU se o encoder for bidirecional
        if encoder_hidden_dim_for_transform != hidden_dim_decoder:
            fc_transform_hidden = nn.Linear(encoder_hidden_dim_for_transform, hidden_dim_decoder)
            fc_transform_cell = nn.Linear(encoder_hidden_dim_for_transform, hidden_dim_decoder)

        self.model = Seq2SeqAttention(
            encoder, decoder, fc_transform_hidden, fc_transform_cell, out_seq_len, decoder_input_dim_target_only
        )

        self.use_scheduled_sampling = scheduled_sampling_params.get('enabled', False)
        if self.use_scheduled_sampling:
            self.teacher_forcing_scheduler = TeacherForcingScheduler(**scheduled_sampling_params)

        self.val_attention_weights_last_batch = None
        self.test_attention_weights = []

    def forward(self, batch):
        self.eval()
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]
        with torch.no_grad():
            means_norm, _, _ = self.model(encoder_input, decoder_input, teacher_forcing_ratio=0.0)
        return means_norm

    def predict_step(self, batch):
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]

        teacher_forcing_ratio = 0.0
        if self.training and self.use_scheduled_sampling:
            teacher_forcing_ratio = self.teacher_forcing_scheduler.get_ratio(self.current_epoch)
            self.log("train/teacher_forcing_ratio", teacher_forcing_ratio, on_step=False, on_epoch=True)
        elif self.training:  # Se não usar scheduler, usa sempre teacher forcing no treino
            teacher_forcing_ratio = 1.0

        target_normalized = batch["target_normalized"] if self.training else None

        means_norm, stds_norm, attention_weights = self.model(
            encoder_input,
            decoder_input,
            target_normalized,
            teacher_forcing_ratio
        )

        # Salva pesos de atenção para visualização
        if self.trainer and self.trainer.validating:
            self.val_attention_weights_last_batch = attention_weights.detach().cpu()
        elif self.trainer and self.trainer.testing:
            for i in range(attention_weights.shape[0]):
                self.test_attention_weights.append(attention_weights[i].detach().cpu())

        return means_norm, stds_norm

    def on_test_start(self):
        super().on_test_start()
        self.test_attention_weights = []

    def on_validation_epoch_start(self):
        self.val_attention_weights_last_batch = None

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if self.val_attention_weights_last_batch is not None and self.logger and self.trainer:
            try:
                # Pega a primeira amostra do último batch de validação
                attention_sample = self.val_attention_weights_last_batch[0].numpy()
                fig, ax = plt.subplots(figsize=(8, 5))
                cax = ax.matshow(attention_sample, cmap='viridis', aspect='auto')
                fig.colorbar(cax)
                ax.set_xlabel("Encoder Timesteps (Input History)")
                ax.set_ylabel("Decoder Timesteps (Output Forecast)")
                ax.set_title(f"Attention Weights - Val Epoch {self.current_epoch}")

                run_id = self.logger.run_id
                self.logger.experiment.log_figure(run_id, fig, "attention_weights.png")
                plt.close(fig)
            except Exception as e:
                print(f"Erro ao plotar pesos de atenção na validação: {e}")