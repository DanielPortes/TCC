import torch
import torch.nn as nn
from .base import BaseLightningModule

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
        if x.dtype == torch.float64:
            x = x.float()  # Garantir float32 para LayerNorm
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
        if x_step.dtype == torch.float64:
            x_step = x_step.float()  # Garantir float32 para LayerNorm
        x_step_norm = self.layernorm(x_step)
        output, (hidden, cell) = self.lstm(x_step_norm, (hidden, cell))
        params = self.fc_out(output.squeeze(1))
        mean = params[:, 0]
        logvar = params[:, 1]
        return mean, logvar, hidden, cell


class Seq2SeqBasic(nn.Module):
    def __init__(self, encoder, decoder, out_seq_len, residual_learning: bool = False):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.out_seq_len = out_seq_len
        self.residual_learning = residual_learning

    def forward(self, encoder_input, decoder_input, target_normalized=None, teacher_forcing=False):
        hidden, cell = self.encoder(encoder_input)

        batch_size = decoder_input.size(0)
        device = decoder_input.device
        dtype = decoder_input.dtype
        means_norm = torch.empty(batch_size, self.out_seq_len, device=device, dtype=dtype)
        logvars_norm = torch.empty(batch_size, self.out_seq_len, device=device, dtype=dtype)
        use_teacher_force = teacher_forcing and target_normalized is not None

        current_step_input = decoder_input[:, 0, :].unsqueeze(1)
        last_prediction = current_step_input[:, 0, 0]

        for t in range(self.out_seq_len):
            mean_t, logvar_t, hidden, cell = self.decoder(current_step_input, hidden, cell)
            if self.residual_learning:
                step_prediction = last_prediction + mean_t
            else:
                step_prediction = mean_t
            means_norm[:, t] = step_prediction
            logvars_norm[:, t] = logvar_t

            if t < self.out_seq_len - 1:
                if use_teacher_force:
                    next_val = target_normalized[:, t]
                else:
                    next_val = step_prediction.detach()

                next_exog = decoder_input[:, t + 1, 1:]
                last_prediction = next_val
                current_step_input = torch.cat((next_val.unsqueeze(1), next_exog), dim=1).unsqueeze(1)

        stds_norm = torch.sqrt(torch.exp(logvars_norm))
        return means_norm, stds_norm


class Seq2SeqLightningModule(BaseLightningModule):
    def __init__(self, encoder_input_dim, decoder_input_dim, hidden_dim, num_layers, dropout, lr, out_seq_len,
                 residual_learning: bool = False,
                 compile_model: bool = False, compile_mode: str = "reduce-overhead", **kwargs):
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
        self.model = Seq2SeqBasic(encoder, decoder, out_seq_len, residual_learning=residual_learning)
        if compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, mode=compile_mode)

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

        teacher_forcing = self.training
        means_norm, stds_norm = self.model(encoder_input, decoder_input, target_normalized, teacher_forcing)

        return means_norm, stds_norm
