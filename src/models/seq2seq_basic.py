import torch
import torch.nn as nn
from typing import Optional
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
    def __init__(
            self,
            encoder,
            decoder,
            out_seq_len,
            residual_learning: bool = False,
            residual_baseline_mode: str = "decoder",
            residual_baseline_lag: int = 24,
            residual_baseline_lags: Optional[list[int]] = None,
            target_idx_in_encoder: int = 0,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.out_seq_len = out_seq_len
        self.residual_learning = residual_learning
        self.residual_baseline_mode = str(residual_baseline_mode or "decoder").lower().strip()
        if self.residual_baseline_mode not in {"decoder", "persistence", "seasonal_lag", "lag_ensemble"}:
            raise ValueError(
                "residual_baseline_mode must be 'decoder', 'persistence', 'seasonal_lag' or 'lag_ensemble', "
                f"got {residual_baseline_mode!r}"
            )
        self.residual_baseline_lag = max(1, int(residual_baseline_lag or 24))
        raw_lags = residual_baseline_lags if residual_baseline_lags is not None else [24, 48]
        self.residual_baseline_lags = sorted({max(1, int(lag)) for lag in raw_lags if lag is not None})
        if not self.residual_baseline_lags:
            self.residual_baseline_lags = [self.residual_baseline_lag]
        self.target_idx_in_encoder = max(0, int(target_idx_in_encoder or 0))

    def _seasonal_lag_baseline(self, encoder_input: torch.Tensor, anchor_target: torch.Tensor) -> torch.Tensor:
        baselines = anchor_target.unsqueeze(1).expand(-1, self.out_seq_len).clone()
        if encoder_input.dim() != 3 or encoder_input.size(1) <= 0:
            return baselines

        target_idx = min(self.target_idx_in_encoder, encoder_input.size(2) - 1)
        in_seq_len = int(encoder_input.size(1))
        for step in range(self.out_seq_len):
            source_idx = in_seq_len - self.residual_baseline_lag + step
            if 0 <= source_idx < in_seq_len:
                baselines[:, step] = encoder_input[:, source_idx, target_idx]
        return baselines

    def _lag_ensemble_baseline(self, encoder_input: torch.Tensor, anchor_target: torch.Tensor) -> torch.Tensor:
        baselines = anchor_target.unsqueeze(1).expand(-1, self.out_seq_len).clone()
        if encoder_input.dim() != 3 or encoder_input.size(1) <= 0:
            return baselines

        target_idx = min(self.target_idx_in_encoder, encoder_input.size(2) - 1)
        in_seq_len = int(encoder_input.size(1))
        for step in range(self.out_seq_len):
            candidates = [anchor_target]
            for lag in self.residual_baseline_lags:
                source_idx = in_seq_len - int(lag) + step
                if 0 <= source_idx < in_seq_len:
                    candidates.append(encoder_input[:, source_idx, target_idx])
            baselines[:, step] = torch.stack(candidates, dim=1).mean(dim=1)
        return baselines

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
        anchor_target = last_prediction
        seasonal_baseline = None
        if self.residual_learning and self.residual_baseline_mode == "seasonal_lag":
            seasonal_baseline = self._seasonal_lag_baseline(encoder_input, anchor_target)
        elif self.residual_learning and self.residual_baseline_mode == "lag_ensemble":
            seasonal_baseline = self._lag_ensemble_baseline(encoder_input, anchor_target)

        for t in range(self.out_seq_len):
            mean_t, logvar_t, hidden, cell = self.decoder(current_step_input, hidden, cell)
            if self.residual_learning:
                if seasonal_baseline is not None:
                    residual_base = seasonal_baseline[:, t]
                elif self.residual_baseline_mode == "persistence":
                    residual_base = anchor_target
                else:
                    residual_base = last_prediction
                step_prediction = residual_base + mean_t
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
                 residual_baseline_mode: str = "decoder",
                 residual_baseline_lag: int = 24,
                 residual_baseline_lags: Optional[list[int]] = None,
                 target_idx_in_numeric: int = 0,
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
        self.model = Seq2SeqBasic(
            encoder,
            decoder,
            out_seq_len,
            residual_learning=residual_learning,
            residual_baseline_mode=residual_baseline_mode,
            residual_baseline_lag=residual_baseline_lag,
            residual_baseline_lags=residual_baseline_lags,
            target_idx_in_encoder=target_idx_in_numeric,
        )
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
