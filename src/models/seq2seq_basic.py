import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from .base import BaseLightningModule


def _apply_named_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    activation_name = str(activation or "identity").lower().strip()
    if activation_name in {"identity", "linear", "none"}:
        return x
    if activation_name == "tanh":
        return torch.tanh(x)
    if activation_name == "relu":
        return F.relu(x)
    if activation_name == "gelu":
        return F.gelu(x)
    if activation_name == "silu":
        return F.silu(x)
    if activation_name == "leaky_relu":
        return F.leaky_relu(x)
    if activation_name == "elu":
        return F.elu(x)
    raise ValueError(
        "activation must be one of identity, tanh, relu, gelu, silu, leaky_relu or elu, "
        f"got {activation!r}"
    )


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
    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.1, output_activation: str = "identity"):
        super().__init__()
        self.output_activation = str(output_activation or "identity").lower().strip()
        _apply_named_activation(torch.zeros(1), self.output_activation)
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
        decoder_hidden = _apply_named_activation(output.squeeze(1), self.output_activation)
        params = self.fc_out(decoder_hidden)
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
            residual_baseline_use_observed_mask: bool = False,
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
        self.residual_baseline_use_observed_mask = bool(residual_baseline_use_observed_mask)

    @staticmethod
    def _masked_mean_or_fallback(
        candidates: list[torch.Tensor],
        masks: list[torch.Tensor],
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        values = torch.stack(candidates, dim=1)
        valid = torch.stack(masks, dim=1).to(device=values.device, dtype=values.dtype)
        counts = valid.sum(dim=1)
        averaged = (values * valid).sum(dim=1) / counts.clamp_min(1.0)
        return torch.where(counts > 0.0, averaged, fallback)

    def _seasonal_lag_baseline(
        self,
        encoder_input: torch.Tensor,
        anchor_target: torch.Tensor,
        encoder_target_observed_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        baselines = anchor_target.unsqueeze(1).expand(-1, self.out_seq_len).clone()
        if encoder_input.dim() != 3 or encoder_input.size(1) <= 0:
            return baselines

        target_idx = min(self.target_idx_in_encoder, encoder_input.size(2) - 1)
        in_seq_len = int(encoder_input.size(1))
        use_mask = (
            self.residual_baseline_use_observed_mask
            and encoder_target_observed_mask is not None
            and encoder_target_observed_mask.shape[:2] == encoder_input.shape[:2]
        )
        for step in range(self.out_seq_len):
            source_idx = in_seq_len - self.residual_baseline_lag + step
            if 0 <= source_idx < in_seq_len:
                source = encoder_input[:, source_idx, target_idx]
                if use_mask:
                    source_observed = encoder_target_observed_mask[:, source_idx].to(device=source.device) > 0.5
                    baselines[:, step] = torch.where(source_observed, source, anchor_target)
                else:
                    baselines[:, step] = source
        return baselines

    def _lag_ensemble_baseline(
        self,
        encoder_input: torch.Tensor,
        anchor_target: torch.Tensor,
        encoder_target_observed_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        baselines = anchor_target.unsqueeze(1).expand(-1, self.out_seq_len).clone()
        if encoder_input.dim() != 3 or encoder_input.size(1) <= 0:
            return baselines

        target_idx = min(self.target_idx_in_encoder, encoder_input.size(2) - 1)
        in_seq_len = int(encoder_input.size(1))
        use_mask = (
            self.residual_baseline_use_observed_mask
            and encoder_target_observed_mask is not None
            and encoder_target_observed_mask.shape[:2] == encoder_input.shape[:2]
        )
        for step in range(self.out_seq_len):
            candidates = [anchor_target]
            masks = [torch.ones_like(anchor_target, dtype=torch.bool)]
            if use_mask:
                masks[0] = encoder_target_observed_mask[:, -1].to(device=anchor_target.device) > 0.5
            for lag in self.residual_baseline_lags:
                source_idx = in_seq_len - int(lag) + step
                if 0 <= source_idx < in_seq_len:
                    candidates.append(encoder_input[:, source_idx, target_idx])
                    if use_mask:
                        masks.append(encoder_target_observed_mask[:, source_idx].to(device=anchor_target.device) > 0.5)
                    else:
                        masks.append(torch.ones_like(anchor_target, dtype=torch.bool))
            if use_mask:
                baselines[:, step] = self._masked_mean_or_fallback(candidates, masks, anchor_target)
            else:
                baselines[:, step] = torch.stack(candidates, dim=1).mean(dim=1)
        return baselines

    def forward(
        self,
        encoder_input,
        decoder_input,
        target_normalized=None,
        teacher_forcing=False,
        encoder_target_observed_mask: Optional[torch.Tensor] = None,
    ):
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
            seasonal_baseline = self._seasonal_lag_baseline(
                encoder_input,
                anchor_target,
                encoder_target_observed_mask=encoder_target_observed_mask,
            )
        elif self.residual_learning and self.residual_baseline_mode == "lag_ensemble":
            seasonal_baseline = self._lag_ensemble_baseline(
                encoder_input,
                anchor_target,
                encoder_target_observed_mask=encoder_target_observed_mask,
            )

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
                 residual_baseline_use_observed_mask: bool = False,
                 target_idx_in_numeric: int = 0,
                 decoder_output_activation: str = "identity",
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
            dropout=dropout,
            output_activation=decoder_output_activation,
        )
        self.model = Seq2SeqBasic(
            encoder,
            decoder,
            out_seq_len,
            residual_learning=residual_learning,
            residual_baseline_mode=residual_baseline_mode,
            residual_baseline_lag=residual_baseline_lag,
            residual_baseline_lags=residual_baseline_lags,
            residual_baseline_use_observed_mask=residual_baseline_use_observed_mask,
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
        encoder_target_observed_mask = batch.get("encoder_target_observed_mask")
        with torch.no_grad():
            means_norm, _ = self.model(
                encoder_input,
                decoder_input,
                teacher_forcing=False,
                encoder_target_observed_mask=encoder_target_observed_mask,
            )
        return means_norm

    def predict_step(self, batch):
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]
        target_normalized = batch["target_normalized"] if self.training else None
        encoder_target_observed_mask = batch.get("encoder_target_observed_mask")

        teacher_forcing = self.training
        means_norm, stds_norm = self.model(
            encoder_input,
            decoder_input,
            target_normalized,
            teacher_forcing,
            encoder_target_observed_mask=encoder_target_observed_mask,
        )

        return means_norm, stds_norm
