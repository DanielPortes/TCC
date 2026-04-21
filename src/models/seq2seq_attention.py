import warnings
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLightningModule
from .station_embedding import StationEmbeddingAdapter
from src.training.callbacks import TeacherForcingScheduler


class Attention(nn.Module):
    """Bahdanau-style additive attention over encoder timesteps."""

    def __init__(
        self,
        hidden_dim_encoder: int,
        hidden_dim_decoder: int,
        bias_mode: str = "none",
        recency_strength: float = 0.0,
    ):
        super().__init__()
        self.attn_W_h = nn.Linear(hidden_dim_decoder, hidden_dim_decoder, bias=False)
        self.attn_W_s = nn.Linear(hidden_dim_encoder, hidden_dim_decoder, bias=False)
        self.attn_v = nn.Linear(hidden_dim_decoder, 1, bias=False)
        self.bias_mode = str(bias_mode or "none").lower().strip()
        self.recency_strength = float(recency_strength or 0.0)
        if self.bias_mode not in {"none", "recency"}:
            raise ValueError(f"attention bias_mode must be 'none' or 'recency', got {bias_mode!r}")

    def _position_bias(self, encoder_outputs: torch.Tensor) -> Optional[torch.Tensor]:
        if self.bias_mode != "recency" or self.recency_strength <= 0.0:
            return None
        seq_len = int(encoder_outputs.size(1))
        if seq_len <= 1:
            return None
        positions = torch.linspace(
            0.0,
            1.0,
            steps=seq_len,
            device=encoder_outputs.device,
            dtype=encoder_outputs.dtype,
        )
        return positions.unsqueeze(0) * self.recency_strength

    def forward(
        self,
        decoder_hidden_state_t: torch.Tensor,
        encoder_outputs: torch.Tensor,
    ) -> torch.Tensor:
        query_proj = self.attn_W_h(decoder_hidden_state_t).unsqueeze(1)
        key_proj = self.attn_W_s(encoder_outputs)
        energy = torch.tanh(query_proj + key_proj)
        attention_scores = self.attn_v(energy).squeeze(2)
        position_bias = self._position_bias(encoder_outputs)
        if position_bias is not None:
            attention_scores = attention_scores + position_bias
        return F.softmax(attention_scores, dim=1)


class ContextualFeatureGate(nn.Module):
    """
    Context-conditioned feature selection.

    This is a lightweight bridge between DA-RNN-style input attention and TFT-style
    variable selection: feature gates are computed per step from the current feature
    values and the recurrent state that summarizes the past.
    """

    def __init__(
        self,
        feature_dim: int,
        context_dim: int,
        hidden_dim: Optional[int] = None,
        use_cell_state: bool = True,
        use_softmax: bool = True,
        temperature: float = 1.0,
        scale_features: bool = True,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.use_cell_state = bool(use_cell_state)
        self.use_softmax = bool(use_softmax)
        self.temperature = max(float(temperature), 1e-4)
        self.scale_features = bool(scale_features)
        hidden_dim = int(hidden_dim or max(16, min(128, context_dim)))

        context_in_dim = context_dim * (2 if self.use_cell_state else 1)
        self.context_proj = nn.Linear(context_in_dim, hidden_dim)
        self.feature_proj = nn.Linear(1, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        feature_values: torch.Tensor,
        hidden_state: torch.Tensor,
        cell_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if feature_values.dim() != 2:
            raise ValueError(f"feature_values must be [batch, feature_dim], got {tuple(feature_values.shape)}")

        if self.use_cell_state and cell_state is not None:
            context = torch.cat([hidden_state, cell_state], dim=1)
        else:
            context = hidden_state

        context_hidden = self.context_proj(context).unsqueeze(1)
        feature_hidden = self.feature_proj(feature_values.unsqueeze(-1))
        scores = self.score(torch.tanh(feature_hidden + context_hidden)).squeeze(-1)

        if self.use_softmax:
            weights = F.softmax(scores / self.temperature, dim=1)
            gated = feature_values * weights
            if self.scale_features:
                gated = gated * float(self.feature_dim)
        else:
            weights = torch.sigmoid(scores)
            gated = feature_values * weights
        return gated, weights


class MoEHead(nn.Module):
    """Mixture of Experts head kept for backward compatibility."""

    def __init__(self, input_dim: int, output_dim: int, num_experts: int = 3):
        super().__init__()
        self.num_experts = num_experts
        self.gate = nn.Linear(input_dim, num_experts)
        self.experts = nn.ModuleList([nn.Linear(input_dim, output_dim) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gate_logits = self.gate(x)
        gate_weights = F.softmax(gate_logits, dim=-1)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        output = torch.sum(gate_weights.unsqueeze(-1) * expert_outputs, dim=1)
        return output, gate_weights


class StandardEncoder(nn.Module):
    """Fallback encoder when contextual input attention is disabled."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        bidirectional: bool,
        num_station_features: int = 0,
        station_embedding_dim: int = 0,
        station_embedding_mode: str = "replace",
    ):
        super().__init__()
        self.bidirectional = bool(bidirectional)
        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.station_adapter = StationEmbeddingAdapter(
            input_dim=input_dim,
            num_station_features=num_station_features,
            embedding_dim=station_embedding_dim,
            mode=station_embedding_mode,
        )
        effective_input_dim = self.station_adapter.output_dim
        self.layernorm = nn.LayerNorm(effective_input_dim)
        self.lstm = nn.LSTM(
            effective_input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if x.dtype == torch.float64:
            x = x.float()
        x = self.station_adapter(x)
        x_norm = self.layernorm(x)
        self.lstm.flatten_parameters()
        encoder_outputs, (hidden, cell) = self.lstm(x_norm)
        return encoder_outputs, hidden, cell, None


class EncoderWithInputAttention(nn.Module):
    """
    Causal encoder with per-step contextual feature selection.

    It follows the spirit of DA-RNN's input attention but is adapted to the
    current project setup where the main encoder still needs to emit a full
    sequence of hidden states for the temporal attention decoder.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        gate_hidden_dim: Optional[int] = None,
        gate_use_softmax: bool = True,
        gate_temperature: float = 1.0,
        gate_scale_features: bool = True,
        num_station_features: int = 0,
        station_embedding_dim: int = 0,
        station_embedding_mode: str = "replace",
    ):
        super().__init__()
        self.bidirectional = False
        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.station_adapter = StationEmbeddingAdapter(
            input_dim=input_dim,
            num_station_features=num_station_features,
            embedding_dim=station_embedding_dim,
            mode=station_embedding_mode,
        )
        effective_input_dim = self.station_adapter.output_dim
        self.layernorm = nn.LayerNorm(effective_input_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.input_gate = ContextualFeatureGate(
            feature_dim=effective_input_dim,
            context_dim=hidden_dim,
            hidden_dim=gate_hidden_dim,
            use_cell_state=True,
            use_softmax=gate_use_softmax,
            temperature=gate_temperature,
            scale_features=gate_scale_features,
        )
        self.lstm = nn.LSTM(
            effective_input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.dtype == torch.float64:
            x = x.float()
        x = self.station_adapter(x)

        x_norm = self.layernorm(x)
        batch_size, seq_len, _ = x_norm.shape
        device = x_norm.device
        dtype = x_norm.dtype

        hidden = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device, dtype=dtype)
        cell = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device, dtype=dtype)
        encoder_outputs = []
        feature_weights = []

        self.lstm.flatten_parameters()
        for t in range(seq_len):
            x_t = x_norm[:, t, :]
            gated_x_t, gate_weights_t = self.input_gate(x_t, hidden[-1], cell[-1])
            gated_x_t = self.input_dropout(gated_x_t)
            out_t, (hidden, cell) = self.lstm(gated_x_t.unsqueeze(1), (hidden, cell))
            encoder_outputs.append(out_t)
            feature_weights.append(gate_weights_t)

        outputs = torch.cat(encoder_outputs, dim=1)
        gate_tensor = torch.stack(feature_weights, dim=1)
        return outputs, hidden, cell, gate_tensor


class DecoderWithAttention(nn.Module):
    def __init__(
        self,
        input_dim_decoder_step: int,
        hidden_dim_decoder: int,
        hidden_dim_encoder: int,
        num_layers: int,
        dropout: float,
        bidirectional_encoder: bool,
        decoder_exog_dim: int = 0,
        use_moe: bool = False,
        num_experts: int = 4,
        use_wide_connection: bool = False,
        use_input_feeding: bool = True,
        use_decoder_exog_gate: bool = True,
        decoder_exog_gate_hidden_dim: Optional[int] = None,
        decoder_exog_gate_use_softmax: bool = True,
        decoder_exog_gate_temperature: float = 1.0,
        attention_conditioning: str = "current_state",
        attention_bias_mode: str = "none",
        attention_recency_strength: float = 0.0,
        decoder_strategy: str = "autoregressive",
        horizon_embedding_dim: int = 0,
        out_seq_len: int = 1,
        num_station_features: int = 0,
        station_embedding_dim: int = 0,
        station_embedding_mode: str = "replace",
    ):
        super().__init__()
        self.hidden_dim_decoder = int(hidden_dim_decoder)
        self.decoder_exog_dim = int(decoder_exog_dim)
        self.target_dim = int(input_dim_decoder_step - decoder_exog_dim)
        self.use_input_feeding = bool(use_input_feeding)
        self.use_decoder_exog_gate = bool(use_decoder_exog_gate and self.decoder_exog_dim > 0)
        self.use_wide_connection = bool(use_wide_connection)
        self.attention_conditioning = str(attention_conditioning).lower().strip()
        if self.attention_conditioning not in {"current_state", "previous_state"}:
            raise ValueError(
                "attention_conditioning must be 'current_state' or 'previous_state', "
                f"got {attention_conditioning!r}"
            )
        self.decoder_strategy = str(decoder_strategy or "autoregressive").lower().strip()
        if self.decoder_strategy not in {"autoregressive", "semi_direct"}:
            raise ValueError(
                "decoder_strategy must be 'autoregressive' or 'semi_direct', "
                f"got {decoder_strategy!r}"
            )
        self.horizon_embedding_dim = max(0, int(horizon_embedding_dim or 0))
        self.station_adapter = StationEmbeddingAdapter(
            input_dim=input_dim_decoder_step,
            num_station_features=num_station_features,
            embedding_dim=station_embedding_dim,
            mode=station_embedding_mode,
        )
        effective_decoder_input_dim = self.station_adapter.output_dim
        self.target_dim = int(self.target_dim)
        self.decoder_exog_dim = max(0, effective_decoder_input_dim - self.target_dim)
        encoder_output_dim = hidden_dim_encoder * 2 if bidirectional_encoder else hidden_dim_encoder
        self.attention = Attention(
            encoder_output_dim,
            hidden_dim_decoder,
            bias_mode=attention_bias_mode,
            recency_strength=attention_recency_strength,
        )
        self.horizon_embedding = None
        if self.horizon_embedding_dim > 0:
            self.horizon_embedding = nn.Embedding(max(1, int(out_seq_len)), self.horizon_embedding_dim)

        if self.use_decoder_exog_gate:
            self.decoder_exog_gate = ContextualFeatureGate(
                feature_dim=self.decoder_exog_dim,
                context_dim=hidden_dim_decoder,
                hidden_dim=decoder_exog_gate_hidden_dim,
                use_cell_state=True,
                use_softmax=decoder_exog_gate_use_softmax,
                temperature=decoder_exog_gate_temperature,
                scale_features=True,
            )
        input_feeding_dim = hidden_dim_decoder if self.use_input_feeding else 0
        recurrent_input_dim = effective_decoder_input_dim + input_feeding_dim + self.horizon_embedding_dim
        lstm_input_dim = (
            recurrent_input_dim + encoder_output_dim
            if self.attention_conditioning == "previous_state"
            else recurrent_input_dim
        )
        self.layernorm_input = nn.LayerNorm(lstm_input_dim)
        self.lstm = nn.LSTM(
            lstm_input_dim,
            hidden_dim_decoder,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention_projection = nn.Linear(hidden_dim_decoder + encoder_output_dim, hidden_dim_decoder)
        self.dropout_layer = nn.Dropout(dropout)

        if use_moe:
            self.fc_out = MoEHead(hidden_dim_decoder, 2, num_experts=num_experts)
            self.use_moe = True
        else:
            self.fc_out = nn.Linear(hidden_dim_decoder, 2)
            self.use_moe = False

        if self.use_wide_connection:
            self.wide_linear = nn.Linear(effective_decoder_input_dim, 2)

    def forward(
        self,
        x_step_full: torch.Tensor,
        prev_decoder_hidden: torch.Tensor,
        prev_decoder_cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
        prev_attentional_vector: Optional[torch.Tensor] = None,
        decoder_step_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        if x_step_full.dtype == torch.float64:
            x_step_full = x_step_full.float()
        x_step_full = self.station_adapter(x_step_full)

        batch_size = x_step_full.size(0)

        if self.use_decoder_exog_gate and self.decoder_exog_dim > 0:
            target_step = x_step_full[:, :, : self.target_dim]
            exog_step = x_step_full[:, :, self.target_dim :]
            gated_exog, exog_weights = self.decoder_exog_gate(
                exog_step.squeeze(1),
                prev_decoder_hidden[-1],
                prev_decoder_cell[-1],
            )
            x_step_processed = torch.cat([target_step.squeeze(1), gated_exog], dim=1).unsqueeze(1)
        else:
            x_step_processed = x_step_full
            exog_weights = None

        if self.use_input_feeding:
            if prev_attentional_vector is None:
                prev_attentional_vector = x_step_processed.new_zeros(batch_size, 1, self.hidden_dim_decoder)
            recurrent_input = torch.cat((x_step_processed, prev_attentional_vector), dim=2)
        else:
            recurrent_input = x_step_processed

        if self.horizon_embedding is not None:
            step_ids = torch.full(
                (batch_size,),
                int(decoder_step_idx),
                device=x_step_processed.device,
                dtype=torch.long,
            )
            recurrent_input = torch.cat(
                (recurrent_input, self.horizon_embedding(step_ids).unsqueeze(1)),
                dim=2,
            )

        if self.attention_conditioning == "previous_state":
            query_hidden = prev_decoder_hidden[-1]
            attention_weights = self.attention(query_hidden, encoder_outputs)
            context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)
            lstm_input = torch.cat((recurrent_input, context_vector), dim=2)
        else:
            lstm_input = recurrent_input

        lstm_input_norm = self.layernorm_input(lstm_input)
        decoder_output, (hidden, cell) = self.lstm(lstm_input_norm, (prev_decoder_hidden, prev_decoder_cell))

        if self.attention_conditioning == "current_state":
            query_hidden = decoder_output.squeeze(1)
            attention_weights = self.attention(query_hidden, encoder_outputs)
            context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)

        attentional_hidden = torch.tanh(
            self.attention_projection(
                torch.cat((decoder_output.squeeze(1), context_vector.squeeze(1)), dim=1)
            )
        )
        attentional_hidden = self.dropout_layer(attentional_hidden)

        if self.use_moe:
            prediction_params, gate_weights = self.fc_out(attentional_hidden)
        else:
            prediction_params = self.fc_out(attentional_hidden)
            gate_weights = None

        if self.use_wide_connection:
            prediction_params = prediction_params + self.wide_linear(x_step_full.squeeze(1))

        delta_mean, logvar = prediction_params[:, 0], prediction_params[:, 1]
        return (
            delta_mean,
            logvar,
            hidden,
            cell,
            attention_weights,
            gate_weights,
            attentional_hidden,
            exog_weights,
        )


class Seq2SeqAttention(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        decoder: DecoderWithAttention,
        fc_transform_hidden: Optional[nn.Linear],
        fc_transform_cell: Optional[nn.Linear],
        out_seq_len: int,
        decoder_input_dim_target_only: int,
        event_head: Optional[nn.Module] = None,
        residual_learning: bool = True,
        decoder_strategy: str = "autoregressive",
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.fc_transform_hidden = fc_transform_hidden
        self.fc_transform_cell = fc_transform_cell
        self.out_seq_len = int(out_seq_len)
        self.decoder_input_dim_target_only = int(decoder_input_dim_target_only)
        self.event_head = event_head
        self.residual_learning = bool(residual_learning)
        self.decoder_strategy = str(decoder_strategy or "autoregressive").lower().strip()
        if self.decoder_strategy not in {"autoregressive", "semi_direct"}:
            raise ValueError(
                "decoder_strategy must be 'autoregressive' or 'semi_direct', "
                f"got {decoder_strategy!r}"
            )
        self.latest_encoder_feature_weights: Optional[torch.Tensor] = None
        self.latest_decoder_exog_weights: Optional[torch.Tensor] = None
        self.latest_event_logits: Optional[torch.Tensor] = None

    def forward(
        self,
        encoder_input: torch.Tensor,
        decoder_input: torch.Tensor,
        target_normalized: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        batch_size = encoder_input.size(0)
        device = encoder_input.device

        encoder_outputs, hidden, cell, encoder_feature_weights = self.encoder(encoder_input)
        self.latest_encoder_feature_weights = encoder_feature_weights

        if self.fc_transform_hidden is not None and self.fc_transform_cell is not None:
            if getattr(self.encoder, "bidirectional", False):
                hidden = hidden.view(self.encoder.num_layers, 2, batch_size, self.encoder.hidden_dim)
                hidden = torch.cat((hidden[:, 0, :, :], hidden[:, 1, :, :]), dim=2)

                cell = cell.view(self.encoder.num_layers, 2, batch_size, self.encoder.hidden_dim)
                cell = torch.cat((cell[:, 0, :, :], cell[:, 1, :, :]), dim=2)

            hidden = self.fc_transform_hidden(hidden)
            cell = self.fc_transform_cell(cell)

        if self.event_head is not None:
            self.latest_event_logits = self.event_head(hidden[-1])
        else:
            self.latest_event_logits = None

        means = torch.empty(batch_size, self.out_seq_len, device=device)
        logvars = torch.empty(batch_size, self.out_seq_len, device=device)
        attn_weights_all = torch.empty(batch_size, self.out_seq_len, encoder_outputs.size(1), device=device)
        decoder_exog_weights_all = []

        current_step_input = decoder_input[:, 0, :].unsqueeze(1)
        anchor_target = current_step_input[:, 0, 0]
        last_prediction = anchor_target
        prev_attentional_vector = None

        use_tf_votes = torch.rand((batch_size, self.out_seq_len), device=device) < teacher_forcing_ratio

        for t in range(self.out_seq_len):
            (
                delta_mean,
                logvar_t,
                hidden,
                cell,
                attn_weights,
                _gate_weights,
                attentional_hidden,
                exog_weights,
            ) = self.decoder(
                current_step_input,
                hidden,
                cell,
                encoder_outputs,
                prev_attentional_vector,
                decoder_step_idx=t,
            )

            if self.residual_learning:
                residual_base = last_prediction if self.decoder_strategy == "autoregressive" else anchor_target
                step_prediction = residual_base + delta_mean
            else:
                step_prediction = delta_mean

            means[:, t] = step_prediction
            logvars[:, t] = logvar_t
            attn_weights_all[:, t] = attn_weights
            if exog_weights is not None:
                decoder_exog_weights_all.append(exog_weights)

            prev_attentional_vector = attentional_hidden.unsqueeze(1)

            if t < self.out_seq_len - 1:
                if self.decoder_strategy == "semi_direct":
                    next_val = anchor_target
                elif target_normalized is not None:
                    use_teacher_force = use_tf_votes[:, t]
                    target_t = target_normalized[:, t]
                    next_val = torch.where(use_teacher_force, target_t, step_prediction.detach())
                else:
                    next_val = step_prediction.detach()

                last_prediction = next_val
                next_exog = decoder_input[:, t + 1, self.decoder_input_dim_target_only :]
                current_step_input = torch.cat((next_val.unsqueeze(1), next_exog), dim=1).unsqueeze(1)

        if decoder_exog_weights_all:
            self.latest_decoder_exog_weights = torch.stack(decoder_exog_weights_all, dim=1)
        else:
            self.latest_decoder_exog_weights = None

        stds = torch.sqrt(torch.exp(logvars.clamp(min=-10.0, max=10.0)) + 1e-6)
        return means, stds, attn_weights_all, self.latest_event_logits


class Seq2SeqAttnScheduledLightningModule(BaseLightningModule):
    def __init__(
        self,
        encoder_input_dim,
        decoder_input_dim_target_only,
        decoder_exog_dim,
        hidden_dim_encoder,
        hidden_dim_decoder,
        num_layers,
        dropout,
        lr,
        out_seq_len,
        scheduled_sampling_params,
        bidirectional_encoder=False,
        residual_learning: bool = True,
        compile_model: bool = False,
        compile_mode: str = "reduce-overhead",
        log_attention: bool = True,
        log_attention_every_n_epochs: int = 5,
        use_moe: bool = False,
        num_experts: int = 4,
        use_wide_connection: bool = False,
        use_input_attention_encoder: bool = True,
        input_attention_hidden_dim: Optional[int] = None,
        input_attention_use_softmax: bool = True,
        input_attention_temperature: float = 1.0,
        input_attention_scale_features: bool = True,
        use_input_feeding: bool = True,
        use_decoder_exog_gate: bool = True,
        decoder_exog_gate_hidden_dim: Optional[int] = None,
        decoder_exog_gate_use_softmax: bool = True,
        decoder_exog_gate_temperature: float = 1.0,
        attention_conditioning: str = "current_state",
        attention_bias_mode: str = "none",
        attention_recency_strength: float = 0.0,
        decoder_strategy: str = "autoregressive",
        horizon_embedding_dim: int = 0,
        num_station_features: int = 0,
        station_embedding_dim: int = 0,
        station_embedding_mode: str = "replace",
        aux_event: Optional[dict] = None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        effective_bidirectional = bool(bidirectional_encoder)
        if use_input_attention_encoder and effective_bidirectional:
            warnings.warn(
                "Contextual input attention is causal and does not pair cleanly with a bidirectional encoder. "
                "Falling back to a unidirectional encoder for seq2seq_attention.",
                stacklevel=2,
            )
            effective_bidirectional = False

        if use_input_attention_encoder:
            encoder = EncoderWithInputAttention(
                encoder_input_dim,
                hidden_dim_encoder,
                num_layers,
                dropout,
                gate_hidden_dim=input_attention_hidden_dim,
                gate_use_softmax=input_attention_use_softmax,
                gate_temperature=input_attention_temperature,
                gate_scale_features=input_attention_scale_features,
                num_station_features=num_station_features,
                station_embedding_dim=station_embedding_dim,
                station_embedding_mode=station_embedding_mode,
            )
        else:
            encoder = StandardEncoder(
                encoder_input_dim,
                hidden_dim_encoder,
                num_layers,
                dropout,
                bidirectional=effective_bidirectional,
                num_station_features=num_station_features,
                station_embedding_dim=station_embedding_dim,
                station_embedding_mode=station_embedding_mode,
            )

        input_dim_decoder_step = decoder_input_dim_target_only + decoder_exog_dim
        decoder = DecoderWithAttention(
            input_dim_decoder_step=input_dim_decoder_step,
            hidden_dim_decoder=hidden_dim_decoder,
            hidden_dim_encoder=hidden_dim_encoder,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional_encoder=effective_bidirectional,
            decoder_exog_dim=decoder_exog_dim,
            use_moe=use_moe,
            num_experts=num_experts,
            use_wide_connection=use_wide_connection,
            use_input_feeding=use_input_feeding,
            use_decoder_exog_gate=use_decoder_exog_gate,
            decoder_exog_gate_hidden_dim=decoder_exog_gate_hidden_dim,
            decoder_exog_gate_use_softmax=decoder_exog_gate_use_softmax,
            decoder_exog_gate_temperature=decoder_exog_gate_temperature,
            attention_conditioning=attention_conditioning,
            attention_bias_mode=attention_bias_mode,
            attention_recency_strength=attention_recency_strength,
            decoder_strategy=decoder_strategy,
            horizon_embedding_dim=horizon_embedding_dim,
            out_seq_len=out_seq_len,
            num_station_features=num_station_features,
            station_embedding_dim=station_embedding_dim,
            station_embedding_mode=station_embedding_mode,
        )

        fc_transform_hidden = None
        fc_transform_cell = None
        encoder_hidden_dim_for_transform = hidden_dim_encoder * 2 if effective_bidirectional else hidden_dim_encoder
        if encoder_hidden_dim_for_transform != hidden_dim_decoder:
            fc_transform_hidden = nn.Linear(encoder_hidden_dim_for_transform, hidden_dim_decoder)
            fc_transform_cell = nn.Linear(encoder_hidden_dim_for_transform, hidden_dim_decoder)

        aux_event_cfg = aux_event or {}
        thresholds = aux_event_cfg.get("thresholds", []) or []
        event_head = None
        if len(thresholds) > 0:
            event_hidden_dim = int(aux_event_cfg.get("hidden_dim", max(16, hidden_dim_decoder // 2)) or max(16, hidden_dim_decoder // 2))
            event_dropout = float(aux_event_cfg.get("dropout", dropout) or dropout)
            event_head = nn.Sequential(
                nn.Linear(hidden_dim_decoder, event_hidden_dim),
                nn.ReLU(),
                nn.Dropout(event_dropout),
                nn.Linear(event_hidden_dim, len(thresholds)),
            )

        self.model = Seq2SeqAttention(
            encoder=encoder,
            decoder=decoder,
            fc_transform_hidden=fc_transform_hidden,
            fc_transform_cell=fc_transform_cell,
            out_seq_len=out_seq_len,
            decoder_input_dim_target_only=decoder_input_dim_target_only,
            event_head=event_head,
            residual_learning=residual_learning,
            decoder_strategy=decoder_strategy,
        )

        if compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, mode=compile_mode)

        self.use_scheduled_sampling = scheduled_sampling_params.get("enabled", False)
        if self.use_scheduled_sampling:
            self.teacher_forcing_scheduler = TeacherForcingScheduler(**scheduled_sampling_params)

        self.val_attention_weights_last_batch = None
        self.test_attention_weights = []
        self.latest_aux_event_logits = None

    def forward(self, batch):
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]
        means_norm, _, _, _ = self.model(encoder_input, decoder_input, teacher_forcing_ratio=0.0)
        return means_norm

    def predict_step(self, batch):
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]

        teacher_forcing_ratio = 0.0
        target_normalized = None
        if self.training:
            target_normalized = batch["target_normalized"]
            if self.use_scheduled_sampling:
                teacher_forcing_ratio = self.teacher_forcing_scheduler.get_ratio(self.current_epoch)
            else:
                teacher_forcing_ratio = 1.0

        means_norm, stds_norm, attention_weights, event_logits = self.model(
            encoder_input,
            decoder_input,
            target_normalized,
            teacher_forcing_ratio,
        )
        self.latest_aux_event_logits = event_logits

        try:
            if self.trainer and self.trainer.validating:
                log_attention = self.hparams.get("log_attention", True)
                log_every = int(self.hparams.get("log_attention_every_n_epochs", 5))
                if log_attention and log_every > 0 and self.current_epoch % log_every == 0:
                    self.val_attention_weights_last_batch = attention_weights.detach().cpu()
        except RuntimeError:
            pass

        return means_norm, stds_norm

    def on_test_start(self):
        super().on_test_start()
        self.test_attention_weights = []

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self.val_attention_weights_last_batch = None

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        log_attention = self.hparams.get("log_attention", True)
        log_every = int(self.hparams.get("log_attention_every_n_epochs", 5))
        if (
            log_attention
            and log_every > 0
            and self.current_epoch % log_every == 0
            and self.val_attention_weights_last_batch is not None
            and self.logger
            and self.trainer
        ):
            try:
                attention_sample = self.val_attention_weights_last_batch[0].numpy()
                fig, ax = plt.subplots(figsize=(8, 5))
                cax = ax.matshow(attention_sample, cmap="viridis", aspect="auto")
                fig.colorbar(cax)
                ax.set_xlabel("Encoder Timesteps (Input)")
                ax.set_ylabel("Decoder Timesteps (Output)")
                ax.set_title(f"Attention Weights - Ep {self.current_epoch}")

                run_id = self.logger.run_id
                artifact_filename = f"plots/val_attn_ep_{self.current_epoch:03d}.png"
                if hasattr(self.logger.experiment, "log_figure"):
                    self.logger.experiment.log_figure(run_id, fig, artifact_filename)
                plt.close(fig)
            except Exception:
                pass
