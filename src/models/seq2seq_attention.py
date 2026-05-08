import json
import tempfile
import warnings
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLightningModule
from .station_embedding import StationEmbeddingAdapter
from src.training.callbacks import TeacherForcingScheduler


class Attention(nn.Module):
    """Configurable additive attention over encoder timesteps."""

    def __init__(
        self,
        hidden_dim_encoder: int,
        hidden_dim_decoder: int,
        query_extra_dim: int = 0,
        bias_mode: str = "none",
        recency_strength: float = 0.0,
        seasonal_lag: int = 24,
        seasonal_strength: float = 0.0,
        seasonal_width: float = 2.0,
        num_heads: int = 1,
        score_activation: str = "softmax",
        temperature: float = 1.0,
        group_mode: str = "none",
        group_window: int = 2,
    ):
        super().__init__()
        self.hidden_dim_encoder = int(hidden_dim_encoder)
        self.hidden_dim_decoder = int(hidden_dim_decoder)
        self.query_extra_dim = max(0, int(query_extra_dim or 0))
        self.num_heads = max(1, int(num_heads or 1))
        self.attn_W_h = nn.Linear(
            self.hidden_dim_decoder + self.query_extra_dim,
            self.hidden_dim_decoder * self.num_heads,
            bias=False,
        )
        self.attn_W_s = nn.Linear(
            self.hidden_dim_encoder,
            self.hidden_dim_decoder * self.num_heads,
            bias=False,
        )
        self.attn_v = nn.Parameter(torch.empty(self.num_heads, self.hidden_dim_decoder))
        nn.init.xavier_uniform_(self.attn_v)
        self.multihead_out = (
            nn.Linear(self.hidden_dim_encoder * self.num_heads, self.hidden_dim_encoder, bias=False)
            if self.num_heads > 1
            else None
        )
        self.bias_mode = str(bias_mode or "none").lower().strip()
        self.recency_strength = float(recency_strength or 0.0)
        self.seasonal_lag = max(1, int(seasonal_lag or 24))
        self.seasonal_strength = float(seasonal_strength or 0.0)
        self.seasonal_width = max(float(seasonal_width or 2.0), 1e-3)
        self.score_activation = str(score_activation or "softmax").lower().strip()
        self.temperature = max(float(temperature or 1.0), 1e-4)
        self.group_mode = str(group_mode or "none").lower().strip()
        self.group_window = max(0, int(group_window or 0))
        self.override_mode = "none"
        if self.bias_mode not in {"none", "recency", "seasonal_lag", "recency_seasonal_lag"}:
            raise ValueError(
                "attention bias_mode must be 'none', 'recency', 'seasonal_lag' or "
                f"'recency_seasonal_lag', got {bias_mode!r}"
            )
        if self.score_activation not in {"softmax", "sigmoid"}:
            raise ValueError(
                "attention score_activation must be 'softmax' or 'sigmoid', "
                f"got {score_activation!r}"
            )
        if self.group_mode not in {"none", "lag_buckets"}:
            raise ValueError(f"attention group_mode must be 'none' or 'lag_buckets', got {group_mode!r}")

    def set_override_mode(self, mode: str = "none") -> None:
        mode = str(mode or "none").lower().strip()
        valid_modes = {"none", "learned", "uniform", "last", "recency", "lag24", "lag48", "zero_context"}
        if mode not in valid_modes:
            raise ValueError(f"attention override_mode must be one of {sorted(valid_modes)}, got {mode!r}")
        self.override_mode = "none" if mode == "learned" else mode

    def _position_bias(self, encoder_outputs: torch.Tensor) -> Optional[torch.Tensor]:
        if self.bias_mode not in {"recency", "recency_seasonal_lag"} or self.recency_strength <= 0.0:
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

    def _seasonal_lag_bias(
        self,
        encoder_outputs: torch.Tensor,
        decoder_step_idx: int,
    ) -> Optional[torch.Tensor]:
        if self.bias_mode not in {"seasonal_lag", "recency_seasonal_lag"} or self.seasonal_strength <= 0.0:
            return None
        seq_len = int(encoder_outputs.size(1))
        target_idx = seq_len - self.seasonal_lag + int(decoder_step_idx)
        if target_idx < 0 or target_idx >= seq_len:
            return None
        positions = torch.arange(seq_len, device=encoder_outputs.device, dtype=encoder_outputs.dtype)
        distance = (positions - float(target_idx)) / self.seasonal_width
        return (-0.5 * distance.pow(2) * self.seasonal_strength).unsqueeze(0)

    def forward(
        self,
        decoder_hidden_state_t: torch.Tensor,
        encoder_outputs: torch.Tensor,
        decoder_step_idx: int = 0,
        query_extra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, attention_weights = self.compute_context(
            decoder_hidden_state_t,
            encoder_outputs,
            decoder_step_idx=decoder_step_idx,
            query_extra=query_extra,
        )
        return attention_weights

    def _query_input(
        self,
        decoder_hidden_state_t: torch.Tensor,
        query_extra: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.query_extra_dim <= 0:
            return decoder_hidden_state_t
        if query_extra is None:
            query_extra = decoder_hidden_state_t.new_zeros(decoder_hidden_state_t.size(0), self.query_extra_dim)
        elif query_extra.size(1) != self.query_extra_dim:
            raise ValueError(
                f"query_extra must have dim {self.query_extra_dim}, got {query_extra.size(1)}"
            )
        return torch.cat([decoder_hidden_state_t, query_extra], dim=1)

    def _score_weights(
        self,
        decoder_hidden_state_t: torch.Tensor,
        key_values: torch.Tensor,
        decoder_step_idx: int,
        query_extra: Optional[torch.Tensor],
        apply_temporal_bias: bool,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = key_values.shape
        query_input = self._query_input(decoder_hidden_state_t, query_extra)
        query_proj = self.attn_W_h(query_input).view(batch_size, self.num_heads, self.hidden_dim_decoder)
        query_proj = query_proj.unsqueeze(2)
        key_proj = self.attn_W_s(key_values).view(batch_size, seq_len, self.num_heads, self.hidden_dim_decoder)
        key_proj = key_proj.permute(0, 2, 1, 3)
        energy = torch.tanh(query_proj + key_proj)
        attention_scores = torch.sum(energy * self.attn_v.view(1, self.num_heads, 1, -1), dim=-1)

        if apply_temporal_bias:
            position_bias = self._position_bias(key_values)
            if position_bias is not None:
                attention_scores = attention_scores + position_bias.unsqueeze(1)
            seasonal_lag_bias = self._seasonal_lag_bias(key_values, decoder_step_idx)
            if seasonal_lag_bias is not None:
                attention_scores = attention_scores + seasonal_lag_bias.unsqueeze(1)

        if self.score_activation == "sigmoid":
            gates = torch.sigmoid(attention_scores / self.temperature)
            return gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return F.softmax(attention_scores / self.temperature, dim=-1)

    def _lag_group_matrix(
        self,
        seq_len: int,
        decoder_step_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        groups = []

        def add_range(start: int, end: int) -> None:
            start = max(0, min(seq_len, int(start)))
            end = max(start + 1, min(seq_len, int(end)))
            weights = torch.zeros(seq_len, device=device, dtype=dtype)
            weights[start:end] = 1.0 / float(end - start)
            groups.append(weights)

        add_range(seq_len - 1, seq_len)
        add_range(seq_len - 6, seq_len)
        add_range(seq_len - 24, seq_len)

        aligned_24 = seq_len - self.seasonal_lag + int(decoder_step_idx)
        if 0 <= aligned_24 < seq_len:
            add_range(aligned_24 - self.group_window, aligned_24 + self.group_window + 1)

        aligned_48 = seq_len - 48 + int(decoder_step_idx)
        if 0 <= aligned_48 < seq_len:
            add_range(aligned_48 - self.group_window, aligned_48 + self.group_window + 1)

        if seq_len > 24:
            add_range(0, seq_len - 24)

        return torch.stack(groups, dim=0)

    def compute_context(
        self,
        decoder_hidden_state_t: torch.Tensor,
        encoder_outputs: torch.Tensor,
        decoder_step_idx: int = 0,
        query_extra: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.override_mode not in {"none", "learned"}:
            return self._override_context(
                encoder_outputs,
                decoder_step_idx=decoder_step_idx,
            )

        if self.group_mode == "lag_buckets":
            group_matrix = self._lag_group_matrix(
                seq_len=int(encoder_outputs.size(1)),
                decoder_step_idx=decoder_step_idx,
                device=encoder_outputs.device,
                dtype=encoder_outputs.dtype,
            )
            group_values = torch.einsum("gt,btd->bgd", group_matrix, encoder_outputs)
            group_weights = self._score_weights(
                decoder_hidden_state_t,
                group_values,
                decoder_step_idx=decoder_step_idx,
                query_extra=query_extra,
                apply_temporal_bias=False,
            )
            head_contexts = torch.einsum("bhg,bgd->bhd", group_weights, group_values)
            attention_weights = torch.einsum("bhg,gt->bht", group_weights, group_matrix).mean(dim=1)
            attention_weights = attention_weights / attention_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        else:
            weights = self._score_weights(
                decoder_hidden_state_t,
                encoder_outputs,
                decoder_step_idx=decoder_step_idx,
                query_extra=query_extra,
                apply_temporal_bias=True,
            )
            head_contexts = torch.bmm(
                weights.reshape(-1, weights.size(-1)).unsqueeze(1),
                encoder_outputs.repeat_interleave(self.num_heads, dim=0),
            ).squeeze(1)
            head_contexts = head_contexts.view(
                encoder_outputs.size(0),
                self.num_heads,
                self.hidden_dim_encoder,
            )
            attention_weights = weights.mean(dim=1)

        if self.multihead_out is not None:
            context_vector = self.multihead_out(head_contexts.reshape(head_contexts.size(0), -1))
        else:
            context_vector = head_contexts.squeeze(1)
        return context_vector.unsqueeze(1), attention_weights

    def _override_context(
        self,
        encoder_outputs: torch.Tensor,
        decoder_step_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_dim = encoder_outputs.shape
        mode = str(self.override_mode or "none").lower().strip()
        weights = encoder_outputs.new_zeros(batch_size, seq_len)

        if mode == "zero_context":
            context_vector = encoder_outputs.new_zeros(batch_size, 1, hidden_dim)
            return context_vector, weights

        if mode == "uniform":
            weights.fill_(1.0 / max(1, seq_len))
        elif mode == "last":
            weights[:, -1] = 1.0
        elif mode == "recency":
            positions = torch.linspace(
                0.0,
                1.0,
                steps=seq_len,
                device=encoder_outputs.device,
                dtype=encoder_outputs.dtype,
            )
            strength = self.recency_strength if self.recency_strength > 0.0 else 4.0
            weights = F.softmax(positions.unsqueeze(0) * strength, dim=1).repeat(batch_size, 1)
        elif mode in {"lag24", "lag48"}:
            lag = 24 if mode == "lag24" else 48
            source_idx = seq_len - lag + int(decoder_step_idx)
            if 0 <= source_idx < seq_len:
                weights[:, source_idx] = 1.0
            else:
                weights.fill_(1.0 / max(1, seq_len))
        else:
            weights.fill_(1.0 / max(1, seq_len))

        context_vector = torch.bmm(weights.unsqueeze(1), encoder_outputs)
        return context_vector, weights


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
        attention_seasonal_lag: int = 24,
        attention_seasonal_strength: float = 0.0,
        attention_seasonal_width: float = 2.0,
        attention_num_heads: int = 1,
        attention_score_activation: str = "softmax",
        attention_temperature: float = 1.0,
        attention_group_mode: str = "none",
        attention_group_window: int = 2,
        attention_query_use_horizon: bool = False,
        attention_query_use_decoder_exog: bool = False,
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
        self.attention_query_use_horizon = bool(attention_query_use_horizon)
        self.attention_query_use_decoder_exog = bool(attention_query_use_decoder_exog and self.decoder_exog_dim > 0)
        attention_query_extra_dim = 0
        if self.attention_query_use_horizon:
            attention_query_extra_dim += self.horizon_embedding_dim
        if self.attention_query_use_decoder_exog:
            attention_query_extra_dim += self.decoder_exog_dim
        self.attention = Attention(
            encoder_output_dim,
            hidden_dim_decoder,
            query_extra_dim=attention_query_extra_dim,
            bias_mode=attention_bias_mode,
            recency_strength=attention_recency_strength,
            seasonal_lag=attention_seasonal_lag,
            seasonal_strength=attention_seasonal_strength,
            seasonal_width=attention_seasonal_width,
            num_heads=attention_num_heads,
            score_activation=attention_score_activation,
            temperature=attention_temperature,
            group_mode=attention_group_mode,
            group_window=attention_group_window,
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
            horizon_embedding = self.horizon_embedding(step_ids)
            recurrent_input = torch.cat(
                (recurrent_input, horizon_embedding.unsqueeze(1)),
                dim=2,
            )
        else:
            horizon_embedding = None

        query_extra_parts = []
        if self.attention_query_use_horizon and horizon_embedding is not None:
            query_extra_parts.append(horizon_embedding)
        if self.attention_query_use_decoder_exog and self.decoder_exog_dim > 0:
            query_extra_parts.append(x_step_processed[:, 0, self.target_dim :])
        query_extra = torch.cat(query_extra_parts, dim=1) if query_extra_parts else None

        if self.attention_conditioning == "previous_state":
            query_hidden = prev_decoder_hidden[-1]
            context_vector, attention_weights = self.attention.compute_context(
                query_hidden,
                encoder_outputs,
                decoder_step_idx=decoder_step_idx,
                query_extra=query_extra,
            )
            lstm_input = torch.cat((recurrent_input, context_vector), dim=2)
        else:
            lstm_input = recurrent_input

        lstm_input_norm = self.layernorm_input(lstm_input)
        decoder_output, (hidden, cell) = self.lstm(lstm_input_norm, (prev_decoder_hidden, prev_decoder_cell))

        if self.attention_conditioning == "current_state":
            query_hidden = decoder_output.squeeze(1)
            context_vector, attention_weights = self.attention.compute_context(
                query_hidden,
                encoder_outputs,
                decoder_step_idx=decoder_step_idx,
                query_extra=query_extra,
            )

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
        residual_baseline_mode: str = "decoder",
        residual_baseline_lag: int = 24,
        residual_baseline_lags: Optional[list[int]] = None,
        target_idx_in_encoder: int = 0,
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
        self.latest_encoder_feature_weights: Optional[torch.Tensor] = None
        self.latest_decoder_exog_weights: Optional[torch.Tensor] = None
        self.latest_event_logits: Optional[torch.Tensor] = None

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

    def _residual_base_for_step(
        self,
        step: int,
        last_prediction: torch.Tensor,
        anchor_target: torch.Tensor,
        seasonal_baseline: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.residual_baseline_mode in {"seasonal_lag", "lag_ensemble"} and seasonal_baseline is not None:
            return seasonal_baseline[:, step]
        if self.residual_baseline_mode == "persistence":
            return anchor_target
        return last_prediction if self.decoder_strategy == "autoregressive" else anchor_target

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
        seasonal_baseline = None
        if self.residual_learning and self.residual_baseline_mode == "seasonal_lag":
            seasonal_baseline = self._seasonal_lag_baseline(encoder_input, anchor_target)
        elif self.residual_learning and self.residual_baseline_mode == "lag_ensemble":
            seasonal_baseline = self._lag_ensemble_baseline(encoder_input, anchor_target)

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
                residual_base = self._residual_base_for_step(
                    t,
                    last_prediction=last_prediction,
                    anchor_target=anchor_target,
                    seasonal_baseline=seasonal_baseline,
                )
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
        attention_seasonal_lag: int = 24,
        attention_seasonal_strength: float = 0.0,
        attention_seasonal_width: float = 2.0,
        attention_num_heads: int = 1,
        attention_score_activation: str = "softmax",
        attention_temperature: float = 1.0,
        attention_group_mode: str = "none",
        attention_group_window: int = 2,
        attention_query_use_horizon: bool = False,
        attention_query_use_decoder_exog: bool = False,
        decoder_strategy: str = "autoregressive",
        horizon_embedding_dim: int = 0,
        num_station_features: int = 0,
        station_embedding_dim: int = 0,
        station_embedding_mode: str = "replace",
        residual_baseline_mode: str = "decoder",
        residual_baseline_lag: int = 24,
        residual_baseline_lags: Optional[list[int]] = None,
        target_idx_in_numeric: int = 0,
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
            attention_seasonal_lag=attention_seasonal_lag,
            attention_seasonal_strength=attention_seasonal_strength,
            attention_seasonal_width=attention_seasonal_width,
            attention_num_heads=attention_num_heads,
            attention_score_activation=attention_score_activation,
            attention_temperature=attention_temperature,
            attention_group_mode=attention_group_mode,
            attention_group_window=attention_group_window,
            attention_query_use_horizon=attention_query_use_horizon,
            attention_query_use_decoder_exog=attention_query_use_decoder_exog,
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
            residual_baseline_mode=residual_baseline_mode,
            residual_baseline_lag=residual_baseline_lag,
            residual_baseline_lags=residual_baseline_lags,
            target_idx_in_encoder=target_idx_in_numeric,
        )

        if compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, mode=compile_mode)

        self.use_scheduled_sampling = scheduled_sampling_params.get("enabled", False)
        if self.use_scheduled_sampling:
            self.teacher_forcing_scheduler = TeacherForcingScheduler(**scheduled_sampling_params)

        self.val_attention_weights_last_batch = None
        self.test_attention_weights = []
        self._reset_attention_diagnostics_state()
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
            if self.trainer and self.trainer.testing:
                detached_attention = attention_weights.detach()
                self._update_attention_diagnostics(detached_attention)
                if self._should_log_attention_artifacts():
                    self.test_attention_weights.append(detached_attention.cpu())
        except RuntimeError:
            pass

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
        self._reset_attention_diagnostics_state()

    def on_test_epoch_end(self):
        super().on_test_epoch_end()
        self._log_attention_diagnostics()

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self.val_attention_weights_last_batch = None

    def _should_log_attention_artifacts(self) -> bool:
        flag = self.hparams.get("log_test_artifacts", True)
        if isinstance(flag, str):
            return flag.strip().lower() in {"1", "true", "yes", "on"}
        return bool(flag)

    def _reset_attention_diagnostics_state(self) -> None:
        self._attention_diag_sums: dict[str, float] = {}
        self._attention_diag_counts: dict[str, int] = {}

    def _add_attention_diag(self, key: str, value_sum: float, count: int) -> None:
        if count <= 0:
            return
        self._attention_diag_sums[key] = self._attention_diag_sums.get(key, 0.0) + float(value_sum)
        self._attention_diag_counts[key] = self._attention_diag_counts.get(key, 0) + int(count)

    def _update_attention_diagnostics(self, weights: torch.Tensor) -> None:
        if weights.dim() != 3 or weights.numel() == 0:
            return
        eps = 1e-8
        batch_size, horizon, seq_len = weights.shape
        count = int(batch_size * horizon)
        if count <= 0 or seq_len <= 0:
            return

        weights = weights.float()
        entropy = -(weights.clamp_min(eps) * weights.clamp_min(eps).log()).sum(dim=2)
        entropy_norm = entropy / max(float(np.log(seq_len)), eps)
        top3_mass = torch.topk(weights, k=min(3, seq_len), dim=2).values.sum(dim=2)

        self._add_attention_diag("attention_entropy_norm", float(entropy_norm.sum().item()), count)
        self._add_attention_diag("attention_max_weight", float(weights.max(dim=2).values.sum().item()), count)
        self._add_attention_diag("attention_top3_mass", float(top3_mass.sum().item()), count)
        self._add_attention_diag("attention_last_step_mass", float(weights[:, :, -1].sum().item()), count)
        self._add_attention_diag(
            "attention_last6_mass",
            float(weights[:, :, max(0, seq_len - 6) :].sum(dim=2).sum().item()),
            count,
        )

        seasonal_lag = int(self.hparams.get("attention_seasonal_lag", 24) or 24)
        seen_lags: set[int] = set()
        for lag in [seasonal_lag, 24, 48]:
            lag = int(lag)
            if lag in seen_lags:
                continue
            seen_lags.add(lag)
            masses = []
            for step in range(horizon):
                source_idx = seq_len - lag + step
                if 0 <= source_idx < seq_len:
                    masses.append(weights[:, step, source_idx])
            if masses:
                mass_tensor = torch.stack(masses, dim=1)
                self._add_attention_diag(
                    f"attention_lag{lag}_aligned_mass",
                    float(mass_tensor.sum().item()),
                    int(mass_tensor.numel()),
                )

    def _attention_diagnostics(self) -> dict[str, float]:
        if not self._attention_diag_sums:
            return {}
        diagnostics = {}
        for key, value_sum in self._attention_diag_sums.items():
            count = self._attention_diag_counts.get(key, 0)
            if count > 0:
                diagnostics[key] = float(value_sum / count)
        return diagnostics

    def _log_attention_diagnostics(self) -> None:
        diagnostics = self._attention_diagnostics()
        if not diagnostics:
            return

        metric_prefix = self._get_evaluation_metric_prefix()
        artifact_context = self._get_evaluation_artifact_context()
        batch_size = max(1, max(self._attention_diag_counts.values(), default=1))

        if self._is_trainer_attached():
            sync_dist = getattr(self.trainer, "world_size", 1) > 1
            for key, value in diagnostics.items():
                self.log(
                    f"{metric_prefix}/{key}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=sync_dist,
                    batch_size=batch_size,
                )

        if self._should_log_attention_artifacts() and self._has_mlflow_logger():
            try:
                run_id = self.logger.run_id
                with tempfile.TemporaryDirectory() as tmp_dir:
                    path = Path(tmp_dir) / "attention_diagnostics.json"
                    path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
                    self.logger.experiment.log_artifact(
                        run_id,
                        str(path),
                        artifact_path=f"{artifact_context}_outputs",
                    )
            except Exception:
                pass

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
