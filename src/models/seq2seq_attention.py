"""Seq2Seq com atencao (codificador LSTM com atencao de entrada e decodificador com atencao temporal).

Versao enxuta para o protocolo do TCC. Implementa apenas o que ``scripts/thesis/protocol.py`` exercita:

* codificador LSTM causal com selecao contextual de atributos (``ContextualFeatureGate``, inspirada na
  atencao de entrada do DA-RNN, Qin et al., 2017, e na selecao de variaveis do TFT, Lim et al., 2021);
* decodificador LSTM *semidireto*: cada horizonte recebe a ultima observacao e as exogenas conhecidas do
  horizonte (sem realimentar previsoes; equivalente a uma estrategia direta com estado recorrente);
* atencao aditiva de Bahdanau et al. (2015), cabeca unica, com o estado de saida do decodificador como
  consulta (atencao "global" de Luong et al., 2015), opcionalmente sobre faixas de defasagem
  (``attention_group_mode=lag_buckets``) e com consulta condicionada ao horizonte e as exogenas;
* conexao larga linear (Cheng et al., 2016), *input feeding* opcional (Luong et al., 2015), reinicio do
  estado por horizonte, aprendizado residual sobre a linha de base de defasagens e cabeca auxiliar de evento.

Opcoes de campanhas exploratorias antigas (MoE, atencao multi-cabeca/dot/general/local, vieses de
recencia, atencao guiada, DA-RNN, portao de exogenas, modo autorregressivo com *scheduled sampling*,
multialvo, codificador bidirecional) foram removidas; configurar qualquer uma delas agora levanta erro
em vez de ser ignorada. O codigo removido esta na tag Git ``legacy-exploratory-campaigns``. A equivalencia
com a versao anterior e verificada por ``tests/test_seq2seq_golden.py`` e a corretude da atencao por
``tests/test_reference_implementations.py``.
"""
import json
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLightningModule

# Opcoes removidas -> unico valor aceito (o padrao inerte). Qualquer outro valor levanta erro.
REMOVED_OPTIONS = {
    "bidirectional_encoder": False,
    "use_moe": False,
    "input_attention_mode": "contextual",
    "attention_conditioning": "current_state",
    "attention_bias_mode": "none",
    "attention_recency_strength": 0.0,
    "attention_seasonal_strength": 0.0,
    "attention_num_heads": 1,
    "attention_score_type": "additive",
    "attention_score_activation": "softmax",
    "attention_temperature": 1.0,
    "attention_local_window": 0,
    "attention_local_center": "none",
    "attention_projection_activation": "tanh",
    "attention_guidance_weight": 0.0,
    "attention_guidance_mode": "none",
    "use_decoder_exog_gate": False,
    "station_embedding_dim": 0,
    "decoder_strategy": "semi_direct",
}


def _reject_removed_options(options: dict) -> None:
    bad = {k: options[k] for k, allowed in REMOVED_OPTIONS.items()
           if k in options and options[k] is not None and options[k] != allowed}
    aux = options.get("multi_target_aux") or {}
    if bool(aux.get("enabled", False)):
        bad["multi_target_aux.enabled"] = True
    if bad:
        raise ValueError(
            "Opcoes removidas do Seq2Seq com atencao (ver tag legacy-exploratory-campaigns): "
            + ", ".join(f"{k}={v!r} (aceito: {REMOVED_OPTIONS.get(k, False)!r})" for k, v in bad.items())
        )


class Attention(nn.Module):
    """Atencao aditiva de Bahdanau et al. (2015): e_j = v^T tanh(W q + U h_j), alpha = softmax(e), c = sum_j alpha_j h_j.

    Com ``group_mode="lag_buckets"`` a atencao e calculada sobre 6 faixas de defasagem (ultima hora, ultimas 6 h,
    ultimas 24 h, mesma hora de ontem, mesma hora de anteontem e o restante), cada faixa resumida pela media dos
    estados do codificador. Os modos ``override`` substituem os pesos aprendidos (contraprova, Jain e Wallace, 2019).
    """

    SEASONAL_LAG = 24

    def __init__(
        self,
        hidden_dim_encoder: int,
        hidden_dim_decoder: int,
        query_extra_dim: int = 0,
        group_mode: str = "none",
        group_window: int = 2,
        decoder_horizon: int = 1,
    ):
        super().__init__()
        self.hidden_dim_encoder = int(hidden_dim_encoder)
        self.hidden_dim_decoder = int(hidden_dim_decoder)
        self.query_extra_dim = max(0, int(query_extra_dim or 0))
        self.attn_W_h = nn.Linear(self.hidden_dim_decoder + self.query_extra_dim, self.hidden_dim_decoder, bias=False)
        self.attn_W_s = nn.Linear(self.hidden_dim_encoder, self.hidden_dim_decoder, bias=False)
        self.attn_v = nn.Parameter(torch.empty(1, self.hidden_dim_decoder))
        nn.init.xavier_uniform_(self.attn_v)
        self.group_mode = str(group_mode or "none").lower().strip()
        if self.group_mode not in {"none", "lag_buckets"}:
            raise ValueError(f"attention group_mode must be 'none' or 'lag_buckets', got {group_mode!r}")
        self.group_window = max(0, int(group_window or 0))
        self.decoder_horizon = max(1, int(decoder_horizon or 1))
        self.override_mode = "none"

    def set_override_mode(self, mode: str = "none") -> None:
        mode = str(mode or "none").lower().strip()
        valid_modes = {"none", "learned", "uniform", "bucket_uniform", "last", "lag24", "lag48", "zero_context"}
        if mode not in valid_modes:
            raise ValueError(f"attention override_mode must be one of {sorted(valid_modes)}, got {mode!r}")
        self.override_mode = "none" if mode == "learned" else mode

    def forward(self, decoder_hidden_state_t, encoder_outputs, decoder_step_idx: int = 0, query_extra=None):
        return self.compute_context(decoder_hidden_state_t, encoder_outputs, decoder_step_idx, query_extra)[1]

    def _query_input(self, decoder_hidden_state_t: torch.Tensor, query_extra: Optional[torch.Tensor]) -> torch.Tensor:
        if self.query_extra_dim <= 0:
            return decoder_hidden_state_t
        if query_extra is None:
            query_extra = decoder_hidden_state_t.new_zeros(decoder_hidden_state_t.size(0), self.query_extra_dim)
        elif query_extra.size(1) != self.query_extra_dim:
            raise ValueError(f"query_extra must have dim {self.query_extra_dim}, got {query_extra.size(1)}")
        return torch.cat([decoder_hidden_state_t, query_extra], dim=1)

    def _score_weights(self, decoder_hidden_state_t: torch.Tensor, key_values: torch.Tensor,
                       query_extra: Optional[torch.Tensor]) -> torch.Tensor:
        """Pesos softmax (B, K) sobre as K chaves."""
        query = self.attn_W_h(self._query_input(decoder_hidden_state_t, query_extra)).unsqueeze(1)
        energy = torch.tanh(query + self.attn_W_s(key_values))
        scores = torch.sum(energy * self.attn_v.view(1, 1, -1), dim=-1)
        return F.softmax(scores, dim=-1)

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

        aligned_24 = seq_len - self.SEASONAL_LAG + int(decoder_step_idx)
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
            return self._override_context(encoder_outputs, decoder_step_idx=decoder_step_idx)

        if self.group_mode == "lag_buckets":
            group_matrix = self._lag_group_matrix(
                seq_len=int(encoder_outputs.size(1)),
                decoder_step_idx=decoder_step_idx,
                device=encoder_outputs.device,
                dtype=encoder_outputs.dtype,
            )
            group_values = torch.einsum("gt,btd->bgd", group_matrix, encoder_outputs)
            group_weights = self._score_weights(decoder_hidden_state_t, group_values, query_extra)
            context_vector = torch.einsum("bg,bgd->bd", group_weights, group_values)
            attention_weights = torch.einsum("bg,gt->bt", group_weights, group_matrix)
            attention_weights = attention_weights / attention_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        else:
            attention_weights = self._score_weights(decoder_hidden_state_t, encoder_outputs, query_extra)
            context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context_vector.unsqueeze(1), attention_weights

    def _override_context(self, encoder_outputs: torch.Tensor, decoder_step_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_dim = encoder_outputs.shape
        mode = str(self.override_mode or "none").lower().strip()
        weights = encoder_outputs.new_zeros(batch_size, seq_len)

        if mode == "zero_context":
            return encoder_outputs.new_zeros(batch_size, 1, hidden_dim), weights
        if mode == "uniform":
            weights.fill_(1.0 / max(1, seq_len))
        elif mode == "bucket_uniform":
            # referencia estrutural do modo lag_buckets: mesmo peso em cada faixa (a estrutura ja e nao uniforme por posicao)
            if self.group_mode != "lag_buckets":
                raise ValueError("bucket_uniform exige attention_group_mode='lag_buckets'.")
            group_matrix = self._lag_group_matrix(seq_len, int(decoder_step_idx), encoder_outputs.device, encoder_outputs.dtype)
            weights = group_matrix.mean(dim=0).unsqueeze(0).expand(batch_size, -1).contiguous()
        elif mode == "last":
            weights[:, -1] = 1.0
        elif mode in {"lag24", "lag48"}:
            lag = 24 if mode == "lag24" else 48
            source_idx = seq_len - lag + int(decoder_step_idx)
            if 0 <= source_idx < seq_len:
                weights[:, source_idx] = 1.0
            else:
                weights.fill_(1.0 / max(1, seq_len))
        else:
            weights.fill_(1.0 / max(1, seq_len))
        return torch.bmm(weights.unsqueeze(1), encoder_outputs), weights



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


class EncoderWithInputAttention(nn.Module):
    """Codificador LSTM causal com selecao contextual de atributos a cada passo (unidirecional)."""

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
    ):
        super().__init__()
        self.bidirectional = False
        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.layernorm = nn.LayerNorm(input_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.input_gate = ContextualFeatureGate(
            feature_dim=input_dim,
            context_dim=hidden_dim,
            hidden_dim=gate_hidden_dim,
            use_cell_state=True,
            use_softmax=gate_use_softmax,
            temperature=gate_temperature,
            scale_features=gate_scale_features,
        )
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.dtype == torch.float64:
            x = x.float()
        x_norm = self.layernorm(x)
        batch_size, seq_len, _ = x_norm.shape
        hidden = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x_norm.device, dtype=x_norm.dtype)
        cell = torch.zeros_like(hidden)
        encoder_outputs, feature_weights = [], []

        self.lstm.flatten_parameters()
        for t in range(seq_len):
            gated_x_t, gate_weights_t = self.input_gate(x_norm[:, t, :], hidden[-1], cell[-1])
            gated_x_t = self.input_dropout(gated_x_t)
            out_t, (hidden, cell) = self.lstm(gated_x_t.unsqueeze(1), (hidden, cell))
            encoder_outputs.append(out_t)
            feature_weights.append(gate_weights_t)

        return torch.cat(encoder_outputs, dim=1), hidden, cell, torch.stack(feature_weights, dim=1)


class DecoderWithAttention(nn.Module):
    """Passo do decodificador: LSTM -> atencao (estado atual como consulta) -> projecao -> (media, log-variancia)."""

    def __init__(
        self,
        input_dim_decoder_step: int,
        hidden_dim_decoder: int,
        hidden_dim_encoder: int,
        num_layers: int,
        dropout: float,
        decoder_exog_dim: int = 0,
        use_wide_connection: bool = False,
        use_input_feeding: bool = True,
        attention_group_mode: str = "none",
        attention_group_window: int = 2,
        attention_query_use_horizon: bool = False,
        attention_query_use_decoder_exog: bool = False,
        horizon_embedding_dim: int = 0,
        out_seq_len: int = 1,
    ):
        super().__init__()
        self.hidden_dim_decoder = int(hidden_dim_decoder)
        self.decoder_exog_dim = int(decoder_exog_dim)
        self.target_dim = int(input_dim_decoder_step - decoder_exog_dim)
        self.use_input_feeding = bool(use_input_feeding)
        self.use_wide_connection = bool(use_wide_connection)
        self.horizon_embedding_dim = max(0, int(horizon_embedding_dim or 0))
        self.attention_query_use_horizon = bool(attention_query_use_horizon)
        self.attention_query_use_decoder_exog = bool(attention_query_use_decoder_exog and self.decoder_exog_dim > 0)
        attention_query_extra_dim = 0
        if self.attention_query_use_horizon:
            attention_query_extra_dim += self.horizon_embedding_dim
        if self.attention_query_use_decoder_exog:
            attention_query_extra_dim += self.decoder_exog_dim
        self.attention = Attention(
            hidden_dim_encoder,
            hidden_dim_decoder,
            query_extra_dim=attention_query_extra_dim,
            group_mode=attention_group_mode,
            group_window=attention_group_window,
            decoder_horizon=out_seq_len,
        )
        self.horizon_embedding = None
        if self.horizon_embedding_dim > 0:
            self.horizon_embedding = nn.Embedding(max(1, int(out_seq_len)), self.horizon_embedding_dim)

        input_feeding_dim = hidden_dim_decoder if self.use_input_feeding else 0
        lstm_input_dim = input_dim_decoder_step + input_feeding_dim + self.horizon_embedding_dim
        self.layernorm_input = nn.LayerNorm(lstm_input_dim)
        self.lstm = nn.LSTM(
            lstm_input_dim,
            hidden_dim_decoder,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention_projection = nn.Linear(hidden_dim_decoder + hidden_dim_encoder, hidden_dim_decoder)
        self.dropout_layer = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim_decoder, 2)
        if self.use_wide_connection:
            self.wide_linear = nn.Linear(input_dim_decoder_step, 2)

    def forward(
        self,
        x_step_full: torch.Tensor,
        prev_decoder_hidden: torch.Tensor,
        prev_decoder_cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
        prev_attentional_vector: Optional[torch.Tensor] = None,
        decoder_step_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_step_full.dtype == torch.float64:
            x_step_full = x_step_full.float()
        batch_size = x_step_full.size(0)

        if self.use_input_feeding:
            if prev_attentional_vector is None:
                prev_attentional_vector = x_step_full.new_zeros(batch_size, 1, self.hidden_dim_decoder)
            recurrent_input = torch.cat((x_step_full, prev_attentional_vector), dim=2)
        else:
            recurrent_input = x_step_full

        horizon_embedding = None
        if self.horizon_embedding is not None:
            step_ids = torch.full((batch_size,), int(decoder_step_idx), device=x_step_full.device, dtype=torch.long)
            horizon_embedding = self.horizon_embedding(step_ids)
            recurrent_input = torch.cat((recurrent_input, horizon_embedding.unsqueeze(1)), dim=2)

        query_extra_parts = []
        if self.attention_query_use_horizon and horizon_embedding is not None:
            query_extra_parts.append(horizon_embedding)
        if self.attention_query_use_decoder_exog and self.decoder_exog_dim > 0:
            query_extra_parts.append(x_step_full[:, 0, self.target_dim:])
        query_extra = torch.cat(query_extra_parts, dim=1) if query_extra_parts else None

        lstm_input_norm = self.layernorm_input(recurrent_input)
        decoder_output, (hidden, cell) = self.lstm(lstm_input_norm, (prev_decoder_hidden, prev_decoder_cell))
        context_vector, attention_weights = self.attention.compute_context(
            decoder_output.squeeze(1), encoder_outputs, decoder_step_idx=decoder_step_idx, query_extra=query_extra)

        attentional_hidden = torch.tanh(
            self.attention_projection(torch.cat((decoder_output.squeeze(1), context_vector.squeeze(1)), dim=1)))
        attentional_hidden = self.dropout_layer(attentional_hidden)

        prediction_params = self.fc_out(attentional_hidden)
        if self.use_wide_connection:
            prediction_params = prediction_params + self.wide_linear(x_step_full.squeeze(1))
        return (prediction_params[:, 0], prediction_params[:, 1], hidden, cell, attention_weights, attentional_hidden)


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
        residual_learning: bool = False,
        residual_baseline_lags: Optional[list[int]] = None,
        residual_baseline_use_observed_mask: bool = False,
        reset_decoder_state_each_step: bool = False,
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
        raw_lags = residual_baseline_lags if residual_baseline_lags is not None else [24, 48]
        self.residual_baseline_lags = sorted({max(1, int(lag)) for lag in raw_lags if lag is not None}) or [24]
        self.target_idx_in_encoder = max(0, int(target_idx_in_encoder or 0))
        self.residual_baseline_use_observed_mask = bool(residual_baseline_use_observed_mask)
        self.reset_decoder_state_each_step = bool(reset_decoder_state_each_step)
        self.latest_encoder_feature_weights: Optional[torch.Tensor] = None
        self.latest_event_logits: Optional[torch.Tensor] = None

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
        encoder_input: torch.Tensor,
        decoder_input: torch.Tensor,
        encoder_target_observed_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Previsao semidireta: o passo t recebe a ultima observacao e as exogenas conhecidas do horizonte t."""
        batch_size = encoder_input.size(0)
        device = encoder_input.device

        encoder_outputs, hidden, cell, encoder_feature_weights = self.encoder(encoder_input)
        self.latest_encoder_feature_weights = encoder_feature_weights
        if self.fc_transform_hidden is not None and self.fc_transform_cell is not None:
            hidden = self.fc_transform_hidden(hidden)
            cell = self.fc_transform_cell(cell)
        initial_hidden, initial_cell = hidden, cell

        self.latest_event_logits = self.event_head(hidden[-1]) if self.event_head is not None else None

        means = torch.empty(batch_size, self.out_seq_len, device=device)
        logvars = torch.empty(batch_size, self.out_seq_len, device=device)
        attn_weights_all = torch.empty(batch_size, self.out_seq_len, encoder_outputs.size(1), device=device)

        anchor_target = decoder_input[:, 0, 0]
        exog_start = self.decoder_input_dim_target_only
        lag_baseline = None
        if self.residual_learning:
            lag_baseline = self._lag_ensemble_baseline(
                encoder_input, anchor_target, encoder_target_observed_mask=encoder_target_observed_mask)

        prev_attentional_vector = None
        for t in range(self.out_seq_len):
            step_input = torch.cat((anchor_target.unsqueeze(1), decoder_input[:, t, exog_start:]), dim=1).unsqueeze(1)
            delta_mean, logvar_t, next_hidden, next_cell, attn_weights, attentional_hidden = self.decoder(
                step_input,
                initial_hidden if self.reset_decoder_state_each_step else hidden,
                initial_cell if self.reset_decoder_state_each_step else cell,
                encoder_outputs,
                None if self.reset_decoder_state_each_step else prev_attentional_vector,
                decoder_step_idx=t,
            )
            means[:, t] = lag_baseline[:, t] + delta_mean if lag_baseline is not None else delta_mean
            logvars[:, t] = logvar_t
            attn_weights_all[:, t] = attn_weights
            if not self.reset_decoder_state_each_step:
                hidden, cell = next_hidden, next_cell
                prev_attentional_vector = attentional_hidden.unsqueeze(1)

        stds = torch.sqrt(torch.exp(logvars.clamp(min=-10.0, max=10.0)) + 1e-6)
        return means, stds, attn_weights_all, self.latest_event_logits


class Seq2SeqAttnScheduledLightningModule(BaseLightningModule):
    """Modulo Lightning do Seq2Seq com atencao (o nome antigo e mantido por compatibilidade com checkpoints)."""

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
        residual_learning: bool = False,
        compile_model: bool = False,
        compile_mode: str = "reduce-overhead",
        log_attention: bool = True,
        log_attention_every_n_epochs: int = 5,
        use_wide_connection: bool = False,
        use_input_attention_encoder: bool = True,
        input_attention_hidden_dim: Optional[int] = None,
        input_attention_use_softmax: bool = True,
        input_attention_temperature: float = 1.0,
        input_attention_scale_features: bool = True,
        use_input_feeding: bool = True,
        attention_group_mode: str = "none",
        attention_group_window: int = 2,
        attention_query_use_horizon: bool = False,
        attention_query_use_decoder_exog: bool = False,
        horizon_embedding_dim: int = 0,
        residual_baseline_mode: str = "lag_ensemble",
        residual_baseline_lags: Optional[list[int]] = None,
        residual_baseline_use_observed_mask: bool = False,
        reset_decoder_state_each_step: bool = False,
        target_idx_in_numeric: int = 0,
        aux_event: Optional[dict] = None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        _reject_removed_options(kwargs)
        if not use_input_attention_encoder:
            raise ValueError("Opcao removida: use_input_attention_encoder=False (codificador padrao sem selecao de atributos).")
        if residual_learning and residual_baseline_mode != "lag_ensemble":
            raise ValueError("Opcao removida: com residual_learning so existe residual_baseline_mode='lag_ensemble'.")

        encoder = EncoderWithInputAttention(
            encoder_input_dim,
            hidden_dim_encoder,
            num_layers,
            dropout,
            gate_hidden_dim=input_attention_hidden_dim,
            gate_use_softmax=input_attention_use_softmax,
            gate_temperature=input_attention_temperature,
            gate_scale_features=input_attention_scale_features,
        )
        decoder = DecoderWithAttention(
            input_dim_decoder_step=decoder_input_dim_target_only + decoder_exog_dim,
            hidden_dim_decoder=hidden_dim_decoder,
            hidden_dim_encoder=hidden_dim_encoder,
            num_layers=num_layers,
            dropout=dropout,
            decoder_exog_dim=decoder_exog_dim,
            use_wide_connection=use_wide_connection,
            use_input_feeding=use_input_feeding,
            attention_group_mode=attention_group_mode,
            attention_group_window=attention_group_window,
            attention_query_use_horizon=attention_query_use_horizon,
            attention_query_use_decoder_exog=attention_query_use_decoder_exog,
            horizon_embedding_dim=horizon_embedding_dim,
            out_seq_len=out_seq_len,
        )

        fc_transform_hidden = fc_transform_cell = None
        if hidden_dim_encoder != hidden_dim_decoder:
            fc_transform_hidden = nn.Linear(hidden_dim_encoder, hidden_dim_decoder)
            fc_transform_cell = nn.Linear(hidden_dim_encoder, hidden_dim_decoder)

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
            residual_baseline_lags=residual_baseline_lags,
            residual_baseline_use_observed_mask=residual_baseline_use_observed_mask,
            reset_decoder_state_each_step=reset_decoder_state_each_step,
            target_idx_in_encoder=target_idx_in_numeric,
        )
        if compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, mode=compile_mode)

        self.val_attention_weights_last_batch = None
        self.test_attention_weights = []
        self.latest_attention_weights: Optional[torch.Tensor] = None
        self._reset_attention_diagnostics_state()
        self.latest_aux_event_logits = None

    def forward(self, batch):
        means_norm, _, _, _ = self.model(
            batch["encoder_input"], batch["decoder_input"],
            encoder_target_observed_mask=batch.get("encoder_target_observed_mask"))
        return means_norm

    def predict_step(self, batch):
        means_norm, stds_norm, attention_weights, event_logits = self.model(
            batch["encoder_input"], batch["decoder_input"],
            encoder_target_observed_mask=batch.get("encoder_target_observed_mask"))
        self.latest_aux_event_logits = event_logits
        self.latest_attention_weights = attention_weights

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

        seasonal_lag = 24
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
