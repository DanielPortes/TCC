"""Linha de base sazonal usada no aprendizado residual.

A previsao final e ``baseline + correcao_da_rede``. A linha de base para o
horizonte ``h`` e a media entre o ultimo valor observado (ancora) e os valores
da janela de entrada deslocados por ``lags`` horas (ex.: 24 h e 48 h). Isto e
uma composicao de previsores ingenuos classicos (persistencia e sazonal
ingenuo; Hyndman e Athanasopoulos, 2021) e nao um metodo novo.

O calculo e identico ao ``Seq2SeqAttention._lag_ensemble_baseline`` (sem mascara
de observacao); a igualdade e verificada em ``tests/test_residual_baseline.py``.
"""
from __future__ import annotations

from typing import Iterable

import torch


def lag_ensemble_baseline(
    encoder_input: torch.Tensor,
    target_idx: int,
    out_seq_len: int,
    lags: Iterable[int] = (24, 48),
) -> torch.Tensor:
    """Retorna (batch, out_seq_len) no mesmo espaco normalizado da entrada."""
    if encoder_input.dim() != 3 or encoder_input.size(1) <= 0:
        raise ValueError("encoder_input deve ter forma (batch, tempo, atributos).")
    in_seq_len = int(encoder_input.size(1))
    target_idx = min(max(0, int(target_idx)), encoder_input.size(2) - 1)
    series = encoder_input[:, :, target_idx]
    anchor = series[:, -1]
    clean_lags = sorted({max(1, int(lag)) for lag in lags})
    baselines = []
    for step in range(int(out_seq_len)):
        candidates = [anchor]
        for lag in clean_lags:
            source_idx = in_seq_len - lag + step
            if 0 <= source_idx < in_seq_len:
                candidates.append(series[:, source_idx])
        baselines.append(torch.stack(candidates, dim=1).mean(dim=1))
    return torch.stack(baselines, dim=1)
