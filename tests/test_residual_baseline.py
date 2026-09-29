import types

import pytest
import torch

from src.models.lstm_direct import DirectLSTM
from src.models.residual import lag_ensemble_baseline
from src.models.seq2seq_attention import Seq2SeqAttention


def _encoder_input(batch=3, steps=48, feats=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, steps, feats, generator=g)


def test_baseline_matches_seq2seq_lag_ensemble_implementation():
    x = _encoder_input()
    out_len = 24
    stub = types.SimpleNamespace(
        out_seq_len=out_len,
        target_idx_in_encoder=2,
        residual_baseline_use_observed_mask=False,
        residual_baseline_lags=[24, 48],
    )
    reference = Seq2SeqAttention._lag_ensemble_baseline(stub, x, x[:, -1, 2])
    ours = lag_ensemble_baseline(x, target_idx=2, out_seq_len=out_len, lags=(24, 48))
    assert torch.allclose(reference, ours)


def test_baseline_definition_for_first_and_last_horizon():
    x = _encoder_input(batch=2, steps=48, feats=3)
    base = lag_ensemble_baseline(x, target_idx=0, out_seq_len=24, lags=(24, 48))
    series = x[:, :, 0]
    # h=1 (step 0): media(ancora, y[t-24+1 -> idx 24], y[t-48+1 -> idx 0])
    expected_first = torch.stack([series[:, -1], series[:, 24], series[:, 0]], dim=1).mean(dim=1)
    assert torch.allclose(base[:, 0], expected_first)
    # h=24 (step 23): lag 24 -> idx 47, lag 48 -> idx 23
    expected_last = torch.stack([series[:, -1], series[:, 47], series[:, 23]], dim=1).mean(dim=1)
    assert torch.allclose(base[:, 23], expected_last)


def _direct_lstm(residual: bool):
    return DirectLSTM(
        input_dim=5,
        hidden_dim=8,
        output_seq_len=24,
        num_layers=1,
        dropout=0.0,
        pooling="mean",
        use_known_future_inputs=True,
        residual_learning=residual,
        residual_baseline_lags=(24, 48),
        target_idx_in_numeric=1,
    )


def test_direct_lstm_residual_with_zero_head_returns_baseline():
    x = _encoder_input(feats=5)
    future = _encoder_input(steps=24, feats=5, seed=1)
    model = _direct_lstm(True)
    torch.nn.init.zeros_(model.output_layer.weight)
    torch.nn.init.zeros_(model.output_layer.bias)
    means, _ = model(x, future_inputs=future)
    assert torch.allclose(means, lag_ensemble_baseline(x, 1, 24, (24, 48)), atol=1e-6)


def test_direct_lstm_without_residual_is_unchanged():
    x = _encoder_input(feats=5)
    future = _encoder_input(steps=24, feats=5, seed=1)
    torch.manual_seed(0)
    plain = _direct_lstm(False)
    torch.manual_seed(0)
    residual = _direct_lstm(True)
    residual.load_state_dict(plain.state_dict())
    m_plain, _ = plain(x, future_inputs=future)
    m_res, _ = residual(x, future_inputs=future)
    assert torch.allclose(m_res - m_plain, lag_ensemble_baseline(x, 1, 24, (24, 48)), atol=1e-6)


def test_invalid_input_rank_raises():
    with pytest.raises(ValueError):
        lag_ensemble_baseline(torch.zeros(4, 48), 0, 24)
