import torch

from src.models.seq2seq_attention import Attention, Seq2SeqAttnScheduledLightningModule


BATCH_SIZE = 4
IN_SEQ_LEN = 24
OUT_SEQ_LEN = 12
ENCODER_INPUT_DIM = 17
DECODER_INPUT_DIM_TARGET_ONLY = 1
DECODER_EXOG_DIM = 8
DECODER_INPUT_DIM_FULL = DECODER_INPUT_DIM_TARGET_ONLY + DECODER_EXOG_DIM


def _build_model(**kwargs) -> Seq2SeqAttnScheduledLightningModule:
    base_kwargs = {
        "encoder_input_dim": ENCODER_INPUT_DIM,
        "decoder_input_dim_target_only": DECODER_INPUT_DIM_TARGET_ONLY,
        "decoder_exog_dim": DECODER_EXOG_DIM,
        "hidden_dim_encoder": 32,
        "hidden_dim_decoder": 32,
        "num_layers": 1,
        "dropout": 0.0,
        "lr": 1e-3,
        "out_seq_len": OUT_SEQ_LEN,
    }
    base_kwargs.update(kwargs)
    return Seq2SeqAttnScheduledLightningModule(**base_kwargs)


def test_attention_lag_group_mode_returns_timestep_diagnostics_weights():
    attention = Attention(
        hidden_dim_encoder=8,
        hidden_dim_decoder=8,
        group_mode="lag_buckets",
    )
    decoder_hidden = torch.randn(BATCH_SIZE, 8)
    encoder_outputs = torch.randn(BATCH_SIZE, 48, 8)

    context, weights = attention.compute_context(decoder_hidden, encoder_outputs, decoder_step_idx=3)

    assert context.shape == (BATCH_SIZE, 1, 8)
    assert weights.shape == (BATCH_SIZE, 48)
    assert torch.allclose(weights.sum(dim=1), torch.ones(BATCH_SIZE), atol=1e-5)


def test_attention_query_extra_changes_scores():
    attention = Attention(
        hidden_dim_encoder=8,
        hidden_dim_decoder=8,
        query_extra_dim=3,
    )
    decoder_hidden = torch.randn(BATCH_SIZE, 8)
    encoder_outputs = torch.randn(BATCH_SIZE, IN_SEQ_LEN, 8)
    query_extra_a = torch.zeros(BATCH_SIZE, 3)
    query_extra_b = torch.ones(BATCH_SIZE, 3)

    weights_a = attention(decoder_hidden, encoder_outputs, query_extra=query_extra_a)
    weights_b = attention(decoder_hidden, encoder_outputs, query_extra=query_extra_b)

    assert not torch.allclose(weights_a, weights_b)


def test_attention_override_lag24_uses_horizon_aligned_encoder_state():
    seq_len = 48
    hidden_dim = 3
    step = 5
    attention = Attention(hidden_dim_encoder=hidden_dim, hidden_dim_decoder=hidden_dim)
    attention.set_override_mode("lag24")
    encoder_outputs = torch.arange(seq_len, dtype=torch.float32).view(1, seq_len, 1).repeat(BATCH_SIZE, 1, hidden_dim)
    decoder_hidden = torch.zeros(BATCH_SIZE, hidden_dim)

    context, weights = attention.compute_context(decoder_hidden, encoder_outputs, decoder_step_idx=step)

    expected_idx = seq_len - 24 + step
    assert torch.equal(weights.argmax(dim=1), torch.full((BATCH_SIZE,), expected_idx))
    assert torch.allclose(context[:, 0, :], encoder_outputs[:, expected_idx, :])


def test_attention_override_zero_context_removes_temporal_context():
    attention = Attention(hidden_dim_encoder=8, hidden_dim_decoder=8)
    attention.set_override_mode("zero_context")
    decoder_hidden = torch.randn(BATCH_SIZE, 8)
    encoder_outputs = torch.randn(BATCH_SIZE, IN_SEQ_LEN, 8)

    context, weights = attention.compute_context(decoder_hidden, encoder_outputs)

    assert torch.equal(context, torch.zeros_like(context))
    assert torch.equal(weights, torch.zeros_like(weights))


def test_attention_diagnostics_accumulate_without_full_tensor_collection():
    model = _build_model(log_test_artifacts=False)
    weights = torch.full((BATCH_SIZE, OUT_SEQ_LEN, IN_SEQ_LEN), 1.0 / IN_SEQ_LEN)

    model.on_test_start()
    model._update_attention_diagnostics(weights)
    model._update_attention_diagnostics(weights)
    diagnostics = model._attention_diagnostics()

    assert model.test_attention_weights == []
    expected_mass = 1.0 / IN_SEQ_LEN
    assert abs(diagnostics["attention_last_step_mass"] - expected_mass) < 1e-6
    assert abs(diagnostics["attention_lag24_aligned_mass"] - expected_mass) < 1e-6


def test_seq2seq_attention_semi_direct_ignores_future_shifted_targets():
    torch.manual_seed(0)
    model = _build_model(
        decoder_strategy="semi_direct",
        horizon_embedding_dim=8,
    )
    model.eval()

    encoder_input = torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM)
    decoder_input = torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL)

    alt_decoder_input = decoder_input.clone()
    alt_decoder_input[:, 1:, 0] = torch.randn_like(alt_decoder_input[:, 1:, 0]) * 100.0

    means_ref, stds_ref = model.predict_step(
        {"encoder_input": encoder_input, "decoder_input": decoder_input}
    )
    means_alt, stds_alt = model.predict_step(
        {"encoder_input": encoder_input, "decoder_input": alt_decoder_input}
    )

    assert torch.allclose(means_ref, means_alt)
    assert torch.allclose(stds_ref, stds_alt)


def test_seq2seq_attention_reset_decoder_state_blocks_cross_horizon_exog_carryover():
    torch.manual_seed(0)
    model = _build_model(
        decoder_strategy="semi_direct",
        reset_decoder_state_each_step=True,
        horizon_embedding_dim=8,
    )
    model.eval()

    encoder_input = torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM)
    decoder_input = torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL)

    alt_decoder_input = decoder_input.clone()
    alt_decoder_input[:, 0, 1:] = alt_decoder_input[:, 0, 1:] + 100.0

    means_ref, _ = model.predict_step(
        {"encoder_input": encoder_input, "decoder_input": decoder_input}
    )
    means_alt, _ = model.predict_step(
        {"encoder_input": encoder_input, "decoder_input": alt_decoder_input}
    )

    assert not torch.allclose(means_ref[:, 0], means_alt[:, 0])
    assert torch.allclose(means_ref[:, 1:], means_alt[:, 1:], atol=1e-6)


def test_seq2seq_attention_lag_ensemble_baseline_averages_anchor_lag24_lag48():
    target_idx = 2
    model = _build_model(
        residual_learning=True,
        residual_baseline_mode="lag_ensemble",
        residual_baseline_lags=[24, 48],
        target_idx_in_numeric=target_idx,
        out_seq_len=4,
    )
    encoder_input = torch.zeros(BATCH_SIZE, 48, ENCODER_INPUT_DIM)
    target_history = torch.arange(48, dtype=torch.float32)
    encoder_input[:, :, target_idx] = target_history
    anchor = torch.full((BATCH_SIZE,), 100.0)

    baseline = model.model._lag_ensemble_baseline(encoder_input, anchor)

    expected = []
    for step in range(4):
        expected.append((100.0 + float(24 + step) + float(step)) / 3.0)
    expected_tensor = torch.tensor(expected).unsqueeze(0).expand(BATCH_SIZE, -1)
    assert torch.allclose(baseline, expected_tensor)


def test_seq2seq_attention_lag_ensemble_can_skip_imputed_lags():
    target_idx = 2
    model = _build_model(
        residual_learning=True,
        residual_baseline_mode="lag_ensemble",
        residual_baseline_lags=[24, 48],
        residual_baseline_use_observed_mask=True,
        target_idx_in_numeric=target_idx,
        out_seq_len=2,
    )
    encoder_input = torch.zeros(BATCH_SIZE, 48, ENCODER_INPUT_DIM)
    target_history = torch.arange(48, dtype=torch.float32)
    encoder_input[:, :, target_idx] = target_history
    anchor = torch.full((BATCH_SIZE,), 100.0)
    observed_mask = torch.ones(BATCH_SIZE, 48)
    observed_mask[:, -1] = 0.0
    observed_mask[:, 0] = 0.0
    observed_mask[:, 24] = 1.0
    observed_mask[:, 1] = 1.0
    observed_mask[:, 25] = 0.0

    baseline = model.model._lag_ensemble_baseline(
        encoder_input,
        anchor,
        encoder_target_observed_mask=observed_mask,
    )

    expected = torch.tensor([24.0, 1.0]).unsqueeze(0).expand(BATCH_SIZE, -1)
    assert torch.allclose(baseline, expected)


import pytest


@pytest.mark.parametrize("option, value", [
    ("use_moe", True), ("attention_num_heads", 2), ("attention_score_type", "dot"), ("attention_bias_mode", "recency"),
    ("attention_local_window", 4), ("attention_guidance_weight", 0.1), ("input_attention_mode", "darnn"),
    ("use_decoder_exog_gate", True), ("decoder_strategy", "autoregressive"), ("bidirectional_encoder", True),
    ("attention_conditioning", "previous_state"),
])
def test_removed_options_fail_loudly_instead_of_being_ignored(option, value):
    with pytest.raises(ValueError, match="removidas"):
        _build_model(**{option: value})


def test_removed_multitarget_head_is_rejected():
    with pytest.raises(ValueError, match="removidas"):
        _build_model(multi_target_aux={"enabled": True})
