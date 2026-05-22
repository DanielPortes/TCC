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
        "scheduled_sampling_params": {"enabled": False},
    }
    base_kwargs.update(kwargs)
    return Seq2SeqAttnScheduledLightningModule(**base_kwargs)


def test_seq2seq_attention_recency_bias_smoke():
    model = _build_model(
        attention_bias_mode="recency",
        attention_recency_strength=0.75,
        attention_conditioning="previous_state",
    )
    batch = {
        "encoder_input": torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM),
        "decoder_input": torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL),
    }

    model.eval()
    means, stds = model.predict_step(batch)

    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert stds.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_attention_seasonal_lag_bias_targets_horizon_aligned_step():
    seq_len = 48
    lag = 24
    step = 7
    attention = Attention(
        hidden_dim_encoder=8,
        hidden_dim_decoder=8,
        bias_mode="seasonal_lag",
        seasonal_lag=lag,
        seasonal_strength=4.0,
        seasonal_width=1.0,
    )
    for param in attention.parameters():
        param.data.zero_()

    decoder_hidden = torch.zeros(BATCH_SIZE, 8)
    encoder_outputs = torch.zeros(BATCH_SIZE, seq_len, 8)
    weights = attention(decoder_hidden, encoder_outputs, decoder_step_idx=step)

    expected_idx = seq_len - lag + step
    assert torch.equal(weights.argmax(dim=1), torch.full((BATCH_SIZE,), expected_idx))


def test_attention_multihead_context_keeps_public_weight_shape():
    attention = Attention(
        hidden_dim_encoder=8,
        hidden_dim_decoder=8,
        num_heads=4,
    )
    decoder_hidden = torch.randn(BATCH_SIZE, 8)
    encoder_outputs = torch.randn(BATCH_SIZE, IN_SEQ_LEN, 8)

    context, weights = attention.compute_context(decoder_hidden, encoder_outputs)

    assert context.shape == (BATCH_SIZE, 1, 8)
    assert weights.shape == (BATCH_SIZE, IN_SEQ_LEN)
    assert torch.allclose(weights.sum(dim=1), torch.ones(BATCH_SIZE), atol=1e-5)


def test_attention_temporal_sigmoid_gates_are_normalized_for_context():
    attention = Attention(
        hidden_dim_encoder=8,
        hidden_dim_decoder=8,
        score_activation="sigmoid",
    )
    decoder_hidden = torch.randn(BATCH_SIZE, 8)
    encoder_outputs = torch.randn(BATCH_SIZE, IN_SEQ_LEN, 8)

    weights = attention(decoder_hidden, encoder_outputs)

    assert weights.shape == (BATCH_SIZE, IN_SEQ_LEN)
    assert torch.all(weights >= 0.0)
    assert torch.allclose(weights.sum(dim=1), torch.ones(BATCH_SIZE), atol=1e-5)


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


def test_seq2seq_attention_projection_activation_is_configurable():
    model = _build_model(attention_projection_activation="gelu")
    batch = {
        "encoder_input": torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM),
        "decoder_input": torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL),
    }

    model.eval()
    means, stds = model.predict_step(batch)

    assert model.model.decoder.attention_projection_activation == "gelu"
    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert stds.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_seq2seq_attention_rejects_unknown_projection_activation():
    try:
        _build_model(attention_projection_activation="swish_typo")
    except ValueError as exc:
        assert "activation" in str(exc)
    else:
        raise AssertionError("Expected invalid activation to raise ValueError")


def test_luong_dot_attention_prefers_matching_encoder_state():
    attention = Attention(
        hidden_dim_encoder=3,
        hidden_dim_decoder=3,
        score_type="dot",
    )
    encoder_outputs = torch.eye(3).unsqueeze(0).repeat(BATCH_SIZE, 1, 1)
    decoder_hidden = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32).repeat(BATCH_SIZE, 1)

    weights = attention(decoder_hidden, encoder_outputs)

    assert torch.equal(weights.argmax(dim=1), torch.full((BATCH_SIZE,), 1))


def test_luong_general_attention_shape_and_normalization():
    attention = Attention(
        hidden_dim_encoder=5,
        hidden_dim_decoder=3,
        score_type="general",
    )
    decoder_hidden = torch.randn(BATCH_SIZE, 3)
    encoder_outputs = torch.randn(BATCH_SIZE, IN_SEQ_LEN, 5)

    context, weights = attention.compute_context(decoder_hidden, encoder_outputs)

    assert context.shape == (BATCH_SIZE, 1, 5)
    assert weights.shape == (BATCH_SIZE, IN_SEQ_LEN)
    assert torch.allclose(weights.sum(dim=1), torch.ones(BATCH_SIZE), atol=1e-5)


def test_luong_local_attention_masks_outside_formal_window():
    seq_len = 48
    step = 4
    window = 2
    attention = Attention(
        hidden_dim_encoder=4,
        hidden_dim_decoder=4,
        score_type="general",
        seasonal_lag=24,
        local_window=window,
        local_center="seasonal_lag",
    )
    decoder_hidden = torch.randn(BATCH_SIZE, 4)
    encoder_outputs = torch.randn(BATCH_SIZE, seq_len, 4)

    weights = attention(decoder_hidden, encoder_outputs, decoder_step_idx=step)

    center = seq_len - 24 + step
    allowed = torch.zeros(seq_len, dtype=torch.bool)
    allowed[center - window : center + window + 1] = True
    assert torch.all(weights[:, ~allowed] < 1e-6)
    assert torch.allclose(weights.sum(dim=1), torch.ones(BATCH_SIZE), atol=1e-5)


def test_darnn_input_attention_uses_full_feature_series():
    torch.manual_seed(0)
    model = _build_model(
        use_input_attention_encoder=True,
        input_attention_mode="darnn",
        encoder_seq_len=IN_SEQ_LEN,
        input_attention_hidden_dim=16,
    )
    batch = {
        "encoder_input": torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM),
        "decoder_input": torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL),
    }

    model.eval()
    means, stds = model.predict_step(batch)
    feature_weights = model.model.latest_encoder_feature_weights

    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert stds.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert feature_weights.shape == (BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM)
    assert torch.allclose(feature_weights.sum(dim=2), torch.ones(BATCH_SIZE, IN_SEQ_LEN), atol=1e-5)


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


def test_attention_guidance_target_mixes_recency_lag24_and_lag48():
    seq_len = 48
    horizon = 24
    model = _build_model(
        out_seq_len=horizon,
        attention_guidance_weight=0.1,
        attention_guidance_mode="recency_lag_mixture",
        attention_guidance_recency_weight=1.0,
        attention_guidance_lag24_weight=1.0,
        attention_guidance_lag48_weight=1.0,
        attention_guidance_recency_tau=4.0,
        attention_guidance_lag_width=1.0,
    )
    weights = torch.full((BATCH_SIZE, horizon, seq_len), 1.0 / seq_len)

    target = model._build_attention_guidance_target(weights)

    assert target.shape == (BATCH_SIZE, horizon, seq_len)
    assert torch.allclose(target.sum(dim=-1), torch.ones(BATCH_SIZE, horizon), atol=1e-5)
    assert target[0, 0, seq_len - 24] > 1.0 / seq_len
    assert target[0, 0, seq_len - 48] > 1.0 / seq_len
    assert target[0, 0, -1] > 1.0 / seq_len


def test_attention_guidance_loss_is_near_zero_for_matching_target():
    seq_len = 48
    horizon = 24
    model = _build_model(
        out_seq_len=horizon,
        attention_guidance_weight=0.2,
        attention_guidance_mode="recency_lag_mixture",
        attention_guidance_loss="kl",
    )
    uniform = torch.full((BATCH_SIZE, horizon, seq_len), 1.0 / seq_len)
    target = model._build_attention_guidance_target(uniform)
    loss_mask = torch.ones(BATCH_SIZE, horizon, dtype=torch.bool)

    matching_loss, _ = model._compute_attention_guidance_loss(target, loss_mask)
    uniform_loss, metrics = model._compute_attention_guidance_loss(uniform, loss_mask)

    assert matching_loss is not None
    assert uniform_loss is not None
    assert matching_loss.item() < 1e-5
    assert uniform_loss.item() > matching_loss.item()
    assert "attention_guidance_loss" in metrics


def test_seq2seq_attention_semi_direct_ignores_future_shifted_targets():
    torch.manual_seed(0)
    model = _build_model(
        attention_conditioning="previous_state",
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


def test_seq2seq_attention_seasonal_residual_baseline_uses_encoder_lag():
    target_idx = 3
    lag = OUT_SEQ_LEN
    model = _build_model(
        residual_learning=True,
        residual_baseline_mode="seasonal_lag",
        residual_baseline_lag=lag,
        target_idx_in_numeric=target_idx,
    )

    encoder_input = torch.zeros(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM)
    target_history = torch.arange(IN_SEQ_LEN, dtype=torch.float32)
    encoder_input[:, :, target_idx] = target_history
    anchor = torch.full((BATCH_SIZE,), -7.0)

    baseline = model.model._seasonal_lag_baseline(encoder_input, anchor)

    expected = target_history[IN_SEQ_LEN - lag : IN_SEQ_LEN].unsqueeze(0).expand(BATCH_SIZE, -1)
    assert torch.allclose(baseline, expected)


def test_seq2seq_attention_persistence_residual_baseline_uses_anchor():
    model = _build_model(
        residual_learning=True,
        residual_baseline_mode="persistence",
    )
    last_prediction = torch.full((BATCH_SIZE,), 12.0)
    anchor = torch.full((BATCH_SIZE,), 3.0)

    base = model.model._residual_base_for_step(
        0,
        last_prediction=last_prediction,
        anchor_target=anchor,
        seasonal_baseline=None,
    )

    assert torch.equal(base, anchor)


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
