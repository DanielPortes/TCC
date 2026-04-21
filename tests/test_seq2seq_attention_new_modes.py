import torch

from src.models.seq2seq_attention import Seq2SeqAttnScheduledLightningModule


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
