from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from src.models.base import BaseLightningModule
from src.models.lstm_recursive import RecursiveLSTMLightningModule
from src.models.lstm_direct import DirectLSTMLightningModule
from src.models.seq2seq_basic import Seq2SeqLightningModule
from src.models.seq2seq_attention import Seq2SeqAttnScheduledLightningModule
from src.training.trainer import MODEL_CLASSES

# --- Parâmetros de Teste Comuns ---
BATCH_SIZE = 4
IN_SEQ_LEN = 24
OUT_SEQ_LEN = 12
LR = 1e-3
DROPOUT = 0.1
NUM_LAYERS = 2

NUM_NUMERIC_FEATURES = 15 # Reduzido para um número mais realista de features
NUM_STATIONS = 2
TARGET_IDX = 0 # PM2.5 é a primeira coluna numérica
NUM_KNOWN_FUTURE_FEATURES = 6  # Ex: calendário/fourier (somente conhecidas no futuro)

# Dimensões para modelos LSTM
INPUT_DIM_LSTM = NUM_NUMERIC_FEATURES + NUM_STATIONS

# Dimensões para modelos Seq2Seq
ENCODER_INPUT_DIM = NUM_NUMERIC_FEATURES + NUM_STATIONS
DECODER_INPUT_DIM_TARGET_ONLY = 1
DECODER_EXOG_DIM = NUM_KNOWN_FUTURE_FEATURES + NUM_STATIONS
DECODER_INPUT_DIM_FULL = DECODER_INPUT_DIM_TARGET_ONLY + DECODER_EXOG_DIM
# ---


def test_trainer_model_registry_is_thesis_scope():
    assert set(MODEL_CLASSES) == {
        "lstm_recursive",
        "lstm_direct",
        "seq2seq_basic",
        "seq2seq_attention",
    }


def test_model_config_group_is_thesis_scope():
    model_dir = Path(__file__).resolve().parents[1] / "configs" / "model"

    assert {path.stem for path in model_dir.glob("*.yaml")} == {
        "lstm_recursive",
        "lstm_direct",
        "seq2seq_basic",
        "seq2seq_attention",
    }


def test_known_future_feature_allowlist_is_shared_across_architectures():
    model_dir = Path(__file__).resolve().parents[1] / "configs" / "model"
    configs = {path.stem: OmegaConf.load(path) for path in model_dir.glob("*.yaml")}
    prefixes = list(configs["seq2seq_attention"].decoder_exog_allowlist_prefixes)
    exact = list(configs["seq2seq_attention"].decoder_exog_allowlist_exact)

    assert configs["seq2seq_attention"].decoder_exog_mode == "known_future"
    assert configs["seq2seq_basic"].decoder_exog_mode == "known_future"
    assert list(configs["seq2seq_basic"].decoder_exog_allowlist_prefixes) == prefixes
    assert list(configs["seq2seq_basic"].decoder_exog_allowlist_exact) == exact
    for model_name in ("lstm_recursive", "lstm_direct"):
        assert configs[model_name].use_known_future_inputs is True
        assert list(configs[model_name].known_future_allowlist_prefixes) == prefixes
        assert list(configs[model_name].known_future_allowlist_exact) == exact

def test_base_module_logging():
    # Teste simples para garantir que a lógica de logging na classe base funciona
    class DummyModel(BaseLightningModule):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(10, OUT_SEQ_LEN * 2)
        def predict_step(self, batch):
            # Simula a saída de (means, stds)
            dummy_input = torch.randn(batch["target_normalized"].shape[0], 10)
            output = self.linear(dummy_input).view(-1, OUT_SEQ_LEN, 2)
            return output[:, :, 0], torch.exp(0.5 * output[:, :, 1])
        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-3)

    model = DummyModel()
    batch = {
        "target_normalized": torch.randn(BATCH_SIZE, OUT_SEQ_LEN),
        "mean_target": torch.randn(BATCH_SIZE),
        "std_target": torch.rand(BATCH_SIZE) + 1e-6
    }
    loss = model.training_step(batch, 0)
    assert isinstance(loss, torch.Tensor)
    assert loss.requires_grad

def test_lstm_recursive_smoke():
    model = RecursiveLSTMLightningModule(
        input_dim=INPUT_DIM_LSTM,
        hidden_dim=64,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
        target_idx_in_numeric=TARGET_IDX
    )
    batch = {"input": torch.randn(BATCH_SIZE, IN_SEQ_LEN, INPUT_DIM_LSTM)}
    means, stds = model.predict_step(batch)
    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert stds.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_lstm_recursive_only_overlays_known_future_inputs():
    class FakeRecursiveCore(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []
            self.counter = 0

        def forward(self, x, hidden_cell=None):
            self.calls.append(x.detach().clone())
            self.counter += 1
            batch_size = x.shape[0]
            mean = torch.full((batch_size,), float(self.counter), dtype=x.dtype, device=x.device)
            logvar = torch.zeros((batch_size,), dtype=x.dtype, device=x.device)
            return mean, logvar, hidden_cell

    model = RecursiveLSTMLightningModule(
        input_dim=4,
        hidden_dim=8,
        num_layers=1,
        dropout=0.0,
        lr=LR,
        out_seq_len=3,
        target_idx_in_numeric=0,
    )
    fake_core = FakeRecursiveCore()
    model.model = fake_core

    batch = {
        "input": torch.tensor(
            [[[0.0, 10.0, 20.0, 30.0], [5.0, 11.0, 21.0, 31.0]]],
            dtype=torch.float32,
        ),
        "future_inputs": torch.tensor(
            [[[999.0, 100.0, 200.0, 300.0], [999.0, 110.0, 210.0, 310.0], [999.0, 120.0, 220.0, 320.0]]],
            dtype=torch.float32,
        ),
        "future_known_mask": torch.tensor([False, True, False, True]),
    }

    means, stds = model.predict_step(batch)

    assert means.shape == (1, 3)
    assert stds.shape == (1, 3)
    second_call_input = fake_core.calls[1].squeeze(1)
    assert torch.allclose(second_call_input[0], torch.tensor([1.0, 110.0, 21.0, 310.0]))

def test_lstm_direct_smoke():
    model = DirectLSTMLightningModule(
        input_dim=INPUT_DIM_LSTM,
        hidden_dim=64,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
    )
    batch = {"input": torch.randn(BATCH_SIZE, IN_SEQ_LEN, INPUT_DIM_LSTM)}
    means, stds = model.predict_step(batch)
    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert stds.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_lstm_direct_can_condition_on_known_future_inputs():
    torch.manual_seed(0)
    model = DirectLSTMLightningModule(
        input_dim=INPUT_DIM_LSTM,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
        use_known_future_inputs=True,
    )
    x = torch.randn(BATCH_SIZE, IN_SEQ_LEN, INPUT_DIM_LSTM)
    future_a = torch.zeros(BATCH_SIZE, OUT_SEQ_LEN, INPUT_DIM_LSTM)
    future_b = torch.randn(BATCH_SIZE, OUT_SEQ_LEN, INPUT_DIM_LSTM)

    means_a, _ = model.predict_step({"input": x, "future_inputs": future_a})
    means_b, _ = model.predict_step({"input": x, "future_inputs": future_b})

    assert not torch.allclose(means_a, means_b)


def test_lstm_direct_forward_passes_future_inputs_and_requires_them_when_enabled():
    torch.manual_seed(0)
    model = DirectLSTMLightningModule(
        input_dim=INPUT_DIM_LSTM,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
        use_known_future_inputs=True,
    )
    x = torch.randn(BATCH_SIZE, IN_SEQ_LEN, INPUT_DIM_LSTM)
    future_inputs = torch.randn(BATCH_SIZE, OUT_SEQ_LEN, INPUT_DIM_LSTM)

    predict_means, _ = model.predict_step({"input": x, "future_inputs": future_inputs})
    forward_means = model(x, future_inputs=future_inputs)

    assert torch.allclose(forward_means, predict_means)
    with pytest.raises(ValueError, match="future_inputs"):
        model(x)

def test_seq2seq_basic_smoke():
    model = Seq2SeqLightningModule(
        encoder_input_dim=ENCODER_INPUT_DIM,
        decoder_input_dim=DECODER_INPUT_DIM_FULL,
        hidden_dim=64,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
    )
    batch = {
        "encoder_input": torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM),
        "decoder_input": torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL)
    }
    # Simula modo de inferência (sem teacher forcing)
    model.eval()
    means, stds = model.predict_step(batch)
    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert stds.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_seq2seq_basic_lag_ensemble_residual_baseline():
    target_idx = 1
    model = Seq2SeqLightningModule(
        encoder_input_dim=ENCODER_INPUT_DIM,
        decoder_input_dim=DECODER_INPUT_DIM_FULL,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        lr=LR,
        out_seq_len=4,
        residual_learning=True,
        residual_baseline_mode="lag_ensemble",
        residual_baseline_lags=[24, 48],
        target_idx_in_numeric=target_idx,
    )
    encoder_input = torch.zeros(BATCH_SIZE, 48, ENCODER_INPUT_DIM)
    target_history = torch.arange(48, dtype=torch.float32)
    encoder_input[:, :, target_idx] = target_history
    anchor = torch.full((BATCH_SIZE,), 90.0)

    baseline = model.model._lag_ensemble_baseline(encoder_input, anchor)

    expected = []
    for step in range(4):
        expected.append((90.0 + float(24 + step) + float(step)) / 3.0)
    expected_tensor = torch.tensor(expected).unsqueeze(0).expand(BATCH_SIZE, -1)
    assert torch.allclose(baseline, expected_tensor)


def test_seq2seq_basic_decoder_activation_is_configurable():
    model = Seq2SeqLightningModule(
        encoder_input_dim=ENCODER_INPUT_DIM,
        decoder_input_dim=DECODER_INPUT_DIM_FULL,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
        decoder_output_activation="silu",
    )
    batch = {
        "encoder_input": torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM),
        "decoder_input": torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL),
    }

    model.eval()
    means, stds = model.predict_step(batch)

    assert model.model.decoder.output_activation == "silu"
    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert stds.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_seq2seq_attention_smoke():
    model = Seq2SeqAttnScheduledLightningModule(
        encoder_input_dim=ENCODER_INPUT_DIM,
        decoder_input_dim_target_only=DECODER_INPUT_DIM_TARGET_ONLY,
        decoder_exog_dim=DECODER_EXOG_DIM,
        hidden_dim_encoder=64,
        hidden_dim_decoder=64,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
        scheduled_sampling_params={'enabled': False}
    )
    batch = {
        "encoder_input": torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM),
        "decoder_input": torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL)
    }
    # Simula modo de inferência
    model.eval()
    means, stds = model.predict_step(batch)
    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert stds.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_seq2seq_attention_multitarget_auxiliary_loss():
    aux_dim = 2
    model = Seq2SeqAttnScheduledLightningModule(
        encoder_input_dim=ENCODER_INPUT_DIM,
        decoder_input_dim_target_only=DECODER_INPUT_DIM_TARGET_ONLY,
        decoder_exog_dim=DECODER_EXOG_DIM,
        hidden_dim_encoder=32,
        hidden_dim_decoder=32,
        num_layers=1,
        dropout=0.0,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
        scheduled_sampling_params={"enabled": False},
        use_input_attention_encoder=False,
        use_decoder_exog_gate=False,
        use_wide_connection=False,
        multi_target_aux={
            "enabled": True,
            "loss_weight": 0.2,
            "loss_type": "huber",
            "huber_delta": 1.0,
            "head_hidden_dim": 16,
            "dropout": 0.0,
        },
        aux_target_dim=aux_dim,
        aux_target_indices_in_numeric=[1, 2],
        aux_target_names=["PM10", "PTS"],
    )
    batch = {
        "encoder_input": torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM),
        "decoder_input": torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL),
        "target_normalized": torch.randn(BATCH_SIZE, OUT_SEQ_LEN),
        "target_full": torch.randn(BATCH_SIZE, OUT_SEQ_LEN, aux_dim),
        "target_full_observed_mask": torch.ones(BATCH_SIZE, OUT_SEQ_LEN, aux_dim),
        "mean_target": torch.zeros(BATCH_SIZE),
        "std_target": torch.ones(BATCH_SIZE),
        "mean_features": torch.zeros(BATCH_SIZE, NUM_NUMERIC_FEATURES),
        "std_features": torch.ones(BATCH_SIZE, NUM_NUMERIC_FEATURES),
    }

    loss = model.training_step(batch, 0)

    assert loss.requires_grad
    assert model.latest_aux_target_predictions.shape == (BATCH_SIZE, OUT_SEQ_LEN, aux_dim)


def test_seq2seq_attention_current_state_attention_and_wide_shortcut():
    model = Seq2SeqAttnScheduledLightningModule(
        encoder_input_dim=ENCODER_INPUT_DIM,
        decoder_input_dim_target_only=DECODER_INPUT_DIM_TARGET_ONLY,
        decoder_exog_dim=DECODER_EXOG_DIM,
        hidden_dim_encoder=64,
        hidden_dim_decoder=64,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
        scheduled_sampling_params={'enabled': False},
        use_wide_connection=True,
        attention_conditioning="current_state",
    )

    assert model.model.decoder.attention_conditioning == "current_state"
    assert model.model.decoder.wide_linear.in_features == DECODER_INPUT_DIM_FULL

def test_seq2seq_attention_teacher_forcing_shapes():
    model = Seq2SeqAttnScheduledLightningModule(
        encoder_input_dim=ENCODER_INPUT_DIM,
        decoder_input_dim_target_only=DECODER_INPUT_DIM_TARGET_ONLY,
        decoder_exog_dim=DECODER_EXOG_DIM,
        hidden_dim_encoder=64,
        hidden_dim_decoder=64,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN,
        scheduled_sampling_params={'enabled': False}
    )
    encoder_input = torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM)
    decoder_input = torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL)
    target_normalized = torch.randn(BATCH_SIZE, OUT_SEQ_LEN)
    means, stds, attention, event_logits, aux_predictions = model.model(
        encoder_input,
        decoder_input,
        target_normalized=target_normalized,
        teacher_forcing_ratio=1.0
    )
    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert stds.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert attention.shape == (BATCH_SIZE, OUT_SEQ_LEN, IN_SEQ_LEN)
    assert event_logits is None or event_logits.shape[0] == BATCH_SIZE
    assert aux_predictions is None

def test_asymmetric_loss_can_regularize_variance_head():
    class DummyVarianceModel(BaseLightningModule):
        def __init__(self, std_value: float):
            super().__init__()
            self.std_value = float(std_value)
            self.dummy_bias = torch.nn.Parameter(torch.tensor(0.0))
            self.save_hyperparameters(
                {
                    "loss_config": {
                        "type": "asymmetric",
                        "underestimate_weight": 2.0,
                        "overestimate_weight": 1.0,
                        "use_huber": True,
                        "huber_delta": 1.0,
                        "gaussian_nll_weight": 0.5,
                    }
                }
            )

        def predict_step(self, batch):
            means = batch["target_normalized"] + 1.0 + self.dummy_bias
            stds = torch.full_like(means, self.std_value)
            return means, stds

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-3)

    batch = {
        "target_normalized": torch.zeros(BATCH_SIZE, OUT_SEQ_LEN),
        "mean_target": torch.zeros(BATCH_SIZE),
        "std_target": torch.ones(BATCH_SIZE),
    }

    low_var_model = DummyVarianceModel(std_value=0.1)
    ref_var_model = DummyVarianceModel(std_value=1.0)

    low_var_loss = low_var_model.training_step(batch, 0)
    ref_var_loss = ref_var_model.training_step(batch, 0)

    assert float(low_var_loss.detach()) > float(ref_var_loss.detach())


def test_loss_config_dictconfig_initializes_requested_loss():
    class DummyAdaptiveModel(BaseLightningModule):
        def __init__(self):
            super().__init__()
            self.save_hyperparameters(
                {
                    "loss_config": OmegaConf.create(
                        {
                            "type": "adaptive_asymmetric",
                            "underestimate_weight": 4.0,
                            "overestimate_weight": 1.0,
                            "use_huber": True,
                            "huber_delta": 1.0,
                            "gamma": 2.0,
                            "high_pollution_weight": 2.0,
                            "high_pollution_threshold": 35.0,
                        }
                    )
                }
            )

        def predict_step(self, batch):
            means = batch["target_normalized"]
            stds = torch.ones_like(means)
            return means, stds

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-3)

    model = DummyAdaptiveModel()
    model._init_loss_functions()

    assert model._asymmetric_loss is None
    assert model._adaptive_loss is not None


def test_l1_loss_type_is_supported_without_variance_penalty():
    class DummyModel(BaseLightningModule):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))
            self.save_hyperparameters({"loss_config": {"type": "l1"}})

        def predict_step(self, batch):
            means = torch.zeros_like(batch["target_normalized"]) + self.bias
            stds = torch.ones_like(means)
            return means, stds

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-3)

    model = DummyModel()
    batch = {
        "target_normalized": torch.ones(BATCH_SIZE, OUT_SEQ_LEN),
        "mean_target": torch.zeros(BATCH_SIZE),
        "std_target": torch.ones(BATCH_SIZE),
    }

    loss = model.training_step(batch, 0)

    assert torch.isclose(loss.detach(), torch.tensor(1.0), atol=1e-6)


def test_weighted_l1_penalizes_high_pollution_underestimation_more():
    class DummyModel(BaseLightningModule):
        def __init__(self, loss_cfg):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))
            self.save_hyperparameters({"loss_config": loss_cfg})

        def predict_step(self, batch):
            means = torch.zeros_like(batch["target_normalized"]) + self.bias
            stds = torch.ones_like(means)
            return means, stds

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-3)

    batch = {
        "target_normalized": torch.ones(BATCH_SIZE, OUT_SEQ_LEN),
        "mean_target": torch.zeros(BATCH_SIZE),
        "std_target": torch.full((BATCH_SIZE,), 40.0),
    }
    l1_model = DummyModel({"type": "l1"})
    weighted_model = DummyModel(
        {
            "type": "weighted_l1",
            "moderate_pollution_threshold": 15.0,
            "high_pollution_threshold": 35.0,
            "moderate_weight": 1.2,
            "high_weight": 1.8,
            "high_underestimate_factor": 1.5,
        }
    )

    l1_loss = l1_model.training_step(batch, 0)
    weighted_loss = weighted_model.training_step(batch, 0)

    assert float(weighted_loss.detach()) > float(l1_loss.detach())

