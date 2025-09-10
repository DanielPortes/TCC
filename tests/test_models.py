import torch
import pytest

# Importa todos os LightningModules da nova estrutura de pastas
from models.lstm_recursive import RecursiveLSTMLightningModule
from models.lstm_direct import DirectLSTMLightningModule
from models.seq2seq_basic import Seq2SeqLightningModule
from models.seq2seq_attention import Seq2SeqAttnScheduledLightningModule

# --- Constantes Comuns para os Testes ---
BATCH_SIZE = 4
IN_SEQ_LEN = 24
OUT_SEQ_LEN = 12
LR = 1e-3
DROPOUT = 0.1
NUM_LAYERS = 2

# Dimensões de features (exemplo realista)
NUM_NUMERIC_FEATURES = 45
NUM_STATIONS = 2
INPUT_DIM_LSTM = NUM_NUMERIC_FEATURES + NUM_STATIONS
ENCODER_INPUT_DIM = NUM_NUMERIC_FEATURES + NUM_STATIONS
DECODER_INPUT_DIM_TARGET_ONLY = 1
DECODER_EXOG_DIM = (NUM_NUMERIC_FEATURES - 1) + NUM_STATIONS
DECODER_INPUT_DIM_FULL = DECODER_INPUT_DIM_TARGET_ONLY + DECODER_EXOG_DIM


def test_lstm_recursive_smoke():
    """
    Smoke test para o LSTM Recursivo.
    Verifica se o modelo pode ser instanciado e se o método de predição recursiva
    executa sem erros, retornando as dimensões corretas.
    """
    model = RecursiveLSTMLightningModule(
        input_dim=INPUT_DIM_LSTM,
        hidden_dim=64,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        lr=LR,
        in_seq_len=IN_SEQ_LEN,
        out_seq_len=OUT_SEQ_LEN,
        target_col="PM2.5",
        num_stations=NUM_STATIONS,
        target_idx=0
    )

    input_tensor = torch.randn(BATCH_SIZE, IN_SEQ_LEN, INPUT_DIM_LSTM)

    # Testa o método de predição, que é o principal caso de uso do forward
    means, logvars = model.predict_recursive(input_tensor)

    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert logvars.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_lstm_direct_smoke():
    """
    Smoke test para o LSTM Direto.
    Verifica a instanciação e se um forward pass direto retorna as dimensões corretas.
    """
    model = DirectLSTMLightningModule(
        input_dim=INPUT_DIM_LSTM,
        hidden_dim=64,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        lr=LR,
        in_seq_len=IN_SEQ_LEN,
        out_seq_len=OUT_SEQ_LEN,
        target_col="PM2.5",
        num_stations=NUM_STATIONS,
        target_idx=0
    )

    input_tensor = torch.randn(BATCH_SIZE, IN_SEQ_LEN, INPUT_DIM_LSTM)

    means, logvars = model(input_tensor)

    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert logvars.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_seq2seq_basic_smoke():
    """
    Smoke test para o Seq2Seq Básico.
    Verifica a instanciação e o forward pass com inputs para encoder e decoder.
    """
    model = Seq2SeqLightningModule(
        encoder_input_dim=ENCODER_INPUT_DIM,
        decoder_input_dim=DECODER_INPUT_DIM_FULL,
        hidden_dim=64,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        lr=LR,
        out_seq_len=OUT_SEQ_LEN
    )

    encoder_input = torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM)
    # O decoder_input no dataset já vem preparado com target deslocado + exógenas
    decoder_input = torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL)

    # Testamos em modo de inferência (sem teacher forcing)
    means, logvars = model(encoder_input, decoder_input, teacher_forcing_ratio=0.0)

    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert logvars.shape == (BATCH_SIZE, OUT_SEQ_LEN)


def test_seq2seq_attention_smoke():
    """
    Smoke test para o Seq2Seq com Atenção e Scheduled Sampling.
    Verifica a instanciação e o forward pass, garantindo que a lógica condicional
    de amostragem agendada não quebre o modelo.
    """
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
        scheduled_sampling_params={'enabled': False}  # Desabilitado para um teste simples
    )

    encoder_input = torch.randn(BATCH_SIZE, IN_SEQ_LEN, ENCODER_INPUT_DIM)
    decoder_input = torch.randn(BATCH_SIZE, OUT_SEQ_LEN, DECODER_INPUT_DIM_FULL)

    # Testamos em modo de inferência (teacher_forcing_ratio=0.0)
    means, logvars = model(encoder_input, decoder_input, teacher_forcing_ratio=0.0)

    assert means.shape == (BATCH_SIZE, OUT_SEQ_LEN)
    assert logvars.shape == (BATCH_SIZE, OUT_SEQ_LEN)