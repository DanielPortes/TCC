# tests/test_datasets.py
"""
Testes de unidade para as classes de Dataset em data/datasets.py.

Garante que os datasets (LSTM e Seq2Seq) geram tensores com as
dimensões corretas, lidam com múltiplas estações e processam
corretamente dataframes com valores ausentes.
"""
import pytest
import pandas as pd
import numpy as np
import torch
from data.datasets import LSTMDataset, Seq2SeqDataset  # Assumindo que o projeto está na raiz do PYTHONPATH

@pytest.fixture
def sample_dataframe():
    """Cria um DataFrame de exemplo sem valores ausentes para os testes."""
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=100, freq="H"))
    data = {
        'Data e Hora': dates,
        'PM2.5': np.random.rand(100) * 20,
        'PM10': np.random.rand(100) * 30,
        'Temperatura': np.linspace(10, 25, 100),
        'Estacao': ['Cascata'] * 100
    }
    return pd.DataFrame(data)

@pytest.fixture
def dataframe_with_nan():
    """Cria um DataFrame com uma lacuna de valores ausentes no meio."""
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=100, freq="H"))
    data = {
        'Data e Hora': dates,
        'PM2.5': np.random.rand(100) * 20,
        'PM10': np.random.rand(100) * 30,
        'Temperatura': np.linspace(10, 25, 100),
        'Estacao': ['Cascata'] * 100
    }
    df = pd.DataFrame(data)
    # Introduz uma lacuna de 5 horas
    df.loc[50:54, ['PM2.5', 'PM10', 'Temperatura']] = np.nan
    return df

def test_lstm_dataset_creation_and_shape(sample_dataframe):
    """Testa se o LSTMDataset é criado corretamente e se os shapes dos tensores estão corretos."""
    in_seq_len = 24
    out_seq_len = 12
    target_col = "PM2.5"

    dataset = LSTMDataset(
        df=sample_dataframe,
        in_seq_len=in_seq_len,
        out_seq_len=out_seq_len,
        target_col=target_col
    )

    assert len(dataset) == 100 - (in_seq_len + out_seq_len) + 1

    sample = dataset[0]
    expected_keys = {"input", "target_normalized", "mean_target", "std_target", "estacao"}
    assert set(sample.keys()) == expected_keys

    num_numeric_features = 3  # PM2.5, PM10, Temperatura
    num_stations = 1
    expected_input_dim = num_numeric_features + num_stations

    assert sample["input"].shape == (in_seq_len, expected_input_dim)
    assert sample["target_normalized"].shape == (out_seq_len,)
    assert sample["mean_target"].ndim == 0
    assert sample["std_target"].ndim == 0
    assert isinstance(sample["input"], torch.Tensor)
    assert sample["input"].dtype == torch.float32

def test_seq2seq_dataset_creation_and_shape(sample_dataframe):
    """Testa se o Seq2SeqDataset é criado corretamente e se os shapes dos tensores estão corretos."""
    in_seq_len = 24
    out_seq_len = 12
    target_col = "PM2.5"

    # Assume que a implementação do Seq2SeqDataset foi copiada para data/datasets.py
    dataset = Seq2SeqDataset(
        df=sample_dataframe,
        in_seq_len=in_seq_len,
        out_seq_len=out_seq_len,
        target_col=target_col
    )

    assert len(dataset) == 100 - (in_seq_len + out_seq_len) + 1

    sample = dataset[0]
    expected_keys = {"encoder_input", "decoder_input", "target_normalized", "mean_target", "std_target", "estacao"}
    assert set(sample.keys()) == expected_keys

    num_numeric_features = 3  # PM2.5, PM10, Temperatura
    num_stations = 1

    # Encoder Input: Todas as features numéricas + one-hot da estação
    expected_encoder_dim = num_numeric_features + num_stations
    assert sample["encoder_input"].shape == (in_seq_len, expected_encoder_dim)

    # Decoder Input: Target deslocado (1) + Features exógenas (numeric - 1) + one-hot da estação
    expected_decoder_dim = 1 + (num_numeric_features - 1) + num_stations
    assert sample["decoder_input"].shape == (out_seq_len, expected_decoder_dim)

    assert sample["target_normalized"].shape == (out_seq_len,)
    assert sample["mean_target"].ndim == 0
    assert sample["std_target"].ndim == 0
    assert isinstance(sample["encoder_input"], torch.Tensor)
    assert sample["encoder_input"].dtype == torch.float32

def test_dataset_with_multiple_stations():
    """Testa se os datasets lidam corretamente com múltiplas estações."""
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=100, freq="H"))
    data1 = {'Data e Hora': dates, 'PM2.5': np.random.rand(100), 'Estacao': ['Cascata'] * 100}
    data2 = {'Data e Hora': dates, 'PM2.5': np.random.rand(100), 'Estacao': ['Piratininga'] * 100}
    df = pd.concat([pd.DataFrame(data1), pd.DataFrame(data2)], ignore_index=True)

    dataset = LSTMDataset(df, in_seq_len=10, out_seq_len=5, target_col="PM2.5")
    total_samples_per_station = 100 - (10 + 5) + 1
    assert len(dataset) == 2 * total_samples_per_station

    sample_first_station = dataset[0]
    sample_last_of_first = dataset[total_samples_per_station - 1]
    sample_second_station = dataset[total_samples_per_station]

    assert sample_first_station['estacao'] == 'Cascata'
    assert sample_last_of_first['estacao'] == 'Cascata'
    assert sample_second_station['estacao'] == 'Piratininga'

def test_dataset_with_nan_values(dataframe_with_nan):
    """Testa se o dataset ignora corretamente as janelas que conteriam NaNs."""
    in_seq_len = 24
    out_seq_len = 12
    window_size = in_seq_len + out_seq_len

    # O __init__ do dataset faz df.dropna()
    # Isso divide o DF em dois pedaços: antes e depois da lacuna de NaNs.
    # Pedaço 1: 50 amostras (índices 0-49)
    # Pedaço 2: 45 amostras (índices 55-99)
    len_part1 = 50
    len_part2 = 45

    expected_samples_part1 = max(0, len_part1 - window_size + 1) # 50 - 36 + 1 = 15
    expected_samples_part2 = max(0, len_part2 - window_size + 1) # 45 - 36 + 1 = 10
    expected_total_samples = expected_samples_part1 + expected_samples_part2

    dataset = LSTMDataset(
        df=dataframe_with_nan,
        in_seq_len=in_seq_len,
        out_seq_len=out_seq_len,
        target_col="PM2.5"
    )

    assert len(dataset) == expected_total_samples # 15 + 10 = 25