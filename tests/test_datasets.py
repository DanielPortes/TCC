import pytest
import pandas as pd
import numpy as np
import torch
from src.data.datasets import LSTMDataset, Seq2SeqDataset


def compute_station_stats(df: pd.DataFrame):
    """Calcula estatísticas (média e std) por estação para os testes."""
    numeric_cols = [
        c for c in df.columns
        if c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df[c])
    ]

    station_stats = {}
    for station in df["Estacao"].unique():
        station_df = df[df["Estacao"] == station]
        mean_values = station_df[numeric_cols].mean().values.astype(np.float32)
        std_values = station_df[numeric_cols].std().values.astype(np.float32)
        station_stats[station] = (mean_values, std_values)

    return station_stats


@pytest.fixture
def sample_dataframe():
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=100, freq="h"))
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
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=100, freq="h"))
    data = {
        'Data e Hora': dates,
        'PM2.5': np.random.rand(100) * 20,
        'PM10': np.random.rand(100) * 30,
        'Temperatura': np.linspace(10, 25, 100),
        'Estacao': ['Cascata'] * 100
    }
    df = pd.DataFrame(data)
    df.loc[50:54, ['PM2.5', 'PM10', 'Temperatura']] = np.nan
    return df

def test_lstm_dataset_creation_and_shape(sample_dataframe):
    in_seq_len = 24
    out_seq_len = 12
    target_col = "PM2.5"
    station_stats = compute_station_stats(sample_dataframe)
    dataset = LSTMDataset(
        df=sample_dataframe,
        in_seq_len=in_seq_len,
        out_seq_len=out_seq_len,
        target_col=target_col,
        station_stats=station_stats
    )
    assert len(dataset) == 100 - (in_seq_len + out_seq_len) + 1

    sample = dataset[0]
    expected_keys = {"input", "target_normalized", "mean_target", "std_target", "estacao", "target_observed_mask"}
    assert set(sample.keys()) == expected_keys

    num_numeric_features = 3
    num_stations = 1
    expected_input_dim = num_numeric_features + num_stations
    assert sample["input"].shape == (in_seq_len, expected_input_dim)
    assert sample["target_normalized"].shape == (out_seq_len,)
    assert sample["mean_target"].ndim == 0
    assert sample["std_target"].ndim == 0
    assert isinstance(sample["input"], torch.Tensor)
    assert sample["input"].dtype == torch.float32

def test_seq2seq_dataset_creation_and_shape(sample_dataframe):
    in_seq_len = 24
    out_seq_len = 12
    target_col = "PM2.5"
    station_stats = compute_station_stats(sample_dataframe)
    dataset = Seq2SeqDataset(
        df=sample_dataframe,
        in_seq_len=in_seq_len,
        out_seq_len=out_seq_len,
        target_col=target_col,
        station_stats=station_stats,
        decoder_exog_allowlist_prefixes=["sin_", "cos_"]
    )
    assert len(dataset) == 100 - (in_seq_len + out_seq_len) + 1

    sample = dataset[0]
    expected_keys = {"encoder_input", "decoder_input", "target_normalized", "mean_target", "std_target", "estacao", "target_observed_mask"}
    assert set(sample.keys()) == expected_keys

    num_numeric_features = 3
    num_stations = 1
    expected_encoder_dim = num_numeric_features + num_stations
    assert sample["encoder_input"].shape == (in_seq_len, expected_encoder_dim)

    # Decoder recebe apenas features futuras conhecidas (tempo) + estação
    expected_decoder_dim = 1 + num_stations
    assert sample["decoder_input"].shape == (out_seq_len, expected_decoder_dim)
    assert sample["target_normalized"].shape == (out_seq_len,)
    assert sample["mean_target"].ndim == 0
    assert sample["std_target"].ndim == 0
    assert isinstance(sample["encoder_input"], torch.Tensor)
    assert sample["encoder_input"].dtype == torch.float32

def test_dataset_with_multiple_stations():
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=100, freq="h"))
    data1 = {'Data e Hora': dates, 'PM2.5': np.random.rand(100), 'Estacao': ['Cascata'] * 100}
    data2 = {'Data e Hora': dates, 'PM2.5': np.random.rand(100), 'Estacao': ['Piratininga'] * 100}
    df = pd.concat([pd.DataFrame(data1), pd.DataFrame(data2)], ignore_index=True)

    station_stats = compute_station_stats(df)
    dataset = LSTMDataset(df, in_seq_len=10, out_seq_len=5, target_col="PM2.5", station_stats=station_stats)
    total_samples_per_station = 100 - (10 + 5) + 1
    assert len(dataset) == 2 * total_samples_per_station

    sample_first_station = dataset[0]
    sample_last_of_first = dataset[total_samples_per_station - 1]
    sample_second_station = dataset[total_samples_per_station]

    assert sample_first_station['estacao'] == 'Cascata'
    assert sample_last_of_first['estacao'] == 'Cascata'
    assert sample_second_station['estacao'] == 'Piratininga'

def test_dataset_with_nan_values(dataframe_with_nan):
    in_seq_len = 24
    out_seq_len = 12
    window_size = in_seq_len + out_seq_len
    # O LSTMDataset NÃO faz dropna(): ele tolera NaNs e aplica `np.nan_to_num` nas janelas.
    # Portanto, com 100 pontos e window_size=36: 100 - 36 + 1 = 65 amostras.
    expected_total_samples = 100 - window_size + 1

    # Calcular estatísticas nos dados sem NaN
    df_clean = dataframe_with_nan.dropna()
    station_stats = compute_station_stats(df_clean)

    dataset = LSTMDataset(
        df=dataframe_with_nan,
        in_seq_len=in_seq_len,
        out_seq_len=out_seq_len,
        target_col="PM2.5",
        station_stats=station_stats
    )

    assert len(dataset) == expected_total_samples


def test_dataset_window_stride_reduces_overlapping_windows(sample_dataframe):
    station_stats = compute_station_stats(sample_dataframe)
    dataset = LSTMDataset(
        df=sample_dataframe,
        in_seq_len=24,
        out_seq_len=12,
        target_col="PM2.5",
        station_stats=station_stats,
        window_stride=2,
    )

    full_count = 100 - (24 + 12) + 1
    expected_count = (full_count + 1) // 2
    assert len(dataset) == expected_count
