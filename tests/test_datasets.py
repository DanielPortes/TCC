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


def test_seq2seq_dataset_accepts_daily_frequency():
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=10, freq="D"))
    df = pd.DataFrame(
        {
            "Data e Hora": dates,
            "PM2.5": np.linspace(10.0, 20.0, len(dates)),
            "PM10": np.linspace(20.0, 30.0, len(dates)),
            "Estacao": ["Cascata"] * len(dates),
        }
    )
    station_stats = compute_station_stats(df)
    dataset = Seq2SeqDataset(
        df=df,
        in_seq_len=2,
        out_seq_len=1,
        target_col="PM2.5",
        station_stats=station_stats,
        freq="D",
    )

    assert len(dataset) == 8
    sample = dataset[0]
    assert sample["encoder_input"].shape[0] == 2
    assert sample["target_normalized"].shape == (1,)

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


def test_future_inputs_exclude_target_derived_columns():
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=8, freq="h"))
    df = pd.DataFrame(
        {
            "Data e Hora": dates,
            "PM2.5": np.linspace(10.0, 17.0, 8),
            "PM2.5__miss": [0, 1, 0, 1, 0, 1, 0, 1],
            "PM2.5_lag_1": np.linspace(8.0, 15.0, 8),
            "PM2.5_all_mean": np.linspace(9.0, 16.0, 8),
            "Temperatura": np.linspace(20.0, 27.0, 8),
            "Temperatura_proxy_exante": np.linspace(18.0, 25.0, 8),
            "sin_24h_harm1": np.linspace(0.0, 1.0, 8),
            "Temperatura__miss": np.zeros(8),
            "Estacao": ["Cascata"] * 8,
        }
    )
    station_stats = compute_station_stats(df)
    dataset = LSTMDataset(
        df=df,
        in_seq_len=3,
        out_seq_len=2,
        target_col="PM2.5",
        station_stats=station_stats,
        return_future_inputs=True,
        device="cpu",
    )

    sample = dataset.get_batch(torch.tensor([0]))
    future_inputs = sample["future_inputs"][0].cpu().numpy()
    future_known_mask = sample["future_known_mask"].cpu().numpy().astype(bool)

    numeric_cols = dataset.numeric_cols
    leaked_cols = ["PM2.5", "PM2.5__miss", "PM2.5_lag_1", "PM2.5_all_mean", "Temperatura", "Temperatura__miss"]
    proxy_idx = numeric_cols.index("Temperatura_proxy_exante")
    time_idx = numeric_cols.index("sin_24h_harm1")
    station_idx = len(numeric_cols)

    for col in leaked_cols:
        col_idx = numeric_cols.index(col)
        assert not future_known_mask[col_idx]
        assert np.allclose(future_inputs[:, col_idx], 0.0)

    assert future_known_mask[proxy_idx]
    assert not np.allclose(future_inputs[:, proxy_idx], 0.0)
    assert future_known_mask[time_idx]
    assert not np.allclose(future_inputs[:, time_idx], 0.0)
    assert future_known_mask[station_idx]
    assert np.allclose(future_inputs[:, station_idx], 1.0)


def test_dataset_can_return_encoder_target_observed_mask():
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=8, freq="h"))
    df = pd.DataFrame(
        {
            "Data e Hora": dates,
            "PM2.5": np.arange(8, dtype=float),
            "PM2.5__miss": [0, 1, 0, 1, 0, 0, 1, 0],
            "Estacao": ["Cascata"] * 8,
        }
    )
    station_stats = compute_station_stats(df)
    dataset = Seq2SeqDataset(
        df=df,
        in_seq_len=3,
        out_seq_len=2,
        target_col="PM2.5",
        station_stats=station_stats,
        return_encoder_target_observed_mask=True,
        device="cpu",
    )

    sample = dataset.get_batch(torch.tensor([0]))

    assert "encoder_target_observed_mask" in sample
    np.testing.assert_array_equal(
        sample["encoder_target_observed_mask"][0].cpu().numpy(),
        np.array([1.0, 0.0, 1.0], dtype=np.float32),
    )


def test_seq2seq_decoder_known_future_mode_respects_allowlists_without_leakage():
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=8, freq="h"))
    df = pd.DataFrame(
        {
            "Data e Hora": dates,
            "PM2.5": np.linspace(10.0, 17.0, 8),
            "PM2.5__miss": [0, 1, 0, 1, 0, 1, 0, 1],
            "PM2.5_lag_1": np.linspace(8.0, 15.0, 8),
            "Temperatura": np.linspace(20.0, 27.0, 8),
            "hour_sin": np.linspace(0.0, 1.0, 8),
            "Temperatura_proxy_exante": np.linspace(30.0, 37.0, 8),
            "Estacao": ["Cascata"] * 8,
        }
    )
    station_stats = compute_station_stats(df)
    dataset = Seq2SeqDataset(
        df=df,
        in_seq_len=3,
        out_seq_len=2,
        target_col="PM2.5",
        station_stats=station_stats,
        decoder_exog_mode="known_future",
        decoder_exog_allowlist_prefixes=["hour_"],
        decoder_exog_allowlist_exact=["Temperatura_proxy_exante"],
        device="cpu",
    )

    sample = dataset.get_batch(torch.tensor([0]))
    decoder_input = sample["decoder_input"][0].cpu().numpy()
    block_data = dataset.data_blocks[0]["data"].cpu().numpy()
    hour_idx = dataset.numeric_cols.index("hour_sin")
    proxy_idx = dataset.numeric_cols.index("Temperatura_proxy_exante")
    exog_names = [
        dataset.numeric_cols[idx] if idx < len(dataset.numeric_cols) else "__station__"
        for idx in dataset._exog_indices.tolist()
    ]

    # target input + allowlisted known-future hour_sin + exact allowlisted proxy + station one-hot
    assert decoder_input.shape == (2, 4)
    assert exog_names == ["Temperatura_proxy_exante", "hour_sin", "__station__"]
    assert decoder_input[0, 0] == pytest.approx(sample["encoder_input"][0, -1, dataset.target_idx].item())
    assert decoder_input[1, 0] == pytest.approx(sample["target_normalized"][0, 0].item())
    np.testing.assert_allclose(decoder_input[:, 1], block_data[3:5, proxy_idx])
    np.testing.assert_allclose(decoder_input[:, 2], block_data[3:5, hour_idx])
    np.testing.assert_allclose(decoder_input[:, 3], np.ones(2, dtype=np.float32))


def test_seq2seq_full_target_observed_mask_uses_feature_missing_flags():
    dates = pd.to_datetime(pd.date_range(start="2023-01-01", periods=8, freq="h"))
    df = pd.DataFrame(
        {
            "Data e Hora": dates,
            "PM2.5": np.linspace(10.0, 17.0, 8),
            "PM2.5__miss": np.zeros(8, dtype=float),
            "PM10": np.linspace(20.0, 27.0, 8),
            "PM10__miss": [0, 0, 0, 0, 1, 0, 0, 0],
            "PTS": np.linspace(30.0, 37.0, 8),
            "Estacao": ["Cascata"] * 8,
        }
    )
    numeric_cols = sorted(
        [col for col in df.columns if col not in {"Data e Hora", "Estacao"} and pd.api.types.is_numeric_dtype(df[col])]
    )
    station_stats = compute_station_stats(df)
    dataset = Seq2SeqDataset(
        df=df,
        in_seq_len=3,
        out_seq_len=2,
        target_col="PM2.5",
        station_stats=station_stats,
        return_full_target=True,
        full_target_indices=[numeric_cols.index("PM10"), numeric_cols.index("PTS")],
        device="cpu",
    )

    sample = dataset.get_batch(torch.tensor([1]))

    assert sample["target_full"].shape == (1, 2, 2)
    np.testing.assert_array_equal(
        sample["target_full_observed_mask"][0].cpu().numpy(),
        np.array([[0.0, 1.0], [1.0, 1.0]], dtype=np.float32),
    )
