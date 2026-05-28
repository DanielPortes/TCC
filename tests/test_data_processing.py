import pandas as pd
import numpy as np
import pytest
from src.data.processing import add_time_features, compute_station_stats, prepare_features

def test_add_time_features():
    data = {'Data e Hora': pd.to_datetime(['2023-01-01 00:00:00', '2023-01-01 01:00:00'])}
    df = pd.DataFrame(data)

    df_featured = add_time_features(df, fourier_order=2)

    assert 'hour' in df_featured.columns
    assert 'sin_24h_harm1' in df_featured.columns
    assert df_featured['hour'].iloc[1] == 1
    assert -1 <= df_featured['sin_24h_harm1'].iloc[0] <= 1

def test_prepare_features_drops_nans():
    """
    Test that prepare_features ensures the final dataframe has NO NaNs,
    even if lag features introduce them initially.
    """
    dates = pd.date_range(start="2023-01-01", periods=50, freq="h")
    data = {
        'Data e Hora': dates,
        'Estacao': ['Cascata'] * 50,
        'PM2.5': np.random.rand(50),
        'Temp': np.random.rand(50)
    }
    df = pd.DataFrame(data)

    # Introduzir NaNs artificiais no input para ver se ele limpa
    df.loc[10, 'Temp'] = np.nan

    # Configuração simulada
    target_col = 'PM2.5'
    feature_cols = ['Temp'] # PM2.5 is essential, Temp is feature

    df_processed = prepare_features(
        df=df,
        target_col=target_col,
        feature_cols=feature_cols,
        use_time_features=True,
        fourier_order=1,
        use_lag_24=True, # This will introduce NaNs for the first 24 rows
        lags=[1, 2] # Override default to just 1, 2 for simpler check? No, let's use small lags
    )
    
    # Check 1: No NaNs allowed
    assert not df_processed.isnull().values.any(), "Pipeline MUST guarantee no NaNs in output."

    # Check 2: Length reduced due to lag dropping
    # Lags=[1, 2], so first 2 rows should be dropped.
    # Also row 10 had explicit NaN in 'Temp', so that row (and potentially rows needing it as lag) might be affected.
    # Wait, simple dropna() drops the row if ANY col is NaN.
    # Row 10 has NaN.
    # Lags of Temp:
    # Row 11 has lag_1(Temp) = Row 10(Temp) = NaN -> Row 11 dropped.
    # Row 12 has lag_2(Temp) = Row 10(Temp) = NaN -> Row 12 dropped.
    
    # If we use default lag_24, we drop first 24 rows.
    
    # Let's retry with explicit small lags for clarity
    df_processed_small = prepare_features(
        df=df,
        target_col=target_col,
        feature_cols=feature_cols,
        use_time_features=False,
        use_lag_24=True,
        lags=[1] # Only lag 1
    )
    
    # Row 0: lag_1 is NaN -> Dropped.
    # Row 10: Temp is NaN -> Dropped.
    # Row 11: lag_1(target) is Row 10(target). Row 10 target is VALID. So Row 11 is NOT dropped.
    
    assert not df_processed_small.isnull().values.any()
    
    # Original length 50.
    # Dropped: 0 (lag), 10 (explicit)
    
    expected_len = 50 - 2
    assert len(df_processed_small) == expected_len


def test_compute_station_stats_can_ignore_imputed_values():
    df = pd.DataFrame(
        {
            "Data e Hora": pd.date_range("2023-01-01", periods=4, freq="h"),
            "Estacao": ["A"] * 4,
            "PM2.5": [10.0, 20.0, 1000.0, 2000.0],
            "PM2.5__miss": [0.0, 0.0, 1.0, 1.0],
        }
    )

    stats_all = compute_station_stats(df, ["PM2.5", "PM2.5__miss"])
    stats_observed = compute_station_stats(
        df,
        ["PM2.5", "PM2.5__miss"],
        ignore_imputed_values=True,
    )

    assert stats_all["A"][0][0] > 700.0
    assert stats_observed["A"][0][0] == pytest.approx(15.0)


def test_prepare_features_can_drop_constant_nonessential_columns():
    dates = pd.date_range("2023-01-01", periods=30, freq="h")
    df = pd.DataFrame(
        {
            "Data e Hora": dates,
            "Estacao": ["A"] * len(dates),
            "PM2.5": np.linspace(1.0, 30.0, len(dates)),
            "Temperatura": np.full(len(dates), 25.0),
            "Temperatura__miss": np.ones(len(dates)),
            "PM2.5__miss": np.zeros(len(dates)),
        }
    )

    with pytest.warns(RuntimeWarning, match="Colunas constantes removidas"):
        processed = prepare_features(
            df,
            target_col="PM2.5",
            feature_cols=["Temperatura"],
            use_missingness_features=True,
            drop_constant_features=True,
        )

    assert "Temperatura" not in processed.columns
    assert "Temperatura__miss" not in processed.columns
    assert "PM2.5" in processed.columns
    
    
