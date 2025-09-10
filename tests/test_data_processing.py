import pandas as pd
from data.processing import add_time_features


def test_add_time_features():
    """Testa se as colunas de tempo são adicionadas corretamente."""
    data = {'Data e Hora': pd.to_datetime(['2023-01-01 00:00:00', '2023-01-01 01:00:00'])}
    df = pd.DataFrame(data)
    df_featured = add_time_features(df, fourier_order=2)

    assert 'hour' in df_featured.columns
    assert 'sin_24h_harm1' in df_featured.columns
    assert df_featured['hour'].iloc[1] == 1
    assert -1 <= df_featured['sin_24h_harm1'].iloc[0] <= 1