import numpy as np
import pandas as pd

from src.data.imputation import impute_wide_fit_train_transform_all


def test_knn_imputation_ignores_non_numeric_columns_and_keeps_masks():
    dates = pd.date_range("2023-01-01", periods=6, freq="h")
    df = pd.DataFrame(
        {
            "PM2.5_Sapo": [10.0, np.nan, 12.0, 13.0, np.nan, 15.0],
            "Temperatura_Sapo": [20.0, 21.0, np.nan, 23.0, 24.0, np.nan],
            "Estacao_Sapo": ["Sapo"] * 6,
        },
        index=dates,
    )

    result = impute_wide_fit_train_transform_all(
        df,
        method_name="knn",
        end_training_date=dates[3],
        params={"n_neighbors": 1},
    )

    assert result.df_imputed["PM2.5_Sapo"].isna().sum() == 0
    assert result.df_imputed["Temperatura_Sapo"].isna().sum() == 0
    assert result.df_imputed["Estacao_Sapo"].tolist() == ["Sapo"] * 6
    assert result.df_imputed["PM2.5_Sapo__miss"].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert result.df_imputed["Temperatura_Sapo__miss"].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
