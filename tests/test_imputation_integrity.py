import pandas as pd
import numpy as np

from src.data.imputation import impute_wide_fit_train_transform_all


def test_future_phantom_no_leakage_knn():
    idx_2019 = pd.date_range("2019-01-01", "2019-12-31 23:00:00", freq="h")
    df_2019 = pd.DataFrame(
        {
            "PM25_A": np.sin(np.linspace(0, 20, len(idx_2019))).astype(float),
            "Temp_A": np.cos(np.linspace(0, 10, len(idx_2019))).astype(float),
        },
        index=idx_2019,
    )
    target_ts = pd.Timestamp("2019-06-15 14:00:00")
    df_2019.loc[target_ts, "PM25_A"] = np.nan

    res_a = impute_wide_fit_train_transform_all(
        df_wide=df_2019,
        method_name="knn",
        end_training_date="2019-12-31 23:00:00",
        params={"n_neighbors": 5, "weights": "uniform"},
    )
    imputed_a = float(res_a.df_imputed.loc[target_ts, "PM25_A"])

    idx_2020 = pd.date_range("2020-01-01", "2020-12-31 23:00:00", freq="h")
    df_2020 = pd.DataFrame(
        {
            "PM25_A": (1000 + np.random.RandomState(0).randn(len(idx_2020))).astype(float),
            "Temp_A": (500 + np.random.RandomState(1).randn(len(idx_2020))).astype(float),
        },
        index=idx_2020,
    )
    df_extended = pd.concat([df_2019, df_2020])

    res_c = impute_wide_fit_train_transform_all(
        df_wide=df_extended,
        method_name="knn",
        end_training_date="2019-12-31 23:00:00",
        params={"n_neighbors": 5, "weights": "uniform"},
    )
    imputed_c = float(res_c.df_imputed.loc[target_ts, "PM25_A"])

    assert imputed_c == imputed_a, "Valor imputado no treino não pode mudar ao adicionar dados futuros."


def test_boundary_check_no_future_influence_iterative_rf():
    idx = pd.date_range("2021-01-01", periods=10, freq="h")
    df = pd.DataFrame(
        {
            "PM25_A": [0.0] * 5 + [100.0] * 5,
            "Temp_A": [0.0] * 5 + [100.0] * 5,
        },
        index=idx,
    )
    cutoff = idx[4]

    # NaN exatamente na fronteira do treino; se o imputador "vir" o futuro, tenderá a ~50
    df.loc[cutoff, ["PM25_A", "Temp_A"]] = np.nan

    res = impute_wide_fit_train_transform_all(
        df_wide=df,
        method_name="iterative_rf",
        end_training_date=cutoff,
        params={"n_estimators": 10, "n_jobs": -1, "max_iter": 5, "random_state": 42},
    )
    imputed = float(res.df_imputed.loc[cutoff, "PM25_A"])

    assert imputed < 10.0, f"Imputação na fronteira deve refletir treino (~0), mas foi {imputed}."


def test_ffill_future_gap_is_seeded_from_last_train_value():
    idx = pd.date_range("2021-01-01", periods=5, freq="h")
    df = pd.DataFrame(
        {
            "PM25_A": [1.0, 2.0, 3.0, np.nan, 10.0],
            "Temp_A": [10.0, 11.0, 12.0, np.nan, 20.0],
        },
        index=idx,
    )

    res = impute_wide_fit_train_transform_all(
        df_wide=df,
        method_name="ffill",
        end_training_date=idx[2],
    )

    assert float(res.df_imputed.loc[idx[3], "PM25_A"]) == 3.0
    assert float(res.df_imputed.loc[idx[3], "Temp_A"]) == 12.0


def test_linear_future_gap_does_not_use_future_observations():
    idx = pd.date_range("2021-01-01", periods=5, freq="h")
    df = pd.DataFrame(
        {
            "PM25_A": [0.0, 0.0, 0.0, np.nan, 100.0],
            "Temp_A": [10.0, 10.0, 10.0, np.nan, 50.0],
        },
        index=idx,
    )

    res = impute_wide_fit_train_transform_all(
        df_wide=df,
        method_name="linear",
        end_training_date=idx[2],
    )

    assert float(res.df_imputed.loc[idx[3], "PM25_A"]) == 0.0
    assert float(res.df_imputed.loc[idx[3], "Temp_A"]) == 10.0

