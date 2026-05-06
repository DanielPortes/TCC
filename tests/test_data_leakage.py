import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.data.processing import (
    compute_station_stats,
    add_lag_features,
    create_walk_forward_splits,
    get_calendar_year_walk_forward_splits,
    get_walk_forward_splits,
    filter_dataframe_by_period,
    resolve_walk_forward_splits,
    resolve_holdout_split_dates,
    detect_future_feature_columns,
    validate_no_future_features,
    validate_temporal_split
)


class TestTemporalSplitIntegrity:
    def test_train_val_test_chronological_order(self):
        dates = pd.date_range('2020-01-01', '2020-12-31', freq='h')
        df = pd.DataFrame({
            'Data e Hora': dates,
            'Estacao': ['A'] * len(dates),
            'PM2.5': np.random.rand(len(dates)) * 50
        })
        unique_dates = sorted(df["Data e Hora"].unique())
        n_test = int(len(unique_dates) * 0.15)
        n_val = int(len(unique_dates) * 0.15)
        test_dates = unique_dates[-n_test:]
        val_dates = unique_dates[-(n_test + n_val):-n_test]
        train_dates = unique_dates[:-(n_test + n_val)]
        assert max(train_dates) < min(val_dates), "Treino deve ser anterior à validação"
        assert max(val_dates) < min(test_dates), "Validação deve ser anterior ao teste"
        assert len(set(train_dates) & set(val_dates)) == 0, "Treino e validação não devem se sobrepor"
        assert len(set(val_dates) & set(test_dates)) == 0, "Validação e teste não devem se sobrepor"

    def test_walk_forward_splits_no_leakage(self):
        dates = pd.date_range('2020-01-01', '2020-12-31', freq='h')
        df = pd.DataFrame({
            'Data e Hora': dates,
            'Estacao': ['A'] * len(dates),
            'PM2.5': np.random.rand(len(dates)) * 50
        })
        splits = create_walk_forward_splits(df, n_splits=3, val_size_ratio=0.15, min_train_size_ratio=0.5)
        for i, (train_dates, val_dates) in enumerate(splits):
            assert max(train_dates) < min(val_dates), f"Split {i}: treino deve ser anterior à validação"
            assert len(set(train_dates) & set(val_dates)) == 0, f"Split {i}: treino e validação se sobrepõem"
    
    def test_walk_forward_splits_with_embargo(self):
        dates = pd.date_range('2020-01-01', '2020-12-31', freq='h')
        df = pd.DataFrame({
            'Data e Hora': dates,
            'Estacao': ['A'] * len(dates),
            'PM2.5': np.random.rand(len(dates)) * 50
        })
        splits = create_walk_forward_splits(
            df,
            n_splits=2,
            val_size_ratio=0.1,
            min_train_size_ratio=0.5,
            embargo_size=24
        )
        for train_dates, val_dates in splits:
            validate_temporal_split(train_dates, val_dates, embargo_hours=24)

    def test_get_walk_forward_splits_accepts_date_sequences(self):
        dates = pd.date_range('2020-01-01', periods=100, freq='h')
        splits = get_walk_forward_splits(
            dates,
            n_splits=2,
            val_size_ratio=0.1,
            min_train_size_ratio=0.5,
            embargo_size=3,
        )

        assert len(splits) == 2
        for train_dates, val_dates in splits:
            assert max(train_dates) < min(val_dates)
            validate_temporal_split(train_dates, val_dates, embargo_hours=3)

    def test_calendar_year_holdout_preserves_full_years(self):
        dates = pd.date_range("2016-01-01", "2020-12-31 23:00:00", freq="h")

        train_dates, val_dates, test_dates = resolve_holdout_split_dates(
            dates,
            split_cfg={
                "split_strategy": "calendar_year",
                "train_years": [2016, 2017, 2018],
                "val_years": [2019],
                "test_years": [2020],
            },
        )

        assert min(train_dates) == pd.Timestamp("2016-01-01 00:00:00")
        assert max(train_dates) == pd.Timestamp("2018-12-31 23:00:00")
        assert min(val_dates) == pd.Timestamp("2019-01-01 00:00:00")
        assert max(val_dates) == pd.Timestamp("2019-12-31 23:00:00")
        assert min(test_dates) == pd.Timestamp("2020-01-01 00:00:00")
        assert max(test_dates) == pd.Timestamp("2020-12-31 23:00:00")

    def test_calendar_year_walk_forward_preserves_full_validation_years(self):
        dates = pd.date_range("2016-01-01", "2019-12-31 23:00:00", freq="h")

        splits = get_calendar_year_walk_forward_splits(dates, n_splits=3)

        assert len(splits) == 3
        expected = [
            ([2016], [2017]),
            ([2016, 2017], [2018]),
            ([2016, 2017, 2018], [2019]),
        ]
        for (train_dates, val_dates), (expected_train_years, expected_val_years) in zip(splits, expected):
            train_idx = pd.to_datetime(pd.Index(train_dates))
            val_idx = pd.to_datetime(pd.Index(val_dates))
            assert sorted(train_idx.year.unique().tolist()) == expected_train_years
            assert sorted(val_idx.year.unique().tolist()) == expected_val_years
            assert val_idx.min().strftime("%m-%d %H:%M:%S") == "01-01 00:00:00"
            assert val_idx.max().strftime("%m-%d %H:%M:%S") == "12-31 23:00:00"
            validate_temporal_split(train_dates, val_dates)

    def test_calendar_year_walk_forward_uses_most_recent_folds_when_limited(self):
        dates = pd.date_range("2016-01-01", "2019-12-31 23:00:00", freq="h")

        splits = get_calendar_year_walk_forward_splits(dates, n_splits=2)

        assert len(splits) == 2
        assert sorted(pd.to_datetime(pd.Index(splits[0][1])).year.unique().tolist()) == [2018]
        assert sorted(pd.to_datetime(pd.Index(splits[1][1])).year.unique().tolist()) == [2019]

    def test_calendar_year_walk_forward_honors_zero_splits(self):
        dates = pd.date_range("2016-01-01", "2019-12-31 23:00:00", freq="h")

        splits = get_calendar_year_walk_forward_splits(dates, n_splits=0)

        assert splits == []

    def test_resolve_walk_forward_splits_uses_annual_strategy_for_calendar_holdout(self):
        dates = pd.date_range("2016-01-01", "2019-12-31 23:00:00", freq="h")

        splits = resolve_walk_forward_splits(
            dates,
            split_cfg={
                "split_strategy": "calendar_year",
                "n_splits_validation": 2,
                "cv_min_train_years": 1,
                "cv_val_years_per_split": 1,
            },
        )

        assert len(splits) == 2
        assert sorted(pd.to_datetime(pd.Index(splits[0][1])).year.unique().tolist()) == [2018]
        assert sorted(pd.to_datetime(pd.Index(splits[1][1])).year.unique().tolist()) == [2019]


class TestNormalizationNoLeakage:
    def test_stats_computed_only_on_train(self):
        train_df = pd.DataFrame({
            'Estacao': ['A'] * 100,
            'PM2.5': np.random.rand(100) * 10,
            'Temperatura': np.random.rand(100) * 20
        })
        test_df = pd.DataFrame({
            'Estacao': ['A'] * 50,
            'PM2.5': np.random.rand(50) * 100 + 50,
            'Temperatura': np.random.rand(50) * 100 + 50
        })
        numeric_cols = ['PM2.5', 'Temperatura']
        train_stats = compute_station_stats(train_df, numeric_cols)
        mean_pm25 = train_stats['A'][0][0]
        assert 0 < mean_pm25 < 15, f"Média PM2.5 deve refletir treino (~5), mas é {mean_pm25}"


class TestLagFeaturesNoLeakage:
    def test_lag_uses_only_past_values(self):
        df = pd.DataFrame({
            'Data e Hora': pd.date_range('2020-01-01', periods=100, freq='h'),
            'Estacao': ['A'] * 100,
            'PM2.5': np.arange(100)
        })
        df_lagged = add_lag_features(df, col='PM2.5', lags=[1, 2, 3])
        assert df_lagged.iloc[5]['PM2.5_lag_1'] == 4, "Lag 1 deve ser o valor anterior"
        assert df_lagged.iloc[5]['PM2.5_lag_2'] == 3, "Lag 2 deve ser o valor 2 passos atrás"
        assert df_lagged.iloc[5]['PM2.5_lag_3'] == 2, "Lag 3 deve ser o valor 3 passos atrás"
        assert pd.isna(df_lagged.iloc[0]['PM2.5_lag_1']), "Primeira linha de lag deve ser NaN"
        assert pd.isna(df_lagged.iloc[1]['PM2.5_lag_2']), "Segunda linha de lag_2 deve ser NaN"

    def test_lag_respects_station_boundaries(self):
        df = pd.DataFrame({
            'Data e Hora': pd.date_range('2020-01-01', periods=10, freq='h').tolist() * 2,
            'Estacao': ['A'] * 10 + ['B'] * 10,
            'PM2.5': list(range(10)) + list(range(100, 110))
        })
        df_lagged = add_lag_features(df, col='PM2.5', lags=[1], groupby_cols=['Estacao'])
        station_b_first = df_lagged[df_lagged['Estacao'] == 'B'].iloc[0]
        assert pd.isna(station_b_first['PM2.5_lag_1']), "Primeira linha de B não deve ter lag de A"


class TestImputationTemporalSafety:
    def test_linear_imputation_forward_only(self):
        dates = pd.date_range('2020-01-01', periods=10, freq='h')
        values = [1.0, np.nan, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0, 10.0]
        df = pd.DataFrame({'Data e Hora': dates, 'value': values})
        df_imputed = df.copy()
        df_imputed['value'] = df_imputed['value'].interpolate(method='linear', limit_direction='forward')
        assert not pd.isna(df_imputed.iloc[1]['value']), "Índice 1 deve ser imputado"
        assert 1.0 < df_imputed.iloc[1]['value'] < 4.0, "Interpolação deve estar entre 1 e 4"

    def test_ffill_uses_only_past(self):
        dates = pd.date_range('2020-01-01', periods=10, freq='h')
        values = [1.0, np.nan, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0, 10.0]
        df = pd.DataFrame({'Data e Hora': dates, 'value': values})
        df_imputed = df.copy()
        df_imputed['value'] = df_imputed['value'].ffill()
        assert df_imputed.iloc[1]['value'] == 1.0, "Deve usar valor anterior (1.0)"
        assert df_imputed.iloc[2]['value'] == 1.0, "Deve usar valor anterior (1.0)"
        assert df_imputed.iloc[5]['value'] == 5.0, "Deve usar valor anterior (5.0)"

class TestCovidPeriodFiltering:
    def test_exclude_covid_period(self):
        dates = pd.date_range('2019-01-01', '2022-12-31', freq='D')
        df = pd.DataFrame({
            'Data e Hora': dates,
            'Estacao': ['A'] * len(dates),
            'PM2.5': np.random.rand(len(dates)) * 50
        })
        df_filtered = filter_dataframe_by_period(
            df=df,
            start_date='2019-01-01',
            end_date='2022-12-31',
            exclude_covid=True
        )
        covid_start = pd.to_datetime('2020-03-01')
        covid_end = pd.to_datetime('2021-06-30')
        dates_in_filtered = df_filtered['Data e Hora'].unique()
        covid_dates_present = [d for d in dates_in_filtered if covid_start <= d <= covid_end]
        assert len(covid_dates_present) == 0, "Período COVID deve ser excluído"


class TestFeatureLeakageGuards:
    def test_detect_future_feature_columns(self):
        cols = ["Data e Hora", "Estacao", "PM2.5", "PM2.5_lead_1", "target_t+1", "lag_-1"]
        flagged = detect_future_feature_columns(cols)
        assert "PM2.5_lead_1" in flagged
        assert "target_t+1" in flagged
        assert "lag_-1" in flagged

    def test_validate_no_future_features_raises(self):
        df = pd.DataFrame(columns=["Data e Hora", "Estacao", "future_pm25"])
        with pytest.raises(ValueError):
            validate_no_future_features(df)


class TestEmbargoValidation:
    def test_validate_temporal_split_embargo(self):
        dates = pd.date_range("2020-01-01", periods=10, freq="h")
        train_dates = dates[:5]
        val_dates = dates[7:]
        validate_temporal_split(train_dates, val_dates, embargo_hours=2)
        with pytest.raises(ValueError):
            validate_temporal_split(train_dates, dates[6:], embargo_hours=3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

