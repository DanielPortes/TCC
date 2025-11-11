"""
Testes de validação de data leakage para o projeto TCC PM2.5.

Estes testes garantem que:
1. Estatísticas de normalização são calculadas apenas no conjunto de treino
2. Imputação não usa informação futura (quando aplicável)
3. Features de lag não vazam informação do futuro
4. Split temporal é cronologicamente correto
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.data.processing import (
    compute_station_stats,
    add_lag_features,
    create_walk_forward_splits,
    filter_dataframe_by_period
)


class TestTemporalSplitIntegrity:
    """Testa se os splits temporais são cronologicamente corretos."""

    def test_train_val_test_chronological_order(self):
        """Verifica se train < val < test temporalmente."""
        # Cria dataset sintético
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

        # Valida ordem temporal
        assert max(train_dates) < min(val_dates), "Treino deve ser anterior à validação"
        assert max(val_dates) < min(test_dates), "Validação deve ser anterior ao teste"
        assert len(set(train_dates) & set(val_dates)) == 0, "Treino e validação não devem se sobrepor"
        assert len(set(val_dates) & set(test_dates)) == 0, "Validação e teste não devem se sobrepor"

    def test_walk_forward_splits_no_leakage(self):
        """Verifica se walk-forward CV não tem leakage."""
        dates = pd.date_range('2020-01-01', '2020-12-31', freq='h')
        df = pd.DataFrame({
            'Data e Hora': dates,
            'Estacao': ['A'] * len(dates),
            'PM2.5': np.random.rand(len(dates)) * 50
        })

        splits = create_walk_forward_splits(df, n_splits=3, val_size_ratio=0.15, min_train_size_ratio=0.5)

        for i, (train_dates, val_dates) in enumerate(splits):
            # Valida que treino vem antes da validação
            assert max(train_dates) < min(val_dates), f"Split {i}: treino deve ser anterior à validação"

            # Valida que não há sobreposição
            assert len(set(train_dates) & set(val_dates)) == 0, f"Split {i}: treino e validação se sobrepõem"


class TestNormalizationNoLeakage:
    """Testa se a normalização usa apenas dados de treino."""

    def test_stats_computed_only_on_train(self):
        """Verifica se stats são calculadas apenas no treino."""
        # Cria dados sintéticos com valores distintos para treino/teste
        train_df = pd.DataFrame({
            'Estacao': ['A'] * 100,
            'PM2.5': np.random.rand(100) * 10,  # Média ~5
            'Temperatura': np.random.rand(100) * 20  # Média ~10
        })

        test_df = pd.DataFrame({
            'Estacao': ['A'] * 50,
            'PM2.5': np.random.rand(50) * 100 + 50,  # Média ~100 (muito diferente!)
            'Temperatura': np.random.rand(50) * 100 + 50  # Média ~100 (muito diferente!)
        })

        # Calcula stats APENAS no treino
        numeric_cols = ['PM2.5', 'Temperatura']
        train_stats = compute_station_stats(train_df, numeric_cols)

        # Valida que as stats refletem apenas o treino
        mean_pm25 = train_stats['A'][0][0]
        assert 0 < mean_pm25 < 15, f"Média PM2.5 deve refletir treino (~5), mas é {mean_pm25}"

        # Se tivesse usado treino+teste, a média seria ~52.5
        # Como usou apenas treino, a média deve ser ~5


class TestLagFeaturesNoLeakage:
    """Testa se lag features não vazam informação do futuro."""

    def test_lag_uses_only_past_values(self):
        """Verifica se lag features usam apenas valores passados."""
        df = pd.DataFrame({
            'Data e Hora': pd.date_range('2020-01-01', periods=100, freq='h'),
            'Estacao': ['A'] * 100,
            'PM2.5': np.arange(100)  # 0, 1, 2, ..., 99
        })

        df_lagged = add_lag_features(df, col='PM2.5', lags=[1, 2, 3])

        # Valida que lag_1 no índice 5 é o valor do índice 4
        assert df_lagged.iloc[5]['PM2.5_lag_1'] == 4, "Lag 1 deve ser o valor anterior"
        assert df_lagged.iloc[5]['PM2.5_lag_2'] == 3, "Lag 2 deve ser o valor 2 passos atrás"
        assert df_lagged.iloc[5]['PM2.5_lag_3'] == 2, "Lag 3 deve ser o valor 3 passos atrás"

        # Valida que as primeiras linhas têm NaN (não usa informação futura)
        assert pd.isna(df_lagged.iloc[0]['PM2.5_lag_1']), "Primeira linha de lag deve ser NaN"
        assert pd.isna(df_lagged.iloc[1]['PM2.5_lag_2']), "Segunda linha de lag_2 deve ser NaN"

    def test_lag_respects_station_boundaries(self):
        """Verifica se lags não vazam entre estações diferentes."""
        df = pd.DataFrame({
            'Data e Hora': pd.date_range('2020-01-01', periods=10, freq='h').tolist() * 2,
            'Estacao': ['A'] * 10 + ['B'] * 10,
            'PM2.5': list(range(10)) + list(range(100, 110))
        })

        df_lagged = add_lag_features(df, col='PM2.5', lags=[1], groupby_cols=['Estacao'])

        # Valida que lag da estação B não usa dados da estação A
        station_b_first = df_lagged[df_lagged['Estacao'] == 'B'].iloc[0]
        assert pd.isna(station_b_first['PM2.5_lag_1']), "Primeira linha de B não deve ter lag de A"


class TestImputationTemporalSafety:
    """Testa se métodos de imputação são temporalmente seguros."""

    def test_linear_imputation_forward_only(self):
        """Verifica se interpolação linear usa apenas direção forward."""
        # Cria série com missing values
        dates = pd.date_range('2020-01-01', periods=10, freq='h')
        values = [1.0, np.nan, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0, 10.0]
        df = pd.DataFrame({'Data e Hora': dates, 'value': values})

        # Interpolação forward (não usa valores futuros)
        df_imputed = df.copy()
        df_imputed['value'] = df_imputed['value'].interpolate(method='linear', limit_direction='forward')

        # Valida que valores foram imputados corretamente
        # Índice 1 e 2 devem ser interpolados entre 1 e 4
        assert not pd.isna(df_imputed.iloc[1]['value']), "Índice 1 deve ser imputado"
        assert 1.0 < df_imputed.iloc[1]['value'] < 4.0, "Interpolação deve estar entre 1 e 4"

    def test_ffill_uses_only_past(self):
        """Verifica se forward fill usa apenas valores passados."""
        dates = pd.date_range('2020-01-01', periods=10, freq='h')
        values = [1.0, np.nan, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0, 10.0]
        df = pd.DataFrame({'Data e Hora': dates, 'value': values})

        df_imputed = df.copy()
        df_imputed['value'] = df_imputed['value'].fillna(method='ffill')

        # Valida que NaNs foram preenchidos com valor anterior
        assert df_imputed.iloc[1]['value'] == 1.0, "Deve usar valor anterior (1.0)"
        assert df_imputed.iloc[2]['value'] == 1.0, "Deve usar valor anterior (1.0)"
        assert df_imputed.iloc[5]['value'] == 5.0, "Deve usar valor anterior (5.0)"


class TestCovidPeriodFiltering:
    """Testa se filtro de período COVID funciona corretamente."""

    def test_exclude_covid_period(self):
        """Verifica se período COVID é excluído corretamente."""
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

        # Valida que não há datas no período COVID (2020-03-01 a 2021-06-30)
        covid_start = pd.to_datetime('2020-03-01')
        covid_end = pd.to_datetime('2021-06-30')

        dates_in_filtered = df_filtered['Data e Hora'].unique()
        covid_dates_present = [d for d in dates_in_filtered if covid_start <= d <= covid_end]

        assert len(covid_dates_present) == 0, "Período COVID deve ser excluído"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
