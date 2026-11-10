"""O valor observado gravado em float32 não pode tirar horas dos cortes de pico."""
import pandas as pd

from src.evaluation import stats as S


def test_load_window_predictions_rounds_observed_values(tmp_path):
    path = tmp_path / "test_predictions_window_level.csv"
    pd.DataFrame({"datetime": pd.date_range("2021-01-01", periods=3, freq="h"), "horizon_step": [1, 1, 1],
                  "y_true": [34.9999962, 35.0, 24.9999981], "y_pred": [30.0, 30.0, 20.0]}).to_csv(path, index=False)
    loaded = S.load_window_predictions(path)
    assert int((loaded["y_true"] >= 35).sum()) == 2
    assert int((loaded["y_true"] >= 25).sum()) == 3
