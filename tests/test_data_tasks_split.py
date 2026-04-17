import pandas as pd
import pytest

from pipelines.tasks.data_tasks import _infer_end_training_date


def test_infer_end_training_date_reserves_validation_and_test_windows():
    dates = pd.date_range("2021-01-01", periods=10, freq="h")

    inferred = _infer_end_training_date(dates, val_ratio=0.2, test_ratio=0.2)

    assert inferred == dates[5]


def test_infer_end_training_date_rejects_too_small_datasets():
    dates = pd.date_range("2021-01-01", periods=2, freq="h")

    with pytest.raises(ValueError):
        _infer_end_training_date(dates, val_ratio=0.25, test_ratio=0.25)
