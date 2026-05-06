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


def test_infer_end_training_date_uses_calendar_year_split():
    dates = pd.date_range("2016-01-01", "2020-12-31 23:00:00", freq="h")

    inferred = _infer_end_training_date(
        dates,
        split_config={
            "split_strategy": "calendar_year",
            "train_years": [2016, 2017, 2018],
            "val_years": [2019],
            "test_years": [2020],
        },
    )

    assert inferred == pd.Timestamp("2018-12-31 23:00:00")
