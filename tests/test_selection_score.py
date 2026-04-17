import math

import pytest

from src.models.base import _coerce_selection_metric_cfg, _compute_peak_subset_metrics


def test_coerce_selection_metric_cfg_uses_tcc_defaults():
    cfg = _coerce_selection_metric_cfg({})

    assert cfg == {
        "peak_threshold": 35.0,
        "loss_weight": 0.4,
        "peak_mae_weight": 0.4,
        "peak_mbe_weight": 0.2,
    }


def test_compute_peak_subset_metrics_uses_peak_subset_when_available():
    metrics = _compute_peak_subset_metrics(
        y_true=[10.0, 40.0, 50.0],
        y_pred=[12.0, 35.0, 55.0],
        peak_threshold=35.0,
    )

    assert metrics["peak_count"] == 2
    assert metrics["peak_mae"] == pytest.approx(5.0)
    assert metrics["peak_mbe"] == pytest.approx(0.0)


def test_compute_peak_subset_metrics_falls_back_to_overall_when_no_peaks():
    metrics = _compute_peak_subset_metrics(
        y_true=[10.0, 20.0, 30.0],
        y_pred=[11.0, 18.0, 33.0],
        peak_threshold=35.0,
    )

    assert metrics["peak_count"] == 0
    assert metrics["peak_mae"] == pytest.approx(metrics["overall_mae"])
    assert metrics["peak_mbe"] == pytest.approx(metrics["overall_mbe"])
    assert math.isclose(metrics["overall_mae"], 2.0)
