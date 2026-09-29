import numpy as np
import pytest

from src.evaluation import metrics as M


def test_basic_metrics_match_definitions():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    p = np.array([12.0, 18.0, 33.0, 36.0])
    assert M.mae(y, p) == pytest.approx(2.75)
    assert M.rmse(y, p) == pytest.approx(np.sqrt((4 + 4 + 9 + 16) / 4))
    assert M.mbe(y, p) == pytest.approx(-0.25)
    assert M.wape(y, p) == pytest.approx(11.0 / 100.0 * 100.0)
    expected_smape = np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p))) * 100
    assert M.smape(y, p) == pytest.approx(expected_smape)
    assert M.r2(y, p) == pytest.approx(1 - 33.0 / 500.0)


def test_nonfinite_pairs_are_ignored():
    y = np.array([1.0, np.nan, 3.0])
    p = np.array([2.0, 5.0, np.inf])
    assert M.mae(y, p) == pytest.approx(1.0)
    assert M.summarize(y, p)["n"] == 1


def test_smape_zero_over_zero_is_zero_and_wape_needs_signal():
    assert M.smape([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert np.isnan(M.wape([0.0, 0.0], [1.0, 1.0]))


def test_wape_is_stable_for_low_targets_where_mape_explodes():
    y = np.array([1.0, 1.0, 50.0])
    p = np.array([3.0, 3.0, 50.0])
    assert M.mape(y, p) > 100.0  # 200% em dois de tres pontos
    assert M.wape(y, p) == pytest.approx(4.0 / 52.0 * 100.0)


def test_peak_metrics_use_threshold_inclusive():
    y = np.array([10.0, 35.0, 40.0, 50.0])
    p = np.array([10.0, 30.0, 45.0, 40.0])
    out = M.peak_metrics(y, p, 35.0)
    assert out["peak35_count"] == 3
    assert out["peak35_mae"] == pytest.approx((5 + 5 + 10) / 3)
    assert out["peak35_mbe"] == pytest.approx((-5 + 5 - 10) / 3)
    assert out["peak35_under_rate"] == pytest.approx(2 / 3)
    empty = M.peak_metrics(y, p, 100.0)
    assert empty["peak100_count"] == 0 and np.isnan(empty["peak100_mae"])


def test_summarize_reports_threshold_sensitivity():
    rng = np.random.default_rng(1)
    y = rng.gamma(3.0, 4.0, size=500)
    p = y * 0.8
    out = M.summarize(y, p)
    for key in ("mae", "rmse", "mape", "wape", "smape", "r2", "mbe", "std_ratio", "peak25_mae", "peak35_mae", "peak50_mae"):
        assert key in out
    assert out["std_ratio"] == pytest.approx(0.8, rel=1e-6)


def test_by_horizon_and_skill():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([2.0, 2.0, 5.0, 4.0])
    h = np.array([1, 1, 24, 24])
    out = M.by_horizon(y, p, h)
    assert out["h1_mae"] == pytest.approx(0.5)
    assert out["h24_mae"] == pytest.approx(1.0)
    assert np.isnan(out["h6_mae"])
    assert M.skill_score(2.0, 4.0) == pytest.approx(0.5)
    assert np.isnan(M.skill_score(1.0, 0.0))


def test_training_paths_expose_wape_and_smape():
    """As metricas de DL e XGBoost devem coincidir com src.evaluation.metrics."""
    from pipelines.tasks import model_tasks

    y = np.array([1.0, 4.0, 10.0, 35.0])
    p = np.array([2.0, 3.0, 12.0, 30.0])
    frame = model_tasks._compute_frame_metrics(y, p)
    assert frame["wape"] == pytest.approx(M.wape(y, p))
    assert frame["smape"] == pytest.approx(M.smape(y, p))

    from src.models.base import BaseLightningModule

    class _Dummy(BaseLightningModule):
        def predict_step(self, batch):  # pragma: no cover - nao usado
            raise NotImplementedError

    dl = _Dummy()._compute_overall_metrics(y, p)
    assert dl["wape"] == pytest.approx(M.wape(y, p))
    assert dl["smape"] == pytest.approx(M.smape(y, p))
    assert set(dl) >= {"mae", "rmse", "mape", "wape", "smape", "r2", "mbe"}
