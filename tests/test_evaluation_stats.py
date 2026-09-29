import numpy as np
import pandas as pd
import pytest

from src.evaluation import stats as S


def _make_predictions(n_origins=600, horizon=24, bias=0.0, noise=1.0, seed=0, truth=None):
    rng = np.random.default_rng(seed)
    origins = pd.date_range("2020-06-01", periods=n_origins, freq="h")
    base = 10 + 4 * np.sin(np.arange(n_origins + horizon) / 12.0)
    rows = []
    for i, o in enumerate(origins):
        for h in range(1, horizon + 1):
            y = base[i + h] if truth is None else truth[i + h]
            rows.append((o + pd.Timedelta(hours=h), h, y, y + bias + rng.normal(0, noise)))
    df = pd.DataFrame(rows, columns=["datetime", "horizon_step", "y_true", "y_pred"])
    df["origin"] = df["datetime"] - pd.to_timedelta(df["horizon_step"], unit="h")
    return df


def test_origin_table_sums_match_direct_computation():
    df = _make_predictions(n_origins=50)
    table = S.origin_table(df)
    assert table["n"].sum() == len(df)
    assert table["abs_sum"].sum() / table["n"].sum() == pytest.approx(np.mean(np.abs(df.y_pred - df.y_true)))


def test_circular_block_indices_shape_and_range():
    rng = np.random.default_rng(0)
    idx = S.circular_block_indices(101, 24, 50, rng)
    assert idx.shape == (50, 101)
    assert idx.min() >= 0 and idx.max() < 101


def test_paired_bootstrap_detects_real_difference_and_ignores_null():
    truth = 10 + 4 * np.sin(np.arange(700) / 12.0)
    good = _make_predictions(noise=1.0, seed=1, truth=truth)
    bad = _make_predictions(noise=3.0, seed=2, truth=truth)
    clone = _make_predictions(noise=1.0, seed=1, truth=truth)

    real = S.paired_block_bootstrap(S.origin_table(good), S.origin_table(bad), n_boot=500, seed=3)
    assert real.estimate < 0 and real.ci_high < 0 and real.p_value < 0.05

    null = S.paired_block_bootstrap(S.origin_table(good), S.origin_table(clone), n_boot=500, seed=3)
    assert null.estimate == pytest.approx(0.0, abs=1e-12)
    assert null.ci_low <= 0.0 <= null.ci_high


def test_paired_bootstrap_rmse_and_invalid_metric():
    truth = 10 + 4 * np.sin(np.arange(700) / 12.0)
    a = S.origin_table(_make_predictions(noise=1.0, seed=1, truth=truth))
    b = S.origin_table(_make_predictions(noise=2.0, seed=2, truth=truth))
    assert S.paired_block_bootstrap(a, b, metric="rmse", n_boot=200).estimate < 0
    with pytest.raises(ValueError):
        S.paired_block_bootstrap(a, b, metric="r2")


def test_single_model_ci_contains_point_estimate():
    table = S.origin_table(_make_predictions(noise=1.5, seed=5))
    est, lo, hi = S.block_bootstrap_ci(table, n_boot=400, seed=1)
    assert lo <= est <= hi


def test_diebold_mariano_directionality():
    truth = 10 + 4 * np.sin(np.arange(700) / 12.0)
    good = S.origin_table(_make_predictions(noise=1.0, seed=1, truth=truth))
    bad = S.origin_table(_make_predictions(noise=3.0, seed=2, truth=truth))
    res = S.diebold_mariano(good, bad)
    assert res.mean_diff < 0 and res.p_value < 0.01
    same = S.diebold_mariano(good, good)
    assert same.mean_diff == 0.0


def test_align_predictions_intersects_keys_and_checks_truth():
    a = _make_predictions(n_origins=100, seed=1)
    b = _make_predictions(n_origins=100, seed=2).iloc[500:].reset_index(drop=True)
    aligned = S.align_predictions({"a": a, "b": b})
    assert len(aligned["a"]) == len(aligned["b"]) == len(b)
    bad = b.copy()
    bad["y_true"] += 1.0
    with pytest.raises(ValueError):
        S.align_predictions({"a": a, "b": bad})


def test_ensemble_averages_members():
    a = _make_predictions(n_origins=60, seed=1)
    b = a.copy()
    b["y_pred"] = a["y_pred"] + 2.0
    ens = S.ensemble_predictions([a, b])
    merged = ens.merge(a, on=["datetime", "horizon_step"], suffixes=("", "_a"))
    assert np.allclose(merged["y_pred"], merged["y_pred_a"] + 1.0)


def test_timeline_events_and_event_table():
    t = pd.date_range("2020-07-01", periods=12, freq="h")
    y = np.array([5, 40, 45, 38, 5, 5, 36, 5, 5, 50, 52, 5], dtype=float)
    p = np.array([5, 30, 35, 30, 5, 5, 30, 5, 5, 45, 40, 5], dtype=float)
    tl = pd.DataFrame({"datetime": t, "y_true": y, "y_pred": p})
    events = S.extract_events(tl, 35.0)
    assert [e.tolist() for e in events] == [[1, 2, 3], [6], [9, 10]]
    table = S.event_table(tl, events)
    assert table["mae"].tolist() == pytest.approx([(10 + 10 + 8) / 3, 6.0, (5 + 12) / 2])
    assert (table["under_rate"] == 1.0).all()
    assert table["peak_error"].tolist() == pytest.approx([-10.0, -6.0, -12.0])


def test_events_are_split_by_missing_hours():
    t = pd.to_datetime(["2020-07-01 00:00", "2020-07-01 01:00", "2020-07-01 03:00", "2020-07-01 04:00"])
    tl = pd.DataFrame({"datetime": t, "y_true": [40.0, 41.0, 42.0, 43.0], "y_pred": [1.0] * 4})
    assert [e.tolist() for e in S.extract_events(tl, 35.0)] == [[0, 1], [2, 3]]


def test_paired_event_bootstrap_counts_wins():
    a = pd.DataFrame({"mae": [8.0, 9.0, 7.0, 10.0]})
    b = pd.DataFrame({"mae": [12.0, 13.0, 9.0, 9.5]})
    out = S.paired_event_bootstrap(a, b, n_boot=500, seed=1)
    assert out["wins_a"] == 3 and out["n_events"] == 4
    assert out["estimate"] == pytest.approx(np.mean([-4, -4, -2, 0.5]))


def test_dynamics_metrics_perfect_and_smooth_predictions():
    t = pd.date_range("2020-07-01", periods=200, freq="h")
    y = 10 + 5 * np.sin(np.arange(200) / 3.0)
    perfect = S.dynamics_metrics(pd.DataFrame({"datetime": t, "y_true": y, "y_pred": y}))
    assert perfect["diff_corr"] == pytest.approx(1.0)
    assert perfect["direction_accuracy"] == pytest.approx(1.0)
    smooth = S.dynamics_metrics(pd.DataFrame({"datetime": t, "y_true": y, "y_pred": np.full(200, y.mean())}))
    assert smooth["diff_std_pred"] == pytest.approx(0.0)
    assert np.isnan(smooth["diff_corr"])
