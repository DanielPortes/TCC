import numpy as np
import pytest

from scripts.thesis import xgb_runner as R

PARAMS = {"max_bin": 64, "max_depth": 3, "learning_rate": 0.1, "subsample": 1.0, "colsample_bytree": 1.0}


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("THESIS_XGB_DEVICE", "cpu")


def _data(seed=0, n=600, f=8, h=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, f)).astype(np.float32)
    y = np.stack([X[:, k] * 2 + rng.normal(0, 0.1, n) for k in range(h)], axis=1).astype(np.float32)
    observed = rng.random((n, h)) > 0.3
    return X, y, observed


def test_unobserved_labels_do_not_influence_training():
    """Peso zero == alvo fora da perda, como a mascara das redes: rotulos imputados nao podem vazar."""
    X, y, obs = _data()
    Xv, yv, ov = _data(seed=1, n=200)
    native = R.native_params(PARAMS, seed=3)
    a = R.train_horizon_boosters(native, X, y, obs, Xv, yv, ov, rounds=30, early=30)
    poisoned = np.where(obs, y, 1e6).astype(np.float32)
    b = R.train_horizon_boosters(native, X, poisoned, obs, Xv, np.where(ov, yv, -1e6).astype(np.float32), ov,
                                 rounds=30, early=30)
    np.testing.assert_allclose(R.predict_horizons(a, Xv), R.predict_horizons(b, Xv))


def test_horizon_models_use_all_rows_observed_at_that_horizon():
    X, y, obs = _data()
    Xv, yv, ov = _data(seed=1, n=200)
    boosters = R.train_horizon_boosters(R.native_params(PARAMS, seed=3), X, y, obs, Xv, yv, ov, rounds=60, early=10)
    pred = R.predict_horizons(boosters, Xv)
    assert pred.shape == (200, 3) and len(boosters) == 3
    err = np.abs(pred - yv)[ov].mean()
    assert err < np.abs(yv[ov] - yv[ov].mean()).mean() * 0.5  # aprende o sinal com so 70% dos alvos observados


def test_gpu_out_of_memory_is_reported_not_silently_moved_to_cpu(monkeypatch):
    import xgboost as xgb

    def boom(*a, **k):
        raise xgb.core.XGBoostError("device_vector.cu: out of memory")

    monkeypatch.setattr(R.xgb, "train", boom)
    X, y, obs = _data(n=50)
    with pytest.raises(R.XGBGpuMemoryError):
        R.train_horizon_boosters(R.native_params(PARAMS, seed=1), X, y, obs, X, y, obs, rounds=5, early=2)
