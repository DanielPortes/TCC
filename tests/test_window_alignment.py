"""Alinhamento temporal das janelas: historico ate t, alvo de t+1 a t+24, covariaveis futuras causais.

Serie sintetica em que PM2,5(t) = indice de t, o que torna cada valor rastreavel. Os tres construtores de janela
(LSTM direta, Seq2Seq e XGBoost/Ridge) devem produzir o mesmo historico, o mesmo alvo e as mesmas covariaveis futuras.
"""
import numpy as np
import pandas as pd
import pytest

from pipelines.tasks import model_tasks
from src.data import processing
from src.training.trainer import MODEL_CLASSES

IN_LEN, OUT_LEN, START = 48, 24, 120


@pytest.fixture(scope="module")
def frame():
    n = 400
    idx = pd.date_range("2020-01-01 00:30", periods=n, freq="h")
    df = pd.DataFrame({"Data e Hora": idx, "Estacao": "Sapo", "PM2.5": np.arange(n, dtype=float), "PM2.5__miss": 0.0,
                       "PM10": np.arange(n, dtype=float) * 2.0, "PM10__miss": 0.0,
                       "sin_24h_harm1": np.sin(np.arange(n) / 24 * 2 * np.pi), "cos_24h_harm1": np.cos(np.arange(n) / 24 * 2 * np.pi)})
    df["PM10_proxy_exante"] = df["PM10"].shift(24)
    df["PM10_trend_exante"] = df["PM10"].shift(24) - df["PM10"].shift(27)
    return df.dropna().reset_index(drop=True)


def _nn_item(frame, model_name, position):
    cols = sorted(c for c in frame.columns if c not in ["Data e Hora", "Estacao"])
    stats = processing.compute_station_stats(frame, cols, ignore_imputed_values=False)
    _, dataset_class = MODEL_CLASSES[model_name]
    ds = dataset_class(frame, IN_LEN, OUT_LEN, "PM2.5", stats, return_dates=True, device="cpu", fast_indexing=False,
                       return_station=True, decoder_exog_allowlist_prefixes=["sin_", "cos_"],
                       decoder_exog_allowlist_exact=["PM10_proxy_exante", "PM10_trend_exante"],
                       decoder_exog_mode="known_future", include_station_features=True, window_stride=1)
    mean, std = (np.asarray(v, float) for v in stats["Sapo"])
    return ds[position], cols, mean, std


@pytest.mark.parametrize("model_name", ["lstm_direct", "seq2seq_attention"])
def test_neural_windows_end_at_t_and_target_starts_at_t_plus_1(frame, model_name):
    item, cols, mean, std = _nn_item(frame, model_name, START)
    key = "input" if "input" in item else "encoder_input"
    history = item[key].numpy()[:, :len(cols)] * std + mean
    pm25 = history[:, cols.index("PM2.5")]
    values = frame["PM2.5"].to_numpy()
    np.testing.assert_allclose(pm25, values[START:START + IN_LEN], atol=1e-3)                 # historico ate t
    target = item["target_normalized"].numpy() * float(item["std_target"]) + float(item["mean_target"])
    np.testing.assert_allclose(target, values[START + IN_LEN:START + IN_LEN + OUT_LEN], atol=1e-3)  # t+1..t+24
    dates = pd.to_datetime(np.asarray(item["dates"]))
    assert dates[0] == frame["Data e Hora"].iloc[START + IN_LEN] and dates[0] - frame["Data e Hora"].iloc[START + IN_LEN - 1] == pd.Timedelta(hours=1)


def test_xgboost_windows_match_neural_windows_and_future_covariates_are_causal(frame):
    X, y, meta = model_tasks.create_xgboost_features(
        frame, "PM2.5", IN_LEN, OUT_LEN, return_metadata=True, append_known_future_inputs=True,
        known_future_mode="strict_causal", known_future_allowlist_prefixes=["sin_", "cos_"],
        known_future_allowlist_exact=["PM10_proxy_exante", "PM10_trend_exante"], window_stride=1,
        include_historical_target=True, include_station_features=True)
    values = frame["PM2.5"].to_numpy()
    np.testing.assert_allclose(y[START], values[START + IN_LEN:START + IN_LEN + OUT_LEN], atol=1e-6)
    n_past_cols = 9                                   # 8 colunas numericas + identificador da estacao
    assert X.shape[1] == n_past_cols * IN_LEN + 5 * OUT_LEN      # 5 covariaveis futuras: 2 proxies, sin, cos, estacao
    # bloco do historico (atributo x tempo): PM2,5 e a 5a coluna em ordem alfabetica e termina em t; nada posterior a t
    pm25_block = X[START, 4 * IN_LEN:5 * IN_LEN]
    np.testing.assert_allclose(pm25_block, values[START:START + IN_LEN])
    assert pm25_block.max() < values[START + IN_LEN]
    future_start = n_past_cols * IN_LEN
    proxy_block = X[START, future_start:future_start + OUT_LEN]         # primeira covariavel futura: PM10_proxy_exante
    np.testing.assert_allclose(proxy_block, frame["PM10_proxy_exante"].to_numpy()[START + IN_LEN:START + IN_LEN + OUT_LEN])
    # proxy PM10(t-24) de cada horizonte h aponta para um instante <= t (nunca para o futuro)
    proxy = frame["PM10_proxy_exante"].to_numpy()
    pm10 = frame["PM10"].to_numpy()
    rows = np.arange(START + IN_LEN, START + IN_LEN + OUT_LEN)
    np.testing.assert_allclose(proxy[rows], pm10[rows - 24])
    assert (rows - 24 <= START + IN_LEN - 1).all()
