"""Confronta o codigo do projeto com implementacoes de referencia independentes (formulas dos artigos).

Cada teste reimplementa a definicao publicada de forma simples (loops/numpy) e exige a mesma resposta
do codigo de producao. Referencias: Bahdanau et al. (2015), Huber (1964),
Diebold e Mariano (1995) com correcao de Harvey et al. (1997), Politis e Romano (1992), Chen e Guestrin (2016).
"""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.evaluation import metrics as M
from src.evaluation import stats as S
from src.models.lstm_direct import DirectLSTMLightningModule
from src.models.seq2seq_attention import Attention


# --------------------------------------------------------------------------- #
# Atencao
# --------------------------------------------------------------------------- #
def _bahdanau_reference(attn: Attention, query: torch.Tensor, keys: torch.Tensor):
    """e_ij = v^T tanh(W q + U h_j); alpha = softmax_j(e); c = sum_j alpha_j h_j (Bahdanau et al., 2015)."""
    W = attn.attn_W_h.weight.detach().double().numpy()      # (D, D)
    U = attn.attn_W_s.weight.detach().double().numpy()      # (D, E)
    v = attn.attn_v.detach().double().numpy().reshape(-1)  # (D,)
    q, h = query.double().numpy(), keys.double().numpy()
    batch, steps, _ = h.shape
    weights = np.zeros((batch, steps))
    context = np.zeros((batch, h.shape[2]))
    for b in range(batch):
        scores = np.array([v @ np.tanh(W @ q[b] + U @ h[b, j]) for j in range(steps)])
        exp = np.exp(scores - scores.max())
        weights[b] = exp / exp.sum()
        context[b] = weights[b] @ h[b]
    return context, weights


def test_additive_attention_matches_bahdanau_reference():
    torch.manual_seed(0)
    attn = Attention(hidden_dim_encoder=6, hidden_dim_decoder=5).eval()
    q, h = torch.randn(4, 5), torch.randn(4, 48, 6)
    context, weights = attn.compute_context(q, h, decoder_step_idx=0)
    ref_context, ref_weights = _bahdanau_reference(attn, q, h)
    np.testing.assert_allclose(weights.detach().numpy(), ref_weights, atol=1e-5)
    np.testing.assert_allclose(context.squeeze(1).detach().numpy(), ref_context, atol=1e-5)
    assert np.allclose(weights.detach().numpy().sum(axis=1), 1.0, atol=1e-6)


def test_seasonal_overrides_point_to_the_same_hour_of_previous_days():
    """Passo h (0-based) preve a hora t0+h+1; o mesmo horario de ontem esta no indice L-24+h e o de anteontem em L-48+h."""
    steps = 48
    encoder = torch.eye(steps).unsqueeze(0)  # o "estado" da posicao i e o vetor canonico e_i: contexto == pesos
    attn = Attention(hidden_dim_encoder=steps, hidden_dim_decoder=4)
    for h in (0, 5, 23):
        for mode, lag in (("lag24", 24), ("lag48", 48)):
            attn.set_override_mode(mode)
            context, weights = attn.compute_context(torch.zeros(1, 4), encoder, decoder_step_idx=h)
            assert int(weights.argmax()) == steps - lag + h
            assert torch.allclose(context.squeeze(), weights.squeeze())
    attn.set_override_mode("uniform")
    _, weights = attn.compute_context(torch.zeros(1, 4), encoder, decoder_step_idx=3)
    assert torch.allclose(weights, torch.full((1, steps), 1 / steps))


def test_lag_bucket_groups_are_aligned_with_seasonal_hours_and_normalized():
    steps, w = 48, 2
    attn = Attention(hidden_dim_encoder=steps, hidden_dim_decoder=4, group_mode="lag_buckets", group_window=w)
    for h in (0, 10, 23):
        groups = attn._lag_group_matrix(steps, h, torch.device("cpu"), torch.float32)
        assert torch.allclose(groups.sum(dim=1), torch.ones(groups.size(0)))
        support = [set(torch.nonzero(row).flatten().tolist()) for row in groups]
        assert support[0] == {steps - 1}                       # ultima observacao
        assert support[1] == set(range(steps - 6, steps))      # ultimas 6 h
        assert support[2] == set(range(steps - 24, steps))     # ultimas 24 h
        assert support[3] == set(range(steps - 24 + h - w, steps - 24 + h + w + 1)) & set(range(steps))  # ontem, mesma hora
        assert support[4] == set(range(h - w, h + w + 1)) & set(range(steps))                             # anteontem
        assert support[5] == set(range(0, steps - 24))         # restante


# --------------------------------------------------------------------------- #
# Perdas
# --------------------------------------------------------------------------- #
def _loss_module(loss_cfg):
    module = DirectLSTMLightningModule(input_dim=3, hidden_dim=4, num_layers=1, dropout=0.0, lr=1e-3, out_seq_len=6,
                                       loss_config=loss_cfg, ignore_imputed_target_for_loss=True,
                                       ignore_imputed_target_for_metrics=True)
    return module


def _batch(seed=0, b=32, h=6):
    g = torch.Generator().manual_seed(seed)
    mean_t, std_t = torch.full((b,), 10.0), torch.full((b,), 8.0)
    y_norm = torch.randn(b, h, generator=g) * 1.5
    means = torch.randn(b, h, generator=g)
    observed = torch.rand(b, h, generator=g) > 0.25
    return dict(target_normalized=y_norm, mean_target=mean_t, std_target=std_t, target_observed_mask=observed), means


def _run_loss(module, batch, means):
    module.predict_step = lambda b: (means, torch.ones_like(means))
    module._init_loss_functions()
    return float(module._compute_loss_and_metrics(batch, step_name="train"))


def test_huber_loss_matches_torch_reference_only_on_observed_targets():
    batch, means = _batch()
    delta = 1.7
    module = _loss_module({"type": "huber", "huber_delta": delta})
    ours = _run_loss(module, batch, means)
    mask = batch["target_observed_mask"]
    ref = F.huber_loss(means[mask], batch["target_normalized"][mask], delta=delta, reduction="mean")
    assert math.isclose(ours, float(ref), rel_tol=1e-5)


def test_weighted_l1_matches_manual_definition():
    batch, means = _batch(seed=3)
    cfg = {"type": "weighted_l1", "moderate_pollution_threshold": 15.0, "high_pollution_threshold": 35.0,
           "moderate_weight": 1.05, "high_weight": 1.10, "high_underestimate_factor": 1.5,
           "future_severity_boost": 0.0}
    ours = _run_loss(_loss_module(cfg), batch, means)

    y_norm, mask = batch["target_normalized"].numpy(), batch["target_observed_mask"].numpy()
    real = y_norm * 8.0 + 10.0
    pred = means.numpy()
    total, count = 0.0, 0
    for i in range(y_norm.shape[0]):
        for j in range(y_norm.shape[1]):
            if not mask[i, j]:
                continue
            w = 1.0
            if real[i, j] >= 15.0:
                w = 1.05
            if real[i, j] >= 35.0:
                w = 1.10
            if pred[i, j] < y_norm[i, j] and real[i, j] >= 35.0:
                w *= 1.5
            total += w * abs(pred[i, j] - y_norm[i, j])
            count += 1
    assert math.isclose(ours, total / count, rel_tol=1e-5)


def test_unobserved_targets_never_reach_the_loss():
    batch, means = _batch(seed=5)
    module = _loss_module({"type": "huber", "huber_delta": 1.0})
    base = _run_loss(module, batch, means)
    poisoned = {**batch, "target_normalized": torch.where(batch["target_observed_mask"], batch["target_normalized"],
                                                          torch.full_like(batch["target_normalized"], 1e4))}
    assert math.isclose(_run_loss(module, poisoned, means), base, rel_tol=1e-6)


# --------------------------------------------------------------------------- #
# Metricas e inferencia
# --------------------------------------------------------------------------- #
def test_error_metrics_match_scikit_learn():
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    rng = np.random.default_rng(0)
    y = rng.gamma(2.0, 6.0, 500)
    p = y + rng.normal(0, 3.0, 500)
    assert math.isclose(M.mae(y, p), mean_absolute_error(y, p), rel_tol=1e-9)
    assert math.isclose(M.rmse(y, p), math.sqrt(mean_squared_error(y, p)), rel_tol=1e-9)
    assert math.isclose(M.summarize(y, p)["r2"], r2_score(y, p), rel_tol=1e-9)


def test_wape_and_smape_follow_the_published_definitions():
    y = np.array([10.0, 20.0, 30.0, 0.0])
    p = np.array([12.0, 15.0, 33.0, 2.0])
    wape = np.abs(p - y).sum() / np.abs(y).sum() * 100
    smape = np.mean(2 * np.abs(p - y) / (np.abs(y) + np.abs(p))) * 100   # Makridakis (1993); Hyndman e Koehler (2006)
    got = M.summarize(y, p)
    assert math.isclose(got["wape"], wape, rel_tol=1e-9) and math.isclose(got["smape"], smape, rel_tol=1e-9)


def _origin_table(loss_values: np.ndarray) -> "pd.DataFrame":
    import pandas as pd

    idx = pd.date_range("2020-01-01", periods=len(loss_values), freq="h")
    return pd.DataFrame({"abs_sum": loss_values, "sq_sum": loss_values ** 2, "n": 1.0}, index=idx)


def _dm_reference(d: np.ndarray, lag: int) -> tuple[float, float]:
    """DM = d_bar / sqrt(LRV/T), LRV de Newey-West (nucleo de Bartlett); correcao HLN para h = 1 e t de Student."""
    from scipy import stats

    T = len(d)
    centered = d - d.mean()
    lrv = float(centered @ centered) / T
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * float(centered[k:] @ centered[:-k]) / T
    stat = d.mean() / math.sqrt(lrv / T) * math.sqrt((T - 1) / T)
    return stat, 2 * (1 - stats.t.cdf(abs(stat), df=T - 1))


def test_diebold_mariano_matches_textbook_formula():
    rng = np.random.default_rng(4)
    a = np.abs(rng.normal(0, 1.0, 600))
    b = np.abs(rng.normal(0, 1.15, 600))
    got = S.diebold_mariano(_origin_table(a), _origin_table(b), lag=23)
    stat, p = _dm_reference(a - b, lag=23)
    assert math.isclose(got.statistic, stat, rel_tol=1e-9) and math.isclose(got.p_value, p, rel_tol=1e-9)


def test_diebold_mariano_agrees_with_statsmodels_hac():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(9)
    e = np.zeros(800)
    noise = rng.normal(size=800)
    for t in range(1, 800):
        e[t] = 0.5 * e[t - 1] + noise[t]
    d = e + 0.15
    fit = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": 23, "use_correction": False})
    T = len(d)
    ref_stat = float(fit.tvalues[0]) * math.sqrt((T - 1) / T)
    table_a, table_b = _origin_table(d + 3.0), _origin_table(np.full(T, 3.0))
    got = S.diebold_mariano(table_a, table_b, lag=23)
    assert math.isclose(got.statistic, ref_stat, rel_tol=1e-6)


def test_block_bootstrap_ci_is_calibrated_under_dependence():
    """Cobertura do IC de 95% para o MAE verdadeiro de erros AR(1) (E|e| = sd * sqrt(2/pi))."""
    rng = np.random.default_rng(7)
    phi, n, reps = 0.6, 1500, 120
    truth = math.sqrt(1 / (1 - phi ** 2)) * math.sqrt(2 / math.pi)
    hits = 0
    for _ in range(reps):
        e, noise = np.zeros(n), rng.normal(size=n)
        for t in range(1, n):
            e[t] = phi * e[t - 1] + noise[t]
        _, lo, hi = S.block_bootstrap_ci(_origin_table(np.abs(e)), block_len=48, n_boot=300, seed=int(rng.integers(10**6)))
        hits += lo <= truth <= hi
    assert 0.88 <= hits / reps <= 1.0


# --------------------------------------------------------------------------- #
# XGBoost
# --------------------------------------------------------------------------- #
def test_absolute_error_objective_estimates_the_median_not_the_mean():
    import xgboost as xgb

    rng = np.random.default_rng(1)
    y = np.concatenate([rng.normal(10, 1, 950), rng.normal(200, 5, 50)]).astype(np.float32)  # cauda pesada
    X = rng.normal(size=(1000, 3)).astype(np.float32)
    booster = xgb.train({"objective": "reg:absoluteerror", "tree_method": "hist", "device": "cpu", "max_depth": 1,
                         "learning_rate": 1.0, "min_child_weight": 0}, xgb.DMatrix(X, label=y), num_boost_round=1)
    pred = float(np.mean(booster.predict(xgb.DMatrix(X))))
    assert abs(pred - np.median(y)) < 3.0 and abs(pred - y.mean()) > 5.0


# --------------------------------------------------------------------------- #
# Codificador recorrente
# --------------------------------------------------------------------------- #
def test_stepwise_encoder_equals_torch_lstm_when_the_feature_gate_is_identity():
    """O laco passo a passo (necessario para o portao contextual) deve reproduzir nn.LSTM sobre a sequencia inteira."""
    from src.models.seq2seq_attention import EncoderWithInputAttention

    torch.manual_seed(0)
    encoder = EncoderWithInputAttention(input_dim=7, hidden_dim=12, num_layers=2, dropout=0.0).eval()

    class Identity(torch.nn.Module):
        def forward(self, x_t, hidden, cell):
            return x_t, torch.ones_like(x_t)

    encoder.input_gate = Identity()
    x = torch.randn(3, 48, 7)
    outputs, hidden, cell, _ = encoder(x)
    with torch.no_grad():
        ref_out, (ref_h, ref_c) = encoder.lstm(encoder.layernorm(x))
    torch.testing.assert_close(outputs, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hidden, ref_h, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cell, ref_c, atol=1e-5, rtol=1e-5)


def test_bucket_uniform_override_is_the_structural_reference_of_lag_buckets():
    """A estrutura de faixas ja torna os pesos nao uniformes por posicao; a referencia justa e a media das faixas."""
    steps = 48
    attn = Attention(hidden_dim_encoder=steps, hidden_dim_decoder=4, group_mode="lag_buckets", group_window=2)
    encoder = torch.eye(steps).unsqueeze(0)
    for h in (0, 12):
        attn.set_override_mode("bucket_uniform")
        _, weights = attn.compute_context(torch.zeros(1, 4), encoder, decoder_step_idx=h)
        groups = attn._lag_group_matrix(steps, h, torch.device("cpu"), torch.float32)
        assert torch.allclose(weights.squeeze(0), groups.mean(dim=0)) and torch.isclose(weights.sum(), torch.tensor(1.0))
        assert float(weights[0, -1]) > 1 / steps        # a ultima hora pesa mais que 1/48 so pela estrutura das faixas
    plain = Attention(hidden_dim_encoder=steps, hidden_dim_decoder=4)
    plain.set_override_mode("bucket_uniform")
    with pytest.raises(ValueError):
        plain.compute_context(torch.zeros(1, 4), encoder)
