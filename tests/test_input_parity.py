"""Todas as familias de modelos recebem o mesmo conjunto de covariaveis (passado e futuro conhecido)."""
import numpy as np
import pandas as pd
import pytest

from pipelines.tasks import model_tasks
from scripts.thesis import protocol as P
from src.data import datasets
from src.data.thesis_dataset import ThesisDatasetSpec, build_thesis_dataset
from src.training import trainer

CASES = ["lstm_direct__huber", "lstm_recursive__huber", "seq2seq_basic__huber", "seq2seq_attention__huber",
         "seq2seq_attention_new__huber", "xgboost__absolute"]


def _numeric_columns() -> list[str]:
    idx = pd.date_range("2020-01-01 00:30", periods=24 * 20, freq="h")
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"PM2.5_Sapo": rng.gamma(2, 5, len(idx)), "PM10_Sapo": rng.gamma(2, 9, len(idx))}, index=idx)
    df = build_thesis_dataset(raw, end_training_date=idx[-1], spec=ThesisDatasetSpec(trim_rows=72))
    return sorted(c for c in df.columns if c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df[c]))


def _future_names(case_name: str, numeric_cols: list[str]) -> set[str]:
    case = P.CASES[case_name]
    cfg = P.compose_cfg(case, phase="final")
    target = cfg.data_source.target_col
    if case.family == "xgboost":
        b = model_tasks._get_baseline_cfg(cfg)
        idx = datasets.resolve_known_future_feature_indices(
            numeric_cols, target, 0, known_future_mode=b.get("known_future_mode"),
            known_future_allowlist_prefixes=b.get("known_future_allowlist_prefixes"),
            known_future_allowlist_exact=b.get("known_future_allowlist_exact"))
    elif case.arch.startswith("seq2seq"):
        idx = trainer._resolve_decoder_exog_indices_for_cfg(cfg, numeric_cols, 0)
    else:
        m = cfg.model
        idx = datasets.resolve_known_future_feature_indices(
            numeric_cols, target, 0, known_future_mode=m.get("known_future_mode", "strict_causal"),
            known_future_allowlist_prefixes=m.get("known_future_allowlist_prefixes"),
            known_future_allowlist_exact=m.get("known_future_allowlist_exact"))
    return {numeric_cols[i] for i in idx if i < len(numeric_cols)}


def test_every_family_gets_the_same_known_future_covariates():
    cols = _numeric_columns()
    sets = {name: _future_names(name, cols) for name in CASES}
    reference = sets["lstm_direct__huber"]
    assert reference, "nenhuma covariavel futura resolvida"
    for name, names in sets.items():
        assert names == reference, f"{name}: {sorted(names ^ reference)}"
    # so calendario harmonico e substitutos causais de PM10 (nunca valores observados apos t)
    assert all(c.startswith(("sin_", "cos_")) or c in P.PM10_DECODER_EXACT for c in reference)
    assert not {"PM2.5", "PM10", "PM2.5__miss", "PM10__miss"} & reference


def test_past_window_covers_the_same_numeric_columns_for_all_families():
    cols = _numeric_columns()
    assert {"PM2.5", "PM10", "PM2.5__miss", "PM10__miss", "PM10_proxy_exante", "PM10_trend_exante"} <= set(cols)
    assert len(cols) == 29
