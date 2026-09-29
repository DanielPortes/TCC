import numpy as np
import pandas as pd
import pytest

from src.data.processing import resolve_holdout_split_dates
from src.data.thesis_dataset import (
    FEATURE_CONTRACTS,
    ThesisDatasetSpec,
    build_thesis_dataset,
    dataset_fingerprint,
)


def _raw_wide(n_hours: int = 24 * 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01 00:30", periods=n_hours, freq="h")
    pm25 = 10 + 3 * np.sin(np.arange(n_hours) / 6) + rng.normal(0, 1, n_hours)
    pm10 = 25 + 6 * np.cos(np.arange(n_hours) / 8) + rng.normal(0, 2, n_hours)
    df = pd.DataFrame({"PM2.5_Sapo": pm25, "PM10_Sapo": pm10}, index=idx)
    df.index.name = "Data e Hora"
    df.iloc[100:110, 0] = np.nan
    df.iloc[300:340, 0] = np.nan
    df.iloc[500:505, 1] = np.nan
    return df


def test_contract_columns_and_proxy_definition():
    raw = _raw_wide()
    cutoff = raw.index[600]
    out = build_thesis_dataset(raw, end_training_date=cutoff, spec=ThesisDatasetSpec(trim_rows=72))
    for col in ("PM2.5", "PM2.5__miss", "PM10", "PM10__miss", "PM10_proxy_exante", "PM10_trend_exante"):
        assert col in out.columns
    assert out.isna().sum().sum() == 0
    assert out["Data e Hora"].iloc[0] == raw.index[72]

    # proxy = PM10(t-24), tendencia = PM10(t-24) - PM10(t-27), sobre a serie imputada
    series = out.set_index("Data e Hora")["PM10"]
    row_time = series.index[100]
    lag24 = series.loc[row_time - pd.Timedelta(hours=24)]
    lag27 = series.loc[row_time - pd.Timedelta(hours=27)]
    got = out.set_index("Data e Hora").loc[row_time]
    assert got["PM10_proxy_exante"] == pytest.approx(lag24)
    assert got["PM10_trend_exante"] == pytest.approx(lag24 - lag27)


def test_contract_variants_drop_pm10_columns():
    raw = _raw_wide()
    cutoff = raw.index[600]
    no_proxy = build_thesis_dataset(
        raw, end_training_date=cutoff, spec=ThesisDatasetSpec(contract="pm10_history_no_decoder_proxy")
    )
    assert "PM10" in no_proxy.columns and "PM10_proxy_exante" not in no_proxy.columns
    time_only = build_thesis_dataset(
        raw, end_training_date=cutoff, spec=ThesisDatasetSpec(contract="pm25_time_only")
    )
    assert "PM10" not in time_only.columns and "PM10__miss" not in time_only.columns
    assert set(FEATURE_CONTRACTS) == {"clean_pm10_decoder_proxy", "pm10_history_no_decoder_proxy", "pm25_time_only"}


def test_no_anchor_after_cutoff_leaks_into_earlier_rows():
    """Alterar valores brutos posteriores ao corte nao pode mudar nenhuma linha <= corte."""
    raw = _raw_wide()
    cutoff = raw.index[600]
    base = build_thesis_dataset(raw, end_training_date=cutoff)

    tampered = raw.copy()
    tampered.iloc[601:, 0] = 999.0
    tampered.iloc[601:, 1] = 999.0
    other = build_thesis_dataset(tampered, end_training_date=cutoff)

    left = base[base["Data e Hora"] <= cutoff].reset_index(drop=True)
    right = other[other["Data e Hora"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def test_fold_dataset_matches_full_dataset_up_to_cutoff():
    """Truncar o bruto no fim da dobra nao altera o treino da dobra (base da HPO por dobra)."""
    raw = _raw_wide()
    train_end = raw.index[500]
    fold_end = raw.index[650]
    full = build_thesis_dataset(raw, end_training_date=train_end)
    fold = build_thesis_dataset(raw[raw.index <= fold_end], end_training_date=train_end)
    left = full[full["Data e Hora"] <= fold_end].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, fold.reset_index(drop=True))


def test_future_gap_is_forward_filled_not_interpolated():
    raw = _raw_wide()
    cutoff = raw.index[250]  # lacuna 300:340 cai depois do corte
    out = build_thesis_dataset(raw, end_training_date=cutoff).set_index("Data e Hora")
    gap = out.loc[raw.index[300]:raw.index[339], "PM2.5"]
    assert gap.nunique() == 1
    assert (out.loc[gap.index, "PM2.5__miss"] == 1.0).all()


def test_fingerprint_is_stable_and_sensitive():
    raw = _raw_wide()
    cutoff = raw.index[600]
    a = dataset_fingerprint(build_thesis_dataset(raw, end_training_date=cutoff))
    b = dataset_fingerprint(build_thesis_dataset(raw, end_training_date=cutoff))
    assert a["sha256"] == b["sha256"]
    tampered = raw.copy()
    tampered.iloc[200, 0] += 1.0
    c = dataset_fingerprint(build_thesis_dataset(tampered, end_training_date=cutoff))
    assert a["sha256"] != c["sha256"]


def test_date_split_strategy_separates_periods():
    dates = list(pd.date_range("2017-01-01", "2023-12-31", freq="D"))
    cfg = {
        "split_strategy": "dates",
        "train_end": "2019-10-21",
        "val_end": "2020-05-27",
    }
    train, val, test = resolve_holdout_split_dates(dates, split_cfg=cfg)
    assert max(train) == pd.Timestamp("2019-10-21")
    assert min(val) == pd.Timestamp("2019-10-22") and max(val) == pd.Timestamp("2020-05-27")
    assert min(test) == pd.Timestamp("2020-05-28") and max(test) == pd.Timestamp("2023-12-31")

    cfg["test_end"] = "2020-12-31"
    _, _, bounded = resolve_holdout_split_dates(dates, split_cfg=cfg)
    assert max(bounded) == pd.Timestamp("2020-12-31")


def test_date_split_strategy_validates_arguments():
    dates = list(pd.date_range("2020-01-01", periods=100, freq="D"))
    with pytest.raises(ValueError):
        resolve_holdout_split_dates(dates, split_cfg={"split_strategy": "dates", "train_end": "2020-02-01"})
    with pytest.raises(ValueError):
        resolve_holdout_split_dates(
            dates, split_cfg={"split_strategy": "dates", "train_end": "2020-03-01", "val_end": "2020-02-01"}
        )


def test_hpo_fold_preparation_uses_causal_builder(tmp_path):
    """A HPO por dobra deve refazer imputacao e proxies so com dados ate o corte da dobra."""
    from omegaconf import OmegaConf

    from scripts.thesis import protocol as P
    from src.training import trainer

    raw = _raw_wide(n_hours=24 * 60)
    csv = tmp_path / "OUTRAS_USINAS" / "sapo.csv"
    csv.parent.mkdir()
    raw.rename(columns=lambda c: c.replace("_Sapo", "")).reset_index().to_csv(csv, index=False)

    cfg = P.compose_cfg(P.CASES["lstm_direct__huber"], phase="hpo")
    OmegaConf.set_struct(cfg, False)
    cfg.data_source.data_root = str(tmp_path)
    cfg.data_source.raw_files = {"Sapo": "OUTRAS_USINAS/sapo.csv"}
    cfg.data_source.start_date = "2020-01-01 00:00:00"
    cfg.data_source.end_date = "2020-12-31 00:00:00"

    raw_wide = trainer._load_hpo_raw_wide(cfg)
    spec = trainer._thesis_spec_from_cfg(cfg)
    full_end = raw.index[-1]
    reference = build_thesis_dataset(raw_wide, end_training_date=full_end, spec=spec)

    dates = list(reference["Data e Hora"])
    train_dates, val_dates = dates[:600], dates[600:900]
    train_df, val_df = trainer._prepare_hpo_fold_processed_dataframes(
        cfg, raw_wide=raw_wide, train_dates=train_dates, val_dates=val_dates,
        reference_columns=list(reference.columns))

    assert list(train_df.columns) == list(reference.columns)
    assert len(train_df) == 600 and len(val_df) == 300
    # dentro do treino da dobra nada muda em relacao a construcao com corte no fim do treino
    fold_ref = build_thesis_dataset(raw_wide[raw_wide.index <= val_dates[-1]], end_training_date=train_dates[-1], spec=spec)
    expected = fold_ref[fold_ref["Data e Hora"].isin(train_dates)].reset_index(drop=True)
    pd.testing.assert_frame_equal(train_df.reset_index(drop=True), expected)
    # e a validacao usa propagacao (sem interpolar com ancoras posteriores ao corte)
    assert (val_df["PM10_proxy_exante"].notna()).all()
