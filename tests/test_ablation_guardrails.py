from types import SimpleNamespace

from omegaconf import OmegaConf

from pipelines.flows.main_experiment import (
    _apply_ablation_guardrails,
    _baseline_cache_is_current,
    _baseline_signature,
    _cache_disabled_for_cfg,
    _get_data_config_key,
    _get_data_config_key_from_dict,
)
from scripts.ablation.run_tcc_ablation import _apply_winner_state, _build_common_overrides


def test_apply_ablation_guardrails_forces_exclude_covid_false():
    cfg = OmegaConf.create(
        {
            "period": {"exclude_covid_period": True},
            "data_source": {"exclude_covid_period": True},
        }
    )

    guarded = _apply_ablation_guardrails(cfg)

    assert guarded.period.exclude_covid_period is False
    assert guarded.data_source.exclude_covid_period is False


def test_baseline_signature_changes_when_known_future_contract_changes():
    common_cfg = {
        "horizons": None,
        "n_estimators": 50,
        "learning_rate": 0.05,
        "multi_strategy": "multi_output_tree",
        "append_known_future_inputs": True,
    }

    strict_signature = _baseline_signature(
        {**common_cfg, "known_future_mode": "strict_causal"}
    )
    oracle_signature = _baseline_signature(
        {**common_cfg, "known_future_mode": "oracle_future"}
    )
    no_future_signature = _baseline_signature(
        {**common_cfg, "append_known_future_inputs": False}
    )
    different_xgb_strategy_signature = _baseline_signature(
        {**common_cfg, "multi_strategy": "unsupported_strategy"}
    )

    assert strict_signature != oracle_signature
    assert strict_signature != no_future_signature
    assert strict_signature != different_xgb_strategy_signature


def test_baseline_signature_changes_when_gpu_memory_params_change():
    common_cfg = {
        "horizons": None,
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 4,
        "max_bin": 64,
        "max_cached_hist_node": 2048,
        "multi_strategy": "multi_output_tree",
    }

    assert _baseline_signature(common_cfg) != _baseline_signature(
        {**common_cfg, "max_bin": 256}
    )
    assert _baseline_signature(common_cfg) != _baseline_signature(
        {**common_cfg, "max_cached_hist_node": None}
    )


def test_baseline_disk_cache_rejects_stale_input_contract_version():
    current_metrics = {
        "test/input_contract_version": 3.0,
        "test/overall_mae": 1.0,
        "test/overall_mape": 10.0,
        "test/timeline_overall_mape": 9.0,
    }
    stale_metrics = {**current_metrics, "test/input_contract_version": 2.0}

    assert _baseline_cache_is_current(current_metrics)
    assert not _baseline_cache_is_current(stale_metrics)


def test_cache_disabled_for_cfg_respects_env(monkeypatch):
    cfg = OmegaConf.create({"data_source": {"disable_cache": False}})

    monkeypatch.setenv("DISABLE_DATASET_CACHE", "1")

    assert _cache_disabled_for_cfg(cfg) is True


def test_baseline_data_config_key_changes_when_holdout_split_changes():
    base_cfg = {
        "imputation": {"name": "linear"},
        "feature_set": {"name": "fs_lag"},
        "experiment": {"name": "seq_len_24h"},
        "period": {"name": "consolidated"},
        "baseline": {"n_estimators": 100, "learning_rate": 0.05},
        "log_target": False,
        "training": {
            "split_strategy": "calendar_year",
            "train_years": [2016, 2017, 2018],
            "val_years": [2019],
            "test_years": [2020],
        },
    }
    changed_split_cfg = {
        **base_cfg,
        "training": {
            **base_cfg["training"],
            "train_years": [2016, 2017],
            "val_years": [2018],
            "test_years": [2019],
        },
    }

    assert _get_data_config_key(OmegaConf.create(base_cfg)) != _get_data_config_key(
        OmegaConf.create(changed_split_cfg)
    )
    assert _get_data_config_key_from_dict(base_cfg) != _get_data_config_key_from_dict(
        changed_split_cfg
    )


def test_baseline_data_config_key_changes_when_input_contract_changes():
    base_cfg = {
        "imputation": {"name": "linear"},
        "feature_set": {"name": "fs_lag"},
        "experiment": {"name": "seq_len_48x24"},
        "period": {"name": "ratio_70_15_15"},
        "baseline": {
            "append_known_future_inputs": True,
            "known_future_mode": "strict_causal",
        },
        "dataset": {"train_window_stride": 1, "eval_window_stride": 1},
        "model": {
            "include_station_features": True,
            "decoder_exog_allowlist_prefixes": ["sin_", "cos_"],
            "decoder_exog_allowlist_exact": ["Temperatura_proxy_exante"],
        },
        "log_target": False,
        "training": {"split_strategy": "ratio", "val_ratio": 0.15, "test_ratio": 0.15},
    }
    changed_stride_cfg = {
        **base_cfg,
        "dataset": {"train_window_stride": 2, "eval_window_stride": 1},
    }
    changed_feature_contract_cfg = {
        **base_cfg,
        "model": {
            **base_cfg["model"],
            "decoder_exog_allowlist_exact": ["Temperatura_proxy_exante", "Precipitação_proxy_exante"],
        },
    }

    assert _get_data_config_key_from_dict(base_cfg) != _get_data_config_key_from_dict(
        changed_stride_cfg
    )
    assert _get_data_config_key_from_dict(base_cfg) != _get_data_config_key_from_dict(
        changed_feature_contract_cfg
    )


def test_ablation_common_overrides_force_exclude_covid_false():
    overrides = _build_common_overrides(
        run_id="run_x",
        batch_id="batch_x",
        step_id="1",
        step_name="Residual vs Absolute",
        tracking_uri="sqlite:///tmp/mlflow.db",
        selection_metric="val/selection_score",
        selection_mode="min",
        state={
            "model": "seq2seq_attention",
            "imputation": "knn",
            "feature_set": "lag",
            "experiment": "seq_len_24h",
            "period": "consolidated",
            "loss_type": "regime_asymmetric_huber",
            "log_target": False,
            "residual_learning": True,
        },
    )

    assert "data_source.exclude_covid_period=false" in overrides
    assert "period.exclude_covid_period=false" in overrides


def test_apply_winner_state_resolves_feature_set_name_to_config_id():
    base_state = {
        "model": "seq2seq_attention",
        "imputation": "knn",
        "feature_set": "fs_lag",
        "experiment": "seq_len_24h",
        "period": "consolidated",
        "loss_type": "regime_asymmetric_huber",
        "log_target": False,
        "residual_learning": True,
    }
    winner = SimpleNamespace(
        canonical_state={
            "model": "seq2seq_attention",
            "imputation": "linear",
            "feature_set": "base_meteo",
            "experiment": "seq_len_24h",
            "period": "consolidated",
            "loss_type": "regime_asymmetric_huber",
            "log_target": False,
            "residual_learning": True,
        },
        run_id="run_x",
        metric_value=12.34,
        run_name="winner_x",
    )

    updated = _apply_winner_state(base_state, winner)

    assert updated["model"] == "seq2seq_attention"
    assert updated["imputation"] == "linear"
    assert updated["feature_set"] == "fs_base_meteo"
    assert updated["experiment"] == "seq_len_24h"
    assert updated["period"] == "consolidated"
