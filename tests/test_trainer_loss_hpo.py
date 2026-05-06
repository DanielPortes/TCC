import optuna
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.imputation import ImputationResult
from src.training import trainer as trainer_module
from src.training.trainer import (
    _build_optuna_study_name,
    _build_cv_split_mlflow_params,
    _compute_optuna_trials_to_run,
    _split_model_and_loss_hparams,
    get_search_space,
)


def _ask_trial() -> optuna.trial.Trial:
    study = optuna.create_study(direction="minimize")
    return study.ask()


def test_get_search_space_includes_regime_loss_params_in_fallback():
    cfg = OmegaConf.create(
        {
            "model": {
                "name": "seq2seq_attention",
                "loss_config": {"type": "regime_asymmetric_huber"},
            },
            "hydra": {"sweeper": {"params": {}}},
        }
    )

    trial = _ask_trial()
    params = get_search_space(trial, cfg)

    assert "loss_huber_delta" in params
    assert "loss_moderate_weight" in params
    assert "loss_high_weight" in params
    assert "loss_high_underestimate_factor" in params


def test_get_search_space_reads_loss_config_from_hydra_sweeper():
    cfg = OmegaConf.create(
        {
            "model": {
                "name": "seq2seq_attention",
                "loss_config": {"type": "regime_asymmetric_huber"},
            },
            "hydra": {
                "sweeper": {
                    "params": {
                        "model.hidden_dim_encoder": "choice(64, 96)",
                        "model.loss_config.moderate_weight": "choice(1.6, 2.0)",
                        "model.loss_config.high_underestimate_factor": "interval(1.2, 1.8)",
                    }
                }
            },
        }
    )

    trial = _ask_trial()
    params = get_search_space(trial, cfg)

    assert "hidden_dim_encoder" in params
    assert "loss_moderate_weight" in params
    assert "loss_high_underestimate_factor" in params


def test_split_model_and_loss_hparams_handles_mapped_and_generic_loss_fields():
    hparams = {
        "hidden_dim": 96,
        "loss_high_weight": 4.5,
        "losscfg__custom__alpha": 0.7,
    }

    model_params, loss_params = _split_model_and_loss_hparams(hparams)

    assert model_params == {"hidden_dim": 96}
    assert loss_params["high_weight"] == 4.5
    assert loss_params["custom.alpha"] == 0.7


def test_compute_optuna_trials_to_run_only_uses_remaining_budget():
    study = optuna.create_study(direction="minimize")
    for value in range(10):
        study.tell(study.ask(), value)
    study.ask()

    assert _compute_optuna_trials_to_run(
        trials=study.trials,
        required_trials=12,
        min_completed_trials=6,
    ) == 2


def test_compute_optuna_trials_to_run_returns_zero_when_budget_is_satisfied():
    study = optuna.create_study(direction="minimize")
    for value in range(12):
        study.tell(study.ask(), float(value))

    assert _compute_optuna_trials_to_run(
        trials=study.trials,
        required_trials=12,
        min_completed_trials=6,
    ) == 0


def test_compute_optuna_trials_to_run_covers_completed_trial_deficit():
    study = optuna.create_study(direction="minimize")
    for _ in range(12):
        study.tell(study.ask(), state=optuna.trial.TrialState.PRUNED)

    assert _compute_optuna_trials_to_run(
        trials=study.trials,
        required_trials=12,
        min_completed_trials=6,
    ) == 6


def test_build_optuna_study_name_isolated_by_target_and_station_scope():
    cfg = OmegaConf.create(
        {
            "run_name_tag": "seq2seq_attention_linear_lag_seq_len_24h_consolidated_delta",
            "data_source": {
                "target_col": "PM2.5",
                "estacoes": ["Piratininga", "Cascata"],
            },
        }
    )

    assert _build_optuna_study_name(cfg).startswith(
        "optuna_seq2seq_attention_linear_lag_seq_len_24h_consolidated_delta_"
        "PM2.5_Cascata-Piratininga_cv"
    )


def test_build_optuna_study_name_isolated_by_cv_contract():
    base_cfg = OmegaConf.create(
        {
            "run_name_tag": "seq2seq_attention_linear_lag_seq_len_24h_consolidated_delta",
            "data_source": {
                "target_col": "PM2.5",
                "estacoes": ["Cascata"],
            },
            "training": {
                "split_strategy": "ratio",
                "val_ratio": 0.15,
                "test_ratio": 0.15,
                "cv_split_strategy": "ratio",
                "n_splits_validation": 2,
                "hpo_fold_specific_imputation": False,
            },
        }
    )
    calendar_cfg = OmegaConf.merge(
        base_cfg,
        {
            "training": {
                "split_strategy": "calendar_year",
                "train_years": [2016, 2017, 2018],
                "val_years": [2019],
                "test_years": [2020],
                "cv_split_strategy": "calendar_year_walk_forward",
                "n_splits_validation": 3,
                "cv_min_train_years": 1,
                "cv_val_years_per_split": 1,
                "hpo_fold_specific_imputation": True,
            }
        },
    )
    same_calendar_legacy_imputation_cfg = OmegaConf.merge(
        calendar_cfg,
        {"training": {"hpo_fold_specific_imputation": False}},
    )

    ratio_name = _build_optuna_study_name(base_cfg)
    calendar_name = _build_optuna_study_name(calendar_cfg)
    legacy_imputation_name = _build_optuna_study_name(same_calendar_legacy_imputation_cfg)

    assert ratio_name != calendar_name
    assert calendar_name != legacy_imputation_name


def test_build_optuna_study_name_accepts_explicit_campaign_suffix():
    cfg = OmegaConf.create(
        {
            "run_name_tag": "lstm_direct_knn_lag_seq_len_24h_consolidated",
            "data_source": {
                "target_col": "PM2.5",
                "estacoes": ["Cascata"],
            },
            "optimization": {
                "study_name_suffix": "rerun 2026/05/05",
            },
        }
    )

    study_name = _build_optuna_study_name(cfg)

    assert study_name.endswith("_rerun_2026_05_05")


def test_build_cv_split_mlflow_params_records_year_boundaries():
    train_dates = [
        "2016-01-01 00:00:00",
        "2016-12-31 23:00:00",
    ]
    val_dates = [
        "2017-01-01 00:00:00",
        "2017-12-31 23:00:00",
    ]
    splits = [(train_dates, val_dates)]

    params = _build_cv_split_mlflow_params(splits, "calendar_year_walk_forward")

    assert params["training_cv_split_strategy"] == "calendar_year_walk_forward"
    assert params["training_cv_fold_count"] == 1
    assert params["training_cv_fold_1_train_years"] == "2016"
    assert params["training_cv_fold_1_val_years"] == "2017"
    assert params["training_cv_fold_1_train_start"] == "2016-01-01 00:00:00"
    assert params["training_cv_fold_1_val_end"] == "2017-12-31 23:00:00"


def test_hpo_fold_preparation_fits_imputation_until_fold_train_end(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=6, freq="h")
    raw_wide = pd.DataFrame(
        {
            "PM2.5_A": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
            "Temperatura_A": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        },
        index=dates,
    )
    cfg = OmegaConf.create(
        {
            "data_source": {
                "target_col": "PM2.5",
                "estacoes": ["A"],
                "use_cols": ["Data e Hora", "PM2.5", "Temperatura"],
                "data_root": "",
                "start_date": str(dates.min()),
                "end_date": str(dates.max()),
                "exclude_covid_period": False,
            },
            "period": {},
            "training": {"split_strategy": "ratio"},
            "imputation": {"name": "linear", "params": {}},
            "feature_set": {
                "name": "minimal",
                "use_time_features": False,
                "fourier_order": 0,
                "use_lag_24": False,
                "use_physics_features": False,
                "use_missingness_features": True,
                "use_multistation_context": False,
                "use_causal_meteo_proxies": False,
                "use_history_compaction": False,
            },
            "log_target": False,
        }
    )

    captured_train_end = []
    captured_raw_end = []

    def fake_impute(df_wide, method_name, end_training_date, params):
        captured_train_end.append(pd.Timestamp(end_training_date))
        captured_raw_end.append(df_wide.index.max())
        df_imputed = df_wide.fillna(0.0).copy()
        for col in df_wide.columns:
            df_imputed[f"{col}__miss"] = df_wide[col].isna().astype(float)
        return ImputationResult(df_imputed=df_imputed, train_end=pd.Timestamp(end_training_date))

    monkeypatch.setattr(trainer_module, "impute_wide_fit_train_transform_all", fake_impute)

    train_dates = list(dates[:3])
    val_dates = list(dates[3:5])
    reference_columns = [
        "Data e Hora",
        "Estacao",
        "PM2.5",
        "PM2.5__miss",
        "Temperatura",
        "Temperatura__miss",
    ]

    df_train, df_val = trainer_module._prepare_hpo_fold_processed_dataframes(
        cfg,
        raw_wide=raw_wide,
        train_dates=train_dates,
        val_dates=val_dates,
        reference_columns=reference_columns,
    )

    assert captured_train_end == [dates[2]]
    assert captured_raw_end == [dates[4]]
    assert set(df_train["Data e Hora"]) == set(train_dates)
    assert set(df_val["Data e Hora"]) == set(val_dates)
