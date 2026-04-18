import optuna
from omegaconf import OmegaConf

from src.training.trainer import (
    _build_optuna_study_name,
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

    assert _build_optuna_study_name(cfg) == (
        "optuna_seq2seq_attention_linear_lag_seq_len_24h_consolidated_delta_"
        "PM2.5_Cascata-Piratininga"
    )
