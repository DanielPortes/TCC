from omegaconf import OmegaConf

from pipelines.flows.main_experiment import _apply_ablation_guardrails
from scripts.ablation.run_tcc_ablation import _build_common_overrides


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
