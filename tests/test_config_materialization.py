from pathlib import Path

import pytest
from omegaconf import OmegaConf

from pipelines.utils.config_materialization import (
    ConfigMaterializationError,
    attach_precomputed_dataset,
    data_preparation_contract_key,
    expand_campaign_configs,
    load_hydra_config,
    materialize_baseline_config,
    validate_concrete_config,
    validate_precomputed_dataset_contract,
)
from scripts.run_locked_scope_baseline import load_cfg as load_baseline_only_cfg


CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_raw_campaign_config_is_rejected_before_training():
    cfg = load_hydra_config(
        "ablation_new/step3_architectures_sapo_70_15_15",
        config_dir=CONFIGS_DIR,
    )

    with pytest.raises(ConfigMaterializationError, match="campanha.*materializada"):
        validate_concrete_config(cfg)


def test_sapo_architecture_campaign_materializes_all_dl_configs():
    cfg = load_hydra_config(
        "ablation_new/step3_architectures_sapo_70_15_15",
        config_dir=CONFIGS_DIR,
    )

    materialized = expand_campaign_configs(
        cfg,
        config_dir=CONFIGS_DIR,
        source_config_name="ablation_new/step3_architectures_sapo_70_15_15",
    )

    assert [run_cfg.model.name for run_cfg in materialized] == [
        "lstm_recursive",
        "lstm_direct",
        "seq2seq_basic",
        "seq2seq_attention",
    ]
    for run_cfg in materialized:
        validate_concrete_config(run_cfg)
        assert run_cfg.config_contract.materialized is True
        assert run_cfg.config_contract.source_config_name == (
            "ablation_new/step3_architectures_sapo_70_15_15"
        )
        assert run_cfg.imputation.name == "knn"
        assert run_cfg.feature_set.name == "lag_cmd_sapo_ratio_70_15_15"
        assert run_cfg.experiment.name == "seq_len_48x24_cmd_sapo_70_15_15"
        assert run_cfg.experiment.in_seq_len == 48
        assert run_cfg.experiment.out_seq_len == 24
        assert run_cfg.period.name == "cmd_sapo_2016_2020_ratio_70_15_15"
        assert run_cfg.training.split_strategy == "ratio"
        assert run_cfg.training.val_ratio == 0.15
        assert run_cfg.training.test_ratio == 0.15
        assert run_cfg.baseline.multi_strategy == "multi_output_tree"
        assert run_cfg.baseline.max_bin == 64
        assert run_cfg.baseline.max_depth == 4
        assert run_cfg.baseline.max_cached_hist_node == 2048


def test_data_preparation_contract_is_shared_across_architectures_only():
    cfg = load_hydra_config(
        "ablation_new/step3_architectures_sapo_70_15_15",
        config_dir=CONFIGS_DIR,
    )
    materialized = expand_campaign_configs(
        cfg,
        config_dir=CONFIGS_DIR,
        source_config_name="ablation_new/step3_architectures_sapo_70_15_15",
    )

    assert len({data_preparation_contract_key(run_cfg) for run_cfg in materialized}) == 1

    changed_feature_cfg = materialized[0].copy()
    OmegaConf.set_struct(changed_feature_cfg, False)
    changed_feature_cfg.feature_set = OmegaConf.load(CONFIGS_DIR / "feature_set" / "fs_lag.yaml")
    OmegaConf.set_struct(changed_feature_cfg, True)

    assert data_preparation_contract_key(changed_feature_cfg) != data_preparation_contract_key(
        materialized[0]
    )


def test_precomputed_dataset_contract_detects_wrong_dataset_binding():
    cfg = load_hydra_config(
        "ablation_new/step3_architectures_sapo_70_15_15",
        config_dir=CONFIGS_DIR,
    )
    run_cfg = expand_campaign_configs(
        cfg,
        config_dir=CONFIGS_DIR,
        source_config_name="ablation_new/step3_architectures_sapo_70_15_15",
    )[0]

    attached = attach_precomputed_dataset(run_cfg, "data/processed/dataset_ok.parquet")
    validate_precomputed_dataset_contract(attached)

    OmegaConf.set_struct(attached, False)
    attached.runtime.precomputed_dataset.contract_key = "wrong"
    OmegaConf.set_struct(attached, True)

    with pytest.raises(ConfigMaterializationError, match="dataset precomputado"):
        validate_precomputed_dataset_contract(attached)


def test_baseline_only_materialization_uses_unique_campaign_data_contract():
    cfg = load_hydra_config(
        "ablation_new/step3_architectures_sapo_70_15_15",
        config_dir=CONFIGS_DIR,
    )

    baseline_cfg = materialize_baseline_config(
        cfg,
        config_dir=CONFIGS_DIR,
        source_config_name="ablation_new/step3_architectures_sapo_70_15_15",
    )

    validate_concrete_config(baseline_cfg)
    assert baseline_cfg.config_contract.materialized is True
    assert baseline_cfg.config_contract.mode == "baseline"
    assert baseline_cfg.imputation.name == "knn"
    assert baseline_cfg.feature_set.name == "lag_cmd_sapo_ratio_70_15_15"
    assert baseline_cfg.experiment.name == "seq_len_48x24_cmd_sapo_70_15_15"
    assert baseline_cfg.period.name == "cmd_sapo_2016_2020_ratio_70_15_15"


def test_locked_scope_baseline_loader_does_not_use_raw_campaign_defaults():
    cfg = load_baseline_only_cfg("ablation_new/step3_architectures_sapo_70_15_15")

    validate_concrete_config(cfg)
    assert cfg.config_contract.mode == "baseline"
    assert cfg.imputation.name == "knn"
    assert cfg.feature_set.name == "lag_cmd_sapo_ratio_70_15_15"
    assert cfg.experiment.name == "seq_len_48x24_cmd_sapo_70_15_15"
    assert cfg.period.name == "cmd_sapo_2016_2020_ratio_70_15_15"


def test_config_contract_detects_post_materialization_drift():
    cfg = load_hydra_config(
        "ablation_new/step3_architectures_sapo_70_15_15",
        config_dir=CONFIGS_DIR,
    )
    run_cfg = expand_campaign_configs(
        cfg,
        config_dir=CONFIGS_DIR,
        source_config_name="ablation_new/step3_architectures_sapo_70_15_15",
    )[0]
    OmegaConf.set_struct(run_cfg, False)
    run_cfg.imputation = OmegaConf.load(CONFIGS_DIR / "imputation" / "linear.yaml")
    OmegaConf.set_struct(run_cfg, True)

    with pytest.raises(ConfigMaterializationError, match="imputation"):
        validate_concrete_config(run_cfg)
