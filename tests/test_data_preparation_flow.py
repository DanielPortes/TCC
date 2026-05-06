from omegaconf import OmegaConf

from pipelines.flows.data_preparation import _merge_data_source_overrides


def test_merge_data_source_overrides_accepts_runtime_split_keys_on_struct_config():
    cfg_data_source = OmegaConf.create(
        {
            "start_date": "2016-01-01",
            "end_date": "2020-12-31",
            "target_col": "PM2.5",
        }
    )
    OmegaConf.set_struct(cfg_data_source, True)

    merged = _merge_data_source_overrides(
        cfg_data_source,
        {"split_strategy": "ratio", "val_ratio": 0.15, "test_ratio": 0.15},
    )

    assert merged.split_strategy == "ratio"
    assert merged.val_ratio == 0.15
    assert merged.test_ratio == 0.15
