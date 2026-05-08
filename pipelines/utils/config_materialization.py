from __future__ import annotations

import hashlib
import itertools
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, ListConfig, OmegaConf

from pipelines.utils.naming import generate_run_name


PIPELINE_CONFIG_GROUPS = {
    "imputation": ("imputation", "imputation_methods", "imputation"),
    "feature_set": ("feature_set", "feature_sets", "feature_set"),
    "model": ("model", "deep_learning_models", "model"),
    "experiment": ("experiment", "seq_lens", "experiment"),
    "period": ("period", "periods", "period"),
}


class ConfigMaterializationError(ValueError):
    """Raised when a training entrypoint receives an unsafe config."""


def load_hydra_config(
    config_name: str,
    *,
    config_dir: Path,
    overrides: list[str] | tuple[str, ...] | None = None,
) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name=config_name, overrides=_normalize_config_overrides(overrides))


def is_campaign_config(cfg: Any) -> bool:
    pipeline_cfg = _get(cfg, "pipeline", None)
    return pipeline_cfg is not None and bool(pipeline_cfg)


def is_ablation_config(config_name: str) -> bool:
    return any(str(config_name).startswith(prefix) for prefix in ("ablation_new/", "ablation/"))


def apply_ablation_guardrails(cfg: DictConfig) -> DictConfig:
    guarded_cfg = cfg
    OmegaConf.set_struct(guarded_cfg, False)
    OmegaConf.update(guarded_cfg, "period.exclude_covid_period", False, force_add=True)
    OmegaConf.update(guarded_cfg, "data_source.exclude_covid_period", False, force_add=True)
    OmegaConf.set_struct(guarded_cfg, True)
    return guarded_cfg


def expand_campaign_configs(
    cfg: DictConfig,
    *,
    config_dir: Path,
    source_config_name: str = "",
) -> list[DictConfig]:
    if not is_campaign_config(cfg):
        return [materialize_single_config(cfg, source_config_name=source_config_name)]

    pipeline_cfg = cfg.pipeline
    imputations = get_pipeline_list(pipeline_cfg, "imputation", "imputation_methods", cfg.imputation)
    features = get_pipeline_list(pipeline_cfg, "feature_set", "feature_sets", cfg.feature_set)
    models = get_pipeline_list(pipeline_cfg, "model", "deep_learning_models", cfg.model)
    seq_lens = get_pipeline_list(pipeline_cfg, "experiment", "seq_lens", cfg.experiment)
    periods = get_pipeline_list(pipeline_cfg, "period", "periods", cfg.period)
    residual_variants = normalize_variant_list(pipeline_cfg.get("residual_learning_variants", None))
    log_target_variants = normalize_variant_list(pipeline_cfg.get("log_target_variants", None))
    loss_variants = normalize_variant_list(pipeline_cfg.get("loss_variants", None))
    model_overrides = pipeline_cfg.get("model", None)

    materialized: list[DictConfig] = []
    for imputation, feat, model, seq_len, period, residual_variant, log_target_variant, loss_variant in itertools.product(
        imputations,
        features,
        models,
        seq_lens,
        periods,
        residual_variants,
        log_target_variants,
        loss_variants,
    ):
        run_cfg = deepcopy(cfg)
        OmegaConf.set_struct(run_cfg, False)
        run_cfg.imputation = load_group_config(config_dir, "imputation", imputation)
        run_cfg.feature_set = load_group_config(config_dir, "feature_set", feat)
        run_cfg.model = load_group_config(config_dir, "model", model)
        run_cfg.experiment = load_group_config(config_dir, "experiment", seq_len)
        run_cfg.period = load_group_config(config_dir, "period", period)

        if model_overrides:
            run_cfg.model = OmegaConf.merge(run_cfg.model, OmegaConf.create(model_overrides))

        if residual_variant is not None:
            OmegaConf.update(
                run_cfg,
                "model.residual_learning",
                coerce_bool(residual_variant),
                force_add=True,
            )

        if log_target_variant is not None:
            OmegaConf.update(
                run_cfg,
                "log_target",
                coerce_bool(log_target_variant),
                force_add=True,
            )

        if loss_variant is not None:
            loss_type = resolve_loss_type(loss_variant)
            if loss_type:
                if run_cfg.model.get("loss_config") is None:
                    run_cfg.model.loss_config = {}
                OmegaConf.update(
                    run_cfg,
                    "model.loss_config.type",
                    loss_type,
                    force_add=True,
                )

        OmegaConf.update(run_cfg, "run_name_tag", generate_run_name(run_cfg), force_add=True)
        _attach_config_contract(
            run_cfg,
            source_config_name=source_config_name,
            mode="campaign",
        )
        OmegaConf.set_struct(run_cfg, True)
        validate_concrete_config(run_cfg)
        materialized.append(run_cfg)

    return materialized


def materialize_single_config(
    cfg: DictConfig,
    *,
    source_config_name: str = "",
    mode: str = "single",
) -> DictConfig:
    run_cfg = deepcopy(cfg)
    OmegaConf.set_struct(run_cfg, False)
    if not run_cfg.get("run_name_tag"):
        OmegaConf.update(run_cfg, "run_name_tag", generate_run_name(run_cfg), force_add=True)
    _attach_config_contract(run_cfg, source_config_name=source_config_name, mode=mode)
    OmegaConf.set_struct(run_cfg, True)
    validate_concrete_config(run_cfg)
    return run_cfg


def materialize_baseline_config(
    cfg: DictConfig,
    *,
    config_dir: Path,
    source_config_name: str = "",
) -> DictConfig:
    if not is_campaign_config(cfg):
        return materialize_single_config(cfg, source_config_name=source_config_name, mode="baseline")

    expanded = expand_campaign_configs(
        cfg,
        config_dir=config_dir,
        source_config_name=source_config_name,
    )
    unique: dict[str, DictConfig] = {}
    for run_cfg in expanded:
        key = baseline_data_contract_key(run_cfg)
        unique.setdefault(key, run_cfg)

    if len(unique) != 1:
        details = ", ".join(sorted(unique))
        raise ConfigMaterializationError(
            "Config de campanha tem mais de um contrato de dados para baseline. "
            f"Use um seletor explicito antes de rodar somente XGBoost. Contratos: {details}"
        )

    run_cfg = deepcopy(next(iter(unique.values())))
    OmegaConf.set_struct(run_cfg, False)
    OmegaConf.update(run_cfg, "run_name_tag", f"baseline_only_{source_config_name or 'config'}", force_add=True)
    _attach_config_contract(run_cfg, source_config_name=source_config_name, mode="baseline")
    OmegaConf.set_struct(run_cfg, True)
    validate_concrete_config(run_cfg)
    return run_cfg


def validate_concrete_config(cfg: Any) -> None:
    contract = _get(cfg, "config_contract", None)
    has_pipeline = is_campaign_config(cfg)

    if has_pipeline and not contract:
        raise ConfigMaterializationError(
            "Config de campanha precisa ser materializada antes de preparar dados ou treinar modelos."
        )

    if not contract:
        return

    if not bool(_get(contract, "materialized", False)):
        raise ConfigMaterializationError("Config marcada como nao materializada nao pode treinar.")

    selected = _get(contract, "selected", {}) or {}
    for section_name in PIPELINE_CONFIG_GROUPS:
        selected_name = _get(selected, section_name, None)
        actual_section = _get(cfg, section_name, None)
        actual_name = _get(actual_section, "name", None)
        if selected_name is not None and actual_name != selected_name:
            raise ConfigMaterializationError(
                f"Config materializada divergiu em {section_name}: "
                f"contrato={selected_name!r}, atual={actual_name!r}."
            )

    expected_fingerprint = _get(contract, "fingerprint", None)
    actual_fingerprint = config_fingerprint(cfg)
    if expected_fingerprint and expected_fingerprint != actual_fingerprint:
        raise ConfigMaterializationError(
            "Fingerprint de config materializada divergiu: "
            f"contrato={expected_fingerprint}, atual={actual_fingerprint}."
        )


def config_contract_tags(cfg: Any) -> dict[str, str]:
    contract = _get(cfg, "config_contract", None)
    if not contract:
        return {}
    selected = _get(contract, "selected", {}) or {}
    tags = {
        "config.materialized": str(bool(_get(contract, "materialized", False))),
        "config.mode": str(_get(contract, "mode", "")),
        "config.source": str(_get(contract, "source_config_name", "")),
        "config.fingerprint": str(_get(contract, "fingerprint", "")),
    }
    for section_name in PIPELINE_CONFIG_GROUPS:
        value = _get(selected, section_name, None)
        if value is not None:
            tags[f"config.selected.{section_name}"] = str(value)
    return tags


def effective_data_source_for_preparation(cfg: Any) -> dict:
    data_source = _plain_mapping(_get(cfg, "data_source", {}))
    period = _plain_mapping(_get(cfg, "period", {}))
    training = _plain_mapping(_get(cfg, "training", {}))

    for key in ("start_date", "end_date", "end_training_date", "exclude_covid_period"):
        if period.get(key) is not None:
            data_source[key] = period.get(key)

    period_data_source = period.get("data_source")
    if isinstance(period_data_source, Mapping):
        data_source.update(dict(period_data_source))

    for key in ("val_ratio", "test_ratio", "split_strategy", "train_years", "val_years", "test_years"):
        if training.get(key) is not None:
            data_source[key] = training.get(key)

    return data_source


def data_preparation_contract_key(cfg: Any) -> str:
    payload = {
        "data_source_effective": effective_data_source_for_preparation(cfg),
        "imputation": _section_payload(cfg, "imputation"),
        "feature_set": _section_payload(cfg, "feature_set"),
        "data_storage": _section_payload(cfg, "data_storage"),
        "log_target": bool(_get(cfg, "log_target", False)),
    }
    return _stable_digest(payload)


def attach_precomputed_dataset(cfg: DictConfig, dataset_path: str) -> DictConfig:
    run_cfg = deepcopy(cfg)
    OmegaConf.set_struct(run_cfg, False)
    OmegaConf.update(
        run_cfg,
        "runtime.precomputed_dataset",
        {
            "path": str(dataset_path),
            "contract_key": data_preparation_contract_key(run_cfg),
        },
        force_add=True,
    )
    OmegaConf.set_struct(run_cfg, True)
    validate_precomputed_dataset_contract(run_cfg)
    return run_cfg


def validate_precomputed_dataset_contract(cfg: Any) -> str | None:
    precomputed = _get(_get(cfg, "runtime", {}), "precomputed_dataset", None)
    if not precomputed:
        return None

    dataset_path = _get(precomputed, "path", None)
    actual_key = _get(precomputed, "contract_key", None)
    expected_key = data_preparation_contract_key(cfg)
    if not dataset_path or actual_key != expected_key:
        raise ConfigMaterializationError(
            "Contrato de dataset precomputado divergiu da config materializada: "
            f"contrato={actual_key!r}, esperado={expected_key!r}, path={dataset_path!r}."
        )
    return str(dataset_path)


def baseline_data_contract_key(cfg: Any) -> str:
    model_cfg = _plain_mapping(_get(cfg, "model", {}))
    baseline_cfg = _plain_mapping(_get(cfg, "baseline", {}))
    dataset_cfg = _plain_mapping(_get(cfg, "dataset", {}))
    training_cfg = _plain_mapping(_get(cfg, "training", {}))
    payload = {
        "imputation": _section_name(cfg, "imputation"),
        "feature_set": _section_name(cfg, "feature_set"),
        "experiment": _section_name(cfg, "experiment"),
        "period": _section_name(cfg, "period"),
        "log_target": bool(_get(cfg, "log_target", False)),
        "train_window_stride": baseline_cfg.get(
            "train_window_stride",
            dataset_cfg.get("train_window_stride", 1),
        ),
        "eval_window_stride": baseline_cfg.get(
            "eval_window_stride",
            dataset_cfg.get("eval_window_stride", 1),
        ),
        "include_historical_target": bool(baseline_cfg.get("include_historical_target", True)),
        "include_station_features": bool(model_cfg.get("include_station_features", True)),
        "append_known_future_inputs": bool(baseline_cfg.get("append_known_future_inputs", False)),
        "known_future_mode": str(baseline_cfg.get("known_future_mode", "strict_causal") or "strict_causal"),
        "known_future_allowlist_prefixes": baseline_cfg.get(
            "known_future_allowlist_prefixes",
            model_cfg.get(
                "known_future_allowlist_prefixes",
                model_cfg.get("decoder_exog_allowlist_prefixes", None),
            ),
        ),
        "known_future_allowlist_exact": baseline_cfg.get(
            "known_future_allowlist_exact",
            model_cfg.get(
                "known_future_allowlist_exact",
                model_cfg.get("decoder_exog_allowlist_exact", None),
            ),
        ),
        "known_future_exclude_prefixes": baseline_cfg.get(
            "known_future_exclude_prefixes",
            model_cfg.get(
                "known_future_exclude_prefixes",
                model_cfg.get("decoder_exog_exclude_prefixes", None),
            ),
        ),
        "baseline": {
            key: baseline_cfg.get(key)
            for key in (
                "horizons",
                "max_horizons",
                "horizon_stride",
                "multi_strategy",
                "n_estimators",
                "learning_rate",
                "max_bin",
                "max_depth",
                "subsample",
                "colsample_bytree",
                "early_stopping_rounds",
                "max_cached_hist_node",
            )
        },
        "training_split": {
            key: training_cfg.get(key)
            for key in (
                "split_strategy",
                "holdout_strategy",
                "train_years",
                "val_years",
                "test_years",
                "val_ratio",
                "test_ratio",
                "embargo_size",
            )
        },
    }
    return _stable_digest(payload)


def config_fingerprint(cfg: Any) -> str:
    payload = {
        "model": _section_payload(cfg, "model"),
        "imputation": _section_payload(cfg, "imputation"),
        "feature_set": _section_payload(cfg, "feature_set"),
        "experiment": _section_payload(cfg, "experiment"),
        "period": _section_payload(cfg, "period"),
        "data_source": _section_payload(cfg, "data_source"),
        "training": _section_payload(cfg, "training"),
        "dataset": _section_payload(cfg, "dataset"),
        "baseline": _section_payload(cfg, "baseline"),
        "log_target": _get(cfg, "log_target", False),
    }
    return _stable_digest(payload)


def get_pipeline_list(pipeline_cfg: Any, key_new: str, key_old: str, base_cfg_obj: Any) -> list[Any]:
    def as_list(value: Any) -> list[Any]:
        if isinstance(value, (list, tuple, ListConfig)):
            return list(value) if value else []
        if value is None:
            return []
        return [value]

    def is_mapping(value: Any) -> bool:
        return isinstance(value, (dict, DictConfig))

    if "dimensions" in pipeline_cfg:
        dims = pipeline_cfg.dimensions
        if key_new in dims and not is_mapping(dims[key_new]):
            values = as_list(dims[key_new])
            if values:
                return values
        if key_old in dims and not is_mapping(dims[key_old]):
            values = as_list(dims[key_old])
            if values:
                return values

    if key_new in pipeline_cfg and not is_mapping(pipeline_cfg[key_new]):
        values = as_list(pipeline_cfg[key_new])
        if values:
            return values
    if key_old in pipeline_cfg and not is_mapping(pipeline_cfg[key_old]):
        values = as_list(pipeline_cfg[key_old])
        if values:
            return values

    return [_get(base_cfg_obj, "name")]


def normalize_variant_list(value: Any) -> list[Any]:
    if value is None:
        return [None]
    if isinstance(value, (list, tuple, ListConfig)):
        return list(value) if value else [None]
    return [value]


def coerce_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


def resolve_loss_type(loss_variant: Any) -> str | None:
    if loss_variant is None:
        return None
    variant = str(loss_variant).strip().lower()
    if variant == "focal_asymmetric":
        return "adaptive_asymmetric"
    if variant == "mse":
        return "mse"
    return variant


def load_group_config(config_dir: Path, group: str, config_id: Any) -> DictConfig:
    config_id = str(config_id)
    direct_path = config_dir / group / f"{config_id}.yaml"
    if direct_path.exists():
        return OmegaConf.load(direct_path)

    group_dir = config_dir / group
    for path in sorted(group_dir.glob("*.yaml")):
        candidate = OmegaConf.load(path)
        if str(candidate.get("name", "")) == config_id:
            return candidate

    raise ConfigMaterializationError(
        f"Config '{config_id}' nao encontrada no grupo '{group}' em {group_dir}."
    )


def _attach_config_contract(
    cfg: DictConfig,
    *,
    source_config_name: str,
    mode: str,
) -> None:
    selected = {
        section_name: _section_name(cfg, section_name)
        for section_name in PIPELINE_CONFIG_GROUPS
    }
    contract = {
        "materialized": True,
        "mode": mode,
        "source_config_name": source_config_name,
        "selected": selected,
        "fingerprint": config_fingerprint(cfg),
    }
    OmegaConf.update(cfg, "config_contract", contract, force_add=True)


def _section_payload(cfg: Any, section: str) -> Any:
    value = _get(cfg, section, {})
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _section_name(cfg: Any, section: str) -> str | None:
    return _get(_get(cfg, section, None), "name", None)


def _plain_mapping(value: Any) -> dict:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True) or {}
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _get(value: Any, key: str, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, (DictConfig, dict)):
        return value.get(key, default)
    getter = getattr(value, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(value, key, default)


def _normalize_config_overrides(overrides: list[str] | tuple[str, ...] | None) -> list[str]:
    if overrides is None:
        return []
    return [str(value) for value in overrides if value is not None and str(value).strip()]


def _stable_digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]
