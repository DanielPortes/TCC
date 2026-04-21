import datetime
from collections.abc import Mapping

from omegaconf import DictConfig, OmegaConf

def generate_run_name(cfg: DictConfig) -> str:
    """
    Generates a standardized run name based on configuration.
    Format: Model_Imputation_FeatureSet_Experiment_Period
    """
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
        
    parts = [
        cfg.model.name,
        cfg.imputation.name,
        cfg.feature_set.name,
        cfg.experiment.name,
        cfg.period.name
    ]
    if cfg.get("log_target", False):
        parts.append("log")
    if "residual_learning" in cfg.model:
        parts.append("delta" if cfg.model.get("residual_learning") else "abs")
    loss_cfg = cfg.model.get("loss_config", {}) if cfg.model else {}
    if isinstance(loss_cfg, Mapping):
        loss_cfg = dict(loss_cfg)
    elif isinstance(loss_cfg, DictConfig):
        loss_cfg = OmegaConf.to_container(loss_cfg, resolve=True) or {}
    else:
        loss_cfg = {}

    loss_type = loss_cfg.get("type")
    if loss_type and loss_type not in {"default", "none"}:
        parts.append(f"loss_{loss_type}")
    return "_".join(parts)

def get_flow_run_name(config_name: str = "default"):
    """
    Generates a flow run name based on the config name and current timestamp.
    Usage in @flow: flow_run_name=lambda: get_flow_run_name()
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"TCC_Exp_{config_name}_{timestamp}"

def get_baseline_flow_name():
    """Returns a fixed name for baseline flows to be used in decorators."""
    return "Baseline_XGBoost_Flow"
