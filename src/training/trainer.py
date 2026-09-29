# File: src/training/trainer.py
import os
import json
import hashlib
import re
import warnings
from pathlib import Path
from typing import Dict, Any, List
import lightning.pytorch as pl
import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from lightning.pytorch.callbacks import (EarlyStopping, ModelCheckpoint,
                                         RichProgressBar, LearningRateMonitor)
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf, ListConfig
from torch.utils.data import DataLoader, WeightedRandomSampler
from src.data import datasets, processing, thesis_dataset
from src.data.imputation import filter_wide_by_period, impute_wide_fit_train_transform_all
from src.models import (
    lstm_direct,
    lstm_recursive,
    seq2seq_attention,
    seq2seq_basic,
)
from src.training.callbacks import OptunaFoldPruningCallback, TeacherForcingRatioLogger
from src.visualization import LearningCurveCallback

warnings.filterwarnings("ignore", r"Trying to infer the `batch_size` from an ambiguous collection.*\)")

def _allowlist_torch_checkpoint_globals() -> None:
    try:
        from torch.serialization import add_safe_globals
    except Exception:
        return
    try:
        add_safe_globals([DictConfig, ListConfig])
    except Exception:
        return

_allowlist_torch_checkpoint_globals()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = PROJECT_ROOT / "runtime"

MODEL_CLASSES = {
    "lstm_recursive": (lstm_recursive.RecursiveLSTMLightningModule, datasets.LSTMDataset),
    "lstm_direct": (lstm_direct.DirectLSTMLightningModule, datasets.LSTMDataset),
    "seq2seq_basic": (seq2seq_basic.Seq2SeqLightningModule, datasets.Seq2SeqDataset),
    "seq2seq_attention": (seq2seq_attention.Seq2SeqAttnScheduledLightningModule, datasets.Seq2SeqDataset),
}


def _sanitize_path_component(value: Any) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "unknown"))
    sanitized = sanitized.strip("._")
    return sanitized or "unknown"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_local_run_dir(experiment_name: str, run_id: str) -> Path:
    return _ensure_dir(
        RUNTIME_DIR
        / "training"
        / _sanitize_path_component(experiment_name)
        / _sanitize_path_component(run_id)
    )


def _resolve_checkpoint_dir(experiment_name: str, run_id: str) -> Path:
    return _ensure_dir(_resolve_local_run_dir(experiment_name, run_id) / "checkpoints")


def _resolve_run_tmp_dir(experiment_name: str, run_id: str) -> Path:
    return _ensure_dir(_resolve_local_run_dir(experiment_name, run_id) / "tmp")


def _resolve_optuna_storage_uri() -> str:
    db_path = _ensure_dir(RUNTIME_DIR / "optuna") / "optuna_studies.db"
    return f"sqlite:///{db_path.as_posix()}"


def _short_config_signature(payload: Dict[str, Any], prefix: str) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}{digest}"


def _build_optuna_cv_contract_signature(cfg: DictConfig) -> str:
    training_cfg = cfg.get("training", {})
    if isinstance(training_cfg, DictConfig):
        training_cfg = OmegaConf.to_container(training_cfg, resolve=True) or {}
    if not isinstance(training_cfg, dict):
        training_cfg = {}

    payload = {
        "split_strategy": training_cfg.get("split_strategy", training_cfg.get("holdout_strategy")),
        "train_years": training_cfg.get("train_years"),
        "val_years": training_cfg.get("val_years"),
        "test_years": training_cfg.get("test_years"),
        "train_end": training_cfg.get("train_end"),
        "val_end": training_cfg.get("val_end"),
        "test_end": training_cfg.get("test_end"),
        "val_ratio": training_cfg.get("val_ratio"),
        "test_ratio": training_cfg.get("test_ratio"),
        "cv_split_strategy": training_cfg.get("cv_split_strategy"),
        "n_splits_validation": training_cfg.get("n_splits_validation"),
        "cv_min_train_years": training_cfg.get("cv_min_train_years"),
        "cv_val_years_per_split": training_cfg.get("cv_val_years_per_split"),
        "cv_val_size_ratio": training_cfg.get("cv_val_size_ratio"),
        "cv_min_train_size_ratio": training_cfg.get("cv_min_train_size_ratio"),
        "cv_embargo_size": training_cfg.get("cv_embargo_size", training_cfg.get("embargo_size")),
        "hpo_fold_specific_imputation": bool(training_cfg.get("hpo_fold_specific_imputation", True)),
    }
    payload = {k: v for k, v in payload.items() if v is not None}
    return _short_config_signature(payload, "cv")


def _build_optuna_study_name(cfg: DictConfig) -> str:
    target = _sanitize_path_component(cfg.get("data_source", {}).get("target_col", "target"))
    stations = cfg.get("data_source", {}).get("estacoes", [])

    if isinstance(stations, (list, tuple, ListConfig)):
        station_values = sorted(_sanitize_path_component(station) for station in stations if station)
        station_scope = "-".join(station_values) if station_values else "all_stations"
    else:
        station_scope = _sanitize_path_component(stations)

    cv_contract = _build_optuna_cv_contract_signature(cfg)
    study_name = f"optuna_{cfg.run_name_tag}_{target}_{station_scope}_{cv_contract}"

    optimization_cfg = cfg.get("optimization", {})
    if isinstance(optimization_cfg, DictConfig):
        study_suffix = optimization_cfg.get("study_name_suffix")
    elif isinstance(optimization_cfg, dict):
        study_suffix = optimization_cfg.get("study_name_suffix")
    else:
        study_suffix = None

    if study_suffix:
        study_name = f"{study_name}_{_sanitize_path_component(study_suffix)}"

    return study_name


def _log_config_artifact(cfg: DictConfig, run_id: str) -> None:
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    config_path = _resolve_run_tmp_dir(cfg.mlflow.experiment_name, run_id) / "model_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, default=str)
    try:
        mlflow.log_artifact(str(config_path), artifact_path="config")
    finally:
        config_path.unlink(missing_ok=True)

def _get_gpu_info() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {}
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "total_mem_gb": round(props.total_memory / (1024 ** 3), 2),
        "cc_major": props.major,
        "cc_minor": props.minor,
    }


def _apply_model_runtime_safety_overrides(cfg: DictConfig, gpu_info: Dict[str, Any]) -> None:
    """
    Applies conservative runtime safeguards for heavy autoregressive seq2seq models.

    The attention decoder runs one LSTM step per forecast horizon step, which makes
    the activation footprint much larger than the direct/recursive LSTM baselines.
    On 8 GB GPUs, the thesis default batches can push VRAM to the limit and make
    long runs unstable. When that happens, cap the micro-batch and preserve the
    effective batch size via gradient accumulation.
    """
    if not gpu_info:
        return

    model_name = str(cfg.model.get("name", "")).lower()
    if not model_name.startswith("seq2seq_attention"):
        return

    total_mem_gb = float(gpu_info.get("total_mem_gb", 0) or 0)
    if total_mem_gb <= 0 or total_mem_gb > 8.5:
        return

    precision = str(cfg.training.get("precision", "32-true")).lower()
    train_cap = 2048 if "mixed" in precision else 1024
    eval_cap = 4096 if "mixed" in precision else 2048

    original_train = int(cfg.training.get("batch_size_train", train_cap))
    if original_train > train_cap:
        accum = max(1, int(cfg.training.get("accumulate_grad_batches", 1)))
        factor = int(np.ceil(original_train / train_cap))
        OmegaConf.update(cfg, "training.batch_size_train", train_cap)
        OmegaConf.update(cfg, "training.accumulate_grad_batches", accum * factor)
        warnings.warn(
            f"Reducing seq2seq_attention train batch size from {original_train} to {train_cap} "
            f"on {total_mem_gb:.1f} GB GPU and increasing accumulate_grad_batches to {accum * factor} "
            "to keep the effective batch size stable.",
            stacklevel=2,
        )

    original_val = int(cfg.training.get("batch_size_val", eval_cap))
    if original_val > eval_cap:
        OmegaConf.update(cfg, "training.batch_size_val", eval_cap)

    original_test = int(cfg.training.get("batch_size_test", eval_cap))
    if original_test > eval_cap:
        OmegaConf.update(cfg, "training.batch_size_test", eval_cap)

def _supports_bf16(gpu_info: Dict[str, Any]) -> bool:
    if not gpu_info:
        return False
    if hasattr(torch.cuda, "is_bf16_supported"):
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False
    return gpu_info.get("cc_major", 0) >= 8


def _resolve_decoder_exog_indices_for_cfg(
    cfg: DictConfig,
    numeric_cols: List[str],
    num_stations: int,
) -> List[int]:
    if not cfg.model.get("include_station_features", True):
        num_stations = 0
    allow_prefixes = cfg.model.get("decoder_exog_allowlist_prefixes", None)
    allow_exact = cfg.model.get("decoder_exog_allowlist_exact", None)
    exclude_prefixes = cfg.model.get("decoder_exog_exclude_prefixes", [])
    decoder_exog_mode = cfg.model.get("decoder_exog_mode", "default")
    known_future_mode = cfg.model.get("known_future_mode", cfg.get("known_future_mode", "strict_causal"))
    return datasets.resolve_decoder_exog_indices(
        numeric_cols,
        cfg.data_source.target_col,
        num_stations,
        decoder_exog_allowlist_prefixes=allow_prefixes,
        decoder_exog_allowlist_exact=allow_exact,
        decoder_exog_exclude_prefixes=exclude_prefixes,
        decoder_exog_mode=decoder_exog_mode,
        known_future_mode=known_future_mode,
    )


def _cfg_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, ListConfig)):
        return list(value)
    return [value]


def _resolve_multi_target_aux_indices_for_cfg(
    cfg: DictConfig,
    numeric_cols: List[str],
) -> tuple[List[int], List[str]]:
    aux_cfg = cfg.model.get("multi_target_aux", {}) or {}
    if not bool(aux_cfg.get("enabled", False)):
        return [], []

    target_col = cfg.data_source.target_col
    include_exact = {str(col) for col in _cfg_list(aux_cfg.get("target_exact", aux_cfg.get("target_columns", [])))}
    include_prefixes = [str(prefix) for prefix in _cfg_list(aux_cfg.get("target_prefixes", []))]
    exclude_prefixes = [
        str(prefix)
        for prefix in _cfg_list(
            aux_cfg.get(
                "exclude_prefixes",
                ["sin_", "cos_", "hour_", "day_", "month_", "weekday_", "minute_"],
            )
        )
    ]
    exclude_suffixes = [
        str(suffix)
        for suffix in _cfg_list(aux_cfg.get("exclude_suffixes", ["__miss", "_proxy_exante", "_trend_exante"]))
    ]

    selected: List[int] = []
    for idx, col in enumerate(numeric_cols):
        if datasets.is_target_derived_feature(col, target_col):
            continue
        if include_exact or include_prefixes:
            if col not in include_exact and not any(col.startswith(prefix) for prefix in include_prefixes):
                continue
        else:
            if any(col.startswith(prefix) for prefix in exclude_prefixes):
                continue
            if any(col.endswith(suffix) for suffix in exclude_suffixes):
                continue
        selected.append(idx)

    names = [numeric_cols[idx] for idx in selected]
    return selected, names


def _resolve_dataset_auto_fraction(training_cfg: DictConfig, gpu_info: Dict[str, Any]) -> float:
    fraction_cfg = training_cfg.get("dataset_device_auto_max_mem_fraction", "auto")
    if isinstance(fraction_cfg, (int, float)):
        return max(0.1, min(0.9, float(fraction_cfg)))
    fraction_str = str(fraction_cfg).lower()
    if fraction_str not in ("auto", "none", "null"):
        try:
            return max(0.1, min(0.9, float(fraction_str)))
        except Exception:
            return 0.4

    total_mem_gb = float(gpu_info.get("total_mem_gb", 0) or 0)
    if total_mem_gb <= 0:
        return 0.4
    if total_mem_gb <= 8:
        return 0.6
    if total_mem_gb <= 16:
        return 0.5
    return 0.4

def _auto_select_precision(training_cfg: DictConfig, gpu_info: Dict[str, Any]) -> str:
    precision = training_cfg.get("precision", "32-true")
    precision_lower = str(precision).lower()
    if not gpu_info and any(token in precision_lower for token in ("16", "bf16", "mixed")):
        return "32-true"
    if precision_lower in ("auto", "auto-mixed", "mixed"):
        if gpu_info:
            return "bf16-mixed" if _supports_bf16(gpu_info) else "16-mixed"
        return "32-true"
    if precision_lower == "bf16-mixed" and not _supports_bf16(gpu_info):
        return "16-mixed"
    return precision


def _resolve_trainer_runtime(training_cfg: DictConfig, gpu_info: Dict[str, Any]) -> tuple[str, int, str]:
    accelerator = "gpu" if torch.cuda.is_available() and gpu_info else "cpu"
    devices = 1
    precision = _auto_select_precision(training_cfg, gpu_info)
    return accelerator, devices, precision

def _auto_select_dataset_device(training_cfg: DictConfig, n_rows: int, feature_dim: int, gpu_info: Dict[str, Any]) -> str:
    dataset_device = str(training_cfg.get("dataset_device", "cpu")).lower()
    if dataset_device not in ("auto", "cpu", "cuda"):
        dataset_device = "cpu"
    if dataset_device == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    if dataset_device == "cuda":
        return "cuda"

    total_mem_bytes = (gpu_info.get("total_mem_gb", 0) or 0) * (1024 ** 3)
    approx_bytes = int(n_rows * feature_dim * 4 * 1.3)
    auto_fraction = _resolve_dataset_auto_fraction(training_cfg, gpu_info)
    if total_mem_bytes <= 0:
        return "cpu"
    if approx_bytes < total_mem_bytes * auto_fraction:
        return "cuda"
    return "cpu"

def _summarize_dataset(df: pd.DataFrame, numeric_cols: List[str]) -> Dict[str, Any]:
    n_rows = len(df)
    num_stations = df["Estacao"].nunique()
    feature_dim = len(numeric_cols) + num_stations
    approx_mem_mb = (n_rows * feature_dim * 4) / (1024 ** 2)
    return {
        "n_rows": n_rows,
        "n_numeric": len(numeric_cols),
        "n_stations": num_stations,
        "feature_dim": feature_dim,
        "approx_mem_mb": round(approx_mem_mb, 2),
    }


def _configure_hardware(training_cfg: DictConfig) -> None:
    deterministic = training_cfg.get("deterministic", False)
    cuda_alloc_conf = training_cfg.get("cuda_alloc_conf", "auto")
    if str(cuda_alloc_conf).lower() == "auto":
        gpu_info = _get_gpu_info()
        total_mem_gb = float(gpu_info.get("total_mem_gb", 0) or 0)
        if total_mem_gb <= 0:
            cuda_alloc_conf = ""
        elif total_mem_gb <= 8:
            cuda_alloc_conf = "max_split_size_mb:64,expandable_segments:True"
        elif total_mem_gb <= 16:
            cuda_alloc_conf = "max_split_size_mb:128,expandable_segments:True"
        else:
            cuda_alloc_conf = "max_split_size_mb:256,expandable_segments:True"
    if cuda_alloc_conf:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", cuda_alloc_conf)
    if deterministic and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available():
        return
    try:
        cc_major, _ = torch.cuda.get_device_capability(0)
    except Exception:
        cc_major = 0
    enable_tf32 = training_cfg.get("enable_tf32", None)
    if enable_tf32 is None:
        enable_tf32 = cc_major >= 8 and not deterministic
    if enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    matmul_precision = training_cfg.get("matmul_precision", None)
    if matmul_precision:
        torch.set_float32_matmul_precision(matmul_precision)
    elif enable_tf32:
        torch.set_float32_matmul_precision("high")


def _resolve_num_workers(training_cfg: DictConfig, dataset_len: int) -> int:
    dataset_device = str(training_cfg.get("dataset_device", "cpu")).lower()
    if dataset_device == "auto":
        dataset_device = "cuda" if torch.cuda.is_available() else "cpu"
    if dataset_device == "cuda":
        return 0
        
    cfg_workers = training_cfg.get("num_workers", None)
    cpu_count = os.cpu_count() or 1
    max_workers = max(1, min(8, cpu_count // 2))
    if cfg_workers is None or str(cfg_workers).lower() == "auto":
        return 0 if dataset_len < 5000 else max_workers
    cfg_workers = int(cfg_workers)
    if dataset_len < 2000:
        return 0
    if cfg_workers <= 0:
        return 0
    return min(cfg_workers, max_workers)

def _resolve_pin_memory(training_cfg: DictConfig) -> bool:
    dataset_device = str(training_cfg.get("dataset_device", "cpu")).lower()
    if dataset_device == "auto":
        dataset_device = "cuda" if torch.cuda.is_available() else "cpu"
    if dataset_device == "cuda":
        return False
    return bool(training_cfg.get("pin_memory", True))

def _resolve_prefetch_factor(training_cfg: DictConfig) -> int:
    cfg_prefetch = training_cfg.get("prefetch_factor", 4)
    try:
        return max(2, int(cfg_prefetch))
    except Exception:
        return 4


def _resolve_fast_indexing(training_cfg: DictConfig, dataset_device: str) -> bool:
    flag = training_cfg.get("fast_indexing", "auto")
    if isinstance(flag, bool):
        return flag
    flag_lower = str(flag).lower()
    if flag_lower in ("true", "yes", "1"):
        return True
    if flag_lower in ("false", "no", "0"):
        return False
    return dataset_device == "cuda"


def _resolve_attention_logging(training_cfg: DictConfig, model_cfg: DictConfig, mode: str) -> tuple[bool, int]:
    log_flag = training_cfg.get("log_attention", "auto")
    if isinstance(log_flag, bool):
        log_attention = log_flag
    else:
        log_flag_lower = str(log_flag).lower()
        if log_flag_lower in ("true", "yes", "1"):
            log_attention = True
        elif log_flag_lower in ("false", "no", "0"):
            log_attention = False
        else:
            log_attention = mode != "hpo" and bool(model_cfg.get("log_attention", True))

    log_every_cfg = training_cfg.get("log_attention_every_n_epochs", "auto")
    if isinstance(log_every_cfg, int):
        log_every = log_every_cfg
    else:
        log_every_lower = str(log_every_cfg).lower()
        if log_every_lower in ("auto", "none", "null"):
            log_every = int(model_cfg.get("log_attention_every_n_epochs", 5))
        else:
            try:
                log_every = int(log_every_cfg)
            except Exception:
                log_every = int(model_cfg.get("log_attention_every_n_epochs", 5))

    if not log_attention:
        log_every = 0
    return log_attention, max(0, log_every)


def _resolve_monitor_config(
    training_cfg: DictConfig,
    metric_key: str,
    mode_key: str,
    default_metric: str = "val/selection_score",
    default_mode: str = "min",
) -> tuple[str, str]:
    monitor_metric = str(training_cfg.get(metric_key, default_metric) or default_metric)
    monitor_mode = str(training_cfg.get(mode_key, default_mode) or default_mode).lower()
    if monitor_mode not in {"min", "max"}:
        monitor_mode = default_mode
    return monitor_metric, monitor_mode


def _resolve_log_test_artifacts(training_cfg: DictConfig, data_summary: Dict[str, Any], out_seq_len: int) -> bool:
    flag = training_cfg.get("log_test_artifacts", "auto")
    if isinstance(flag, bool):
        return flag
    flag_lower = str(flag).lower()
    if flag_lower in ("true", "yes", "1"):
        return True
    if flag_lower in ("false", "no", "0"):
        return False
    max_rows = int(training_cfg.get("log_test_artifacts_max_rows", 2_000_000))
    approx_test_rows = int(data_summary.get("n_rows", 0) * 0.15) * max(1, int(out_seq_len))
    return approx_test_rows <= max_rows


def _build_train_sampler(training_cfg: DictConfig, dataset) -> WeightedRandomSampler | None:
    sampler_cfg = training_cfg.get("sampler", {}) or {}
    mode = str(sampler_cfg.get("mode", "uniform") or "uniform").lower().strip()
    if mode in {"uniform", "none", "disabled"}:
        return None
    peak_threshold = float(sampler_cfg.get("peak_threshold", 35.0))
    severity_thresholds = sampler_cfg.get("severity_thresholds")
    if severity_thresholds is not None:
        severity_thresholds = [float(v) for v in severity_thresholds]
    weights = dataset.compute_sample_weights(
        mode=mode,
        peak_threshold=peak_threshold,
        severity_thresholds=severity_thresholds,
    )
    weights_tensor = torch.as_tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weights_tensor, num_samples=len(weights_tensor), replacement=True)

def _should_compile_for_hpo(cfg: DictConfig, steps_per_epoch: int | None = None) -> bool:
    flag = cfg.training.get("compile_for_hpo", "auto")
    if isinstance(flag, bool):
        return flag
    if isinstance(flag, str):
        flag_lower = flag.lower()
        if flag_lower in ("true", "yes", "1"):
            return True
        if flag_lower in ("false", "no", "0"):
            return False
    if not hasattr(torch, "compile"):
        return False
    if cfg.training.get("dataset_device", "cpu") != "cuda":
        return False

    min_epochs = int(cfg.training.get("compile_hpo_min_epochs", 25))
    min_total_steps = int(cfg.training.get("compile_hpo_min_total_steps", 0))
    max_trials = int(cfg.training.get("compile_hpo_max_trials", 5))
    max_epochs = int(cfg.optimization.get("max_epochs", 0) or 0)
    n_trials = int(cfg.optimization.get("n_trials", 0) or 0)
    if max_epochs <= 0 or n_trials <= 0:
        return False
    if max_epochs < min_epochs or n_trials > max_trials:
        return False
    if min_total_steps > 0 and steps_per_epoch:
        total_steps = max_epochs * steps_per_epoch
        if total_steps < min_total_steps:
            return False
    return True


def _parse_hydra_optuna_range(trial: optuna.Trial, param_name: str, range_str: str) -> Any:
    """
    Parses Hydra Optuna Sweeper syntax to Optuna trial suggestions.
    Supported formats:
    - choice(a, b, c)
    - range(start, stop, step=step)
    - interval(low, high)
    """
    import re
    
    # choice(a, b, c) or choice([a, b, c])
    choice_match = re.match(r"choice\((.*)\)", str(range_str))
    if choice_match:
        content = choice_match.group(1)
        content = content.replace("[", "").replace("]", "")
        choices = [x.strip() for x in content.split(",")]
        
        # Try to convert to numbers
        parsed_choices = []
        for c in choices:
            try:
                if "." in c:
                    parsed_choices.append(float(c))
                else:
                    parsed_choices.append(int(c))
            except ValueError:
                parsed_choices.append(c.strip("'").strip('"'))
        
        return trial.suggest_categorical(param_name, parsed_choices)

    # range(start, stop, step=step)
    range_match = re.match(r"range\(([^,]+),([^,]+)(?:,\s*step=([^)]+))?\)", str(range_str))
    if range_match:
        start = int(range_match.group(1))
        stop = int(range_match.group(2))
        step = int(range_match.group(3)) if range_match.group(3) else 1
        return trial.suggest_int(param_name, start, stop, step=step)

    # interval(low, high)
    interval_match = re.match(r"interval\(([^,]+),([^)]+)\)", str(range_str))
    if interval_match:
        low = float(interval_match.group(1))
        high = float(interval_match.group(2))
        return trial.suggest_float(param_name, low, high)

    # Fallback for direct values (int/float)
    try:
        if "." in str(range_str):
            return float(range_str)
        return int(range_str)
    except ValueError:
        return range_str


def _loss_cfg_key_to_hparam_name(loss_key: str) -> str:
    loss_key = str(loss_key)
    if "." in loss_key:
        return f"losscfg__{loss_key.replace('.', '__')}"
    return f"loss_{loss_key}"


def _split_model_and_loss_hparams(hparams: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, Any]]:
    model_params: Dict[str, Any] = {}
    loss_params: Dict[str, Any] = {}
    for key, value in (hparams or {}).items():
        if key.startswith("losscfg__"):
            loss_params[key[len("losscfg__"):].replace("__", ".")] = value
            continue
        if key.startswith("loss_"):
            loss_params[key[len("loss_"):]] = value
            continue
        model_params[key] = value
    return model_params, loss_params


def _merge_hparams_into_cfg(cfg: DictConfig, hparams: Dict[str, Any]) -> DictConfig:
    merged_cfg = cfg.copy()
    model_params, loss_params = _split_model_and_loss_hparams(hparams)
    OmegaConf.update(merged_cfg, "model", {**merged_cfg.model, **model_params})
    for loss_key, loss_value in loss_params.items():
        OmegaConf.update(merged_cfg, f"model.loss_config.{loss_key}", loss_value)
    return merged_cfg


def _compute_optuna_trials_to_run(
    trials: List[optuna.trial.FrozenTrial],
    required_trials: int,
    min_completed_trials: int = 0,
) -> int:
    finalized_states = {
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.PRUNED,
        optuna.trial.TrialState.FAIL,
    }
    finalized_trials = [trial for trial in trials if trial.state in finalized_states]
    completed_trials = [trial for trial in trials if trial.state == optuna.trial.TrialState.COMPLETE]

    remaining_budget = max(0, int(required_trials) - len(finalized_trials))
    completed_deficit = max(0, int(min_completed_trials) - len(completed_trials))
    return max(remaining_budget, completed_deficit)


def _build_cv_split_mlflow_params(splits, strategy: str) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "training_cv_split_strategy": strategy,
        "training_cv_fold_count": len(splits),
    }
    for idx, (train_dates, val_dates) in enumerate(splits, start=1):
        train_idx = pd.to_datetime(pd.Index(train_dates))
        val_idx = pd.to_datetime(pd.Index(val_dates))
        if train_idx.empty or val_idx.empty:
            continue
        params.update({
            f"training_cv_fold_{idx}_train_start": str(train_idx.min()),
            f"training_cv_fold_{idx}_train_end": str(train_idx.max()),
            f"training_cv_fold_{idx}_val_start": str(val_idx.min()),
            f"training_cv_fold_{idx}_val_end": str(val_idx.max()),
            f"training_cv_fold_{idx}_train_years": ",".join(str(y) for y in sorted(train_idx.year.unique())),
            f"training_cv_fold_{idx}_val_years": ",".join(str(y) for y in sorted(val_idx.year.unique())),
            f"training_cv_fold_{idx}_train_hours": int(len(train_idx)),
            f"training_cv_fold_{idx}_val_hours": int(len(val_idx)),
        })
    return params


def _log_final_training_state(trainer: pl.Trainer, monitor_metric: str) -> None:
    metrics: Dict[str, float] = {"epochs_trained": float(trainer.current_epoch)}
    best_score = getattr(trainer.checkpoint_callback, "best_model_score", None)
    if best_score is not None:
        try:
            metrics["best_monitor_metric"] = float(best_score.detach().cpu().item())
        except Exception:
            metrics["best_monitor_metric"] = float(best_score)
    val_loss = trainer.callback_metrics.get("val/loss")
    if val_loss is not None:
        try:
            metrics["best_val_loss"] = float(val_loss.detach().cpu().item())
        except Exception:
            metrics["best_val_loss"] = float(val_loss)
    mlflow.log_param("final_monitor_metric", monitor_metric)
    mlflow.log_metrics(metrics)


def _resolve_effective_data_source_cfg(cfg: DictConfig) -> DictConfig:
    data_source_cfg = cfg.data_source.copy()
    OmegaConf.set_struct(data_source_cfg, False)  # aceita chaves de split/periodo ausentes no YAML da fonte
    if cfg.get("period") is not None:
        period_overrides: Dict[str, Any] = {}
        for key in ("start_date", "end_date", "end_training_date", "exclude_covid_period"):
            if cfg.period.get(key, None) is not None:
                period_overrides[key] = cfg.period.get(key)
        period_ds = cfg.period.get("data_source")
        if period_ds is not None:
            period_overrides.update(OmegaConf.to_container(period_ds, resolve=True) or {})
        if period_overrides:
            data_source_cfg = OmegaConf.merge(data_source_cfg, OmegaConf.create(period_overrides))

    split_overrides: Dict[str, Any] = {}
    for key in (
        "val_ratio", "test_ratio", "split_strategy", "train_years", "val_years", "test_years",
        "train_end", "val_end", "test_end",
    ):
        if cfg.training.get(key, None) is not None:
            split_overrides[key] = cfg.training.get(key)
    if split_overrides:
        data_source_cfg = OmegaConf.merge(data_source_cfg, OmegaConf.create(split_overrides))
    return data_source_cfg


def _resolve_hpo_raw_wide_path(cfg: DictConfig) -> Path:
    data_source_cfg = _resolve_effective_data_source_cfg(cfg)
    data_root = Path(str(data_source_cfg.get("data_root", cfg.data_source.get("data_root", ""))))
    consolidated_name = str(data_source_cfg.get("consolidated_raw_name", "bruto_consolidado.csv"))
    path = Path(consolidated_name)
    if path.is_absolute():
        return path
    return data_root / consolidated_name


def _uses_thesis_builder(cfg: DictConfig) -> bool:
    return str(cfg.get("feature_set", {}).get("builder", "") or "").lower() == "thesis"


def _thesis_spec_from_cfg(cfg: DictConfig) -> thesis_dataset.ThesisDatasetSpec:
    feature_cfg = cfg.get("feature_set", {})
    data_source_cfg = _resolve_effective_data_source_cfg(cfg)
    stations = list(data_source_cfg.get("estacoes") or [])
    return thesis_dataset.ThesisDatasetSpec(
        station=str(stations[0]) if stations else "Sapo",
        contract=str(feature_cfg.get("thesis_contract", "clean_pm10_decoder_proxy")),
        imputation=str(cfg.imputation.name),
        fourier_order=int(feature_cfg.get("fourier_order", 2)),
        trim_rows=int(feature_cfg.get("thesis_trim_rows", thesis_dataset.DEFAULT_TRIM_ROWS)),
        start_date=str(data_source_cfg.get("start_date")) if data_source_cfg.get("start_date") else None,
        end_date=str(data_source_cfg.get("end_date")) if data_source_cfg.get("end_date") else None,
    )


def _load_thesis_raw_wide(cfg: DictConfig) -> pd.DataFrame:
    data_source_cfg = _resolve_effective_data_source_cfg(cfg)
    spec = _thesis_spec_from_cfg(cfg)
    raw_files = data_source_cfg.get("raw_files") or {}
    filename = raw_files.get(spec.station)
    if filename is None:
        raise ValueError(f"data_source.raw_files nao define a estacao {spec.station!r}.")
    path = Path(str(data_source_cfg.get("data_root", "data"))) / str(filename)
    if not path.exists():
        raise FileNotFoundError(f"CSV bruto para a HPO por dobra nao encontrado: {path}")
    return thesis_dataset.load_raw_station_wide(path, station=spec.station)


def _load_hpo_raw_wide(cfg: DictConfig) -> pd.DataFrame:
    if _uses_thesis_builder(cfg):
        return _load_thesis_raw_wide(cfg)
    data_source_cfg = _resolve_effective_data_source_cfg(cfg)
    raw_wide_path = _resolve_hpo_raw_wide_path(cfg)
    if not raw_wide_path.exists():
        raise FileNotFoundError(
            "HPO com imputacao fold-specific requer o CSV bruto consolidado. "
            f"Arquivo nao encontrado: {raw_wide_path}. "
            "Execute a preparacao de dados ou defina training.hpo_fold_specific_imputation=false "
            "apenas para reproduzir o comportamento legado."
        )

    df_wide = pd.read_csv(raw_wide_path, index_col=0, parse_dates=True)
    if not isinstance(df_wide.index, pd.DatetimeIndex):
        df_wide.index = pd.to_datetime(df_wide.index, errors="coerce", format="mixed")
        df_wide = df_wide[df_wide.index.notna()]
    df_wide = df_wide.sort_index()
    return filter_wide_by_period(
        df_wide=df_wide,
        start_date=data_source_cfg.get("start_date"),
        end_date=data_source_cfg.get("end_date"),
        exclude_covid=bool(data_source_cfg.get("exclude_covid_period", False)),
    )


def _align_processed_columns(df: pd.DataFrame, reference_columns: List[str]) -> pd.DataFrame:
    missing_columns = [col for col in reference_columns if col not in df.columns]
    required_missing = [col for col in missing_columns if col in {"Data e Hora", "Estacao"}]
    if required_missing:
        raise ValueError(f"Dataset fold-specific sem colunas obrigatorias: {required_missing}")

    aligned = df.copy()
    for col in missing_columns:
        aligned[col] = 0.0
    return aligned[reference_columns].copy()


def _prepare_hpo_fold_processed_dataframes(
    cfg: DictConfig,
    raw_wide: pd.DataFrame,
    train_dates: List[pd.Timestamp],
    val_dates: List[pd.Timestamp],
    reference_columns: List[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_source_cfg = _resolve_effective_data_source_cfg(cfg)
    train_idx = pd.to_datetime(pd.Index(train_dates))
    val_idx = pd.to_datetime(pd.Index(val_dates))
    if train_idx.empty or val_idx.empty:
        raise ValueError("Fold HPO invalido: treino/validacao vazios.")

    train_end = train_idx.max()
    fold_end = val_idx.max()
    raw_fold = raw_wide[raw_wide.index <= fold_end].copy()
    if raw_fold.empty:
        raise ValueError(f"Fold HPO sem dados brutos ate {fold_end}.")

    if _uses_thesis_builder(cfg):
        # Imputacao, defasagens causais de PM10 e demais atributos sao recalculados
        # apenas com dados ate o corte da dobra (sem ancoras posteriores).
        df_processed = thesis_dataset.build_thesis_dataset(
            raw_fold,
            end_training_date=train_end,
            spec=_thesis_spec_from_cfg(cfg),
        )
        absent = [col for col in reference_columns if col not in df_processed.columns]
        if absent:
            # Nunca preencher com zeros: atributos causais ausentes invalidariam a HPO.
            raise ValueError(f"Dataset por dobra (thesis) sem colunas do contrato: {absent}")
        df_processed = df_processed[reference_columns].copy()
        df_train_split = df_processed[df_processed["Data e Hora"].isin(train_idx)]
        df_val_split = df_processed[df_processed["Data e Hora"].isin(val_idx)]
        if df_train_split.empty or df_val_split.empty:
            raise ValueError(
                "Preparacao fold-specific (thesis) gerou split vazio. "
                f"train_rows={len(df_train_split)}, val_rows={len(df_val_split)}"
            )
        return df_train_split, df_val_split

    imputation_result = impute_wide_fit_train_transform_all(
        df_wide=raw_fold,
        method_name=cfg.imputation.name,
        end_training_date=train_end,
        params=cfg.imputation.get("params", {}) or {},
    )
    df_long = processing.wide_to_station_long(
        imputation_result.df_imputed,
        stations=list(data_source_cfg.get("estacoes") or []),
    )

    feature_cfg = cfg.feature_set.copy()
    if cfg.get("log_target", False):
        OmegaConf.set_struct(feature_cfg, False)
        OmegaConf.update(feature_cfg, "log_target", True, force_add=True)

    feature_cols = list(feature_cfg.get("use_cols", data_source_cfg.get("use_cols", [])))
    df_processed = processing.prepare_features(
        df=df_long,
        target_col=data_source_cfg.get("target_col", cfg.data_source.target_col),
        feature_cols=feature_cols,
        use_time_features=feature_cfg.get("use_time_features", False),
        fourier_order=feature_cfg.get("fourier_order", 0),
        use_lag_24=feature_cfg.get("use_lag_24", False),
        log_target=feature_cfg.get("log_target", False),
        use_physics_features=feature_cfg.get("use_physics_features", False),
        use_multistation_context=feature_cfg.get("use_multistation_context", False),
        use_traffic_features=feature_cfg.get("use_traffic_features", False),
        use_long_lags=feature_cfg.get("use_long_lags", False),
        use_chemical_features=feature_cfg.get("use_chemical_features", False),
        use_rolling_stats=feature_cfg.get("use_rolling_stats", False),
        rolling_windows=feature_cfg.get("rolling_windows", None),
        use_missingness_features=feature_cfg.get("use_missingness_features", False),
        use_normalization_features=feature_cfg.get("use_normalization_features", False),
        use_causal_meteo_proxies=feature_cfg.get("use_causal_meteo_proxies", False),
        causal_proxy_lag_hours=feature_cfg.get("causal_proxy_lag_hours", 24),
        causal_proxy_short_lag_hours=feature_cfg.get("causal_proxy_short_lag_hours", 1),
        causal_proxy_trend_lag_hours=feature_cfg.get("causal_proxy_trend_lag_hours", 3),
        causal_proxy_columns=feature_cfg.get("causal_proxy_columns", None),
        use_history_compaction=feature_cfg.get("use_history_compaction", False),
        history_compaction_window=feature_cfg.get("history_compaction_window", 168),
        history_compaction_block=feature_cfg.get("history_compaction_block", 6),
        history_compaction_columns=feature_cfg.get("history_compaction_columns", None),
        drop_constant_features=feature_cfg.get("drop_constant_features", False),
    )
    df_processed = _align_processed_columns(df_processed, reference_columns)

    df_train_split = df_processed[df_processed["Data e Hora"].isin(train_idx)]
    df_val_split = df_processed[df_processed["Data e Hora"].isin(val_idx)]
    if df_train_split.empty or df_val_split.empty:
        raise ValueError(
            "Preparacao fold-specific gerou split vazio. "
            f"train_rows={len(df_train_split)}, val_rows={len(df_val_split)}, "
            f"train_end={train_end}, val_end={fold_end}"
        )
    return df_train_split, df_val_split


def get_search_space(trial: optuna.Trial, cfg: DictConfig) -> Dict[str, Any]:
    """
    Define o espaço de busca do HPO.
    Prioridade:
    1. Definições no YAML (hydra.sweeper.params)
    2. Defaults hardcoded (fallback)
    """
    params = {}
    model_name = cfg.model.name
    
    # Mapeamento de nomes do Hydra (model.xxx) para nomes internos do script
    # Chave: sufixo do parâmetro no hydra (ex: hidden_dim_encoder)
    # Valor: nome da chave no dicionário de params (ex: hidden_dim_encoder)
    # Casos especiais como loss_config são tratados abaixo.
    
    sweeper_params = cfg.get("hydra", {}).get("sweeper", {}).get("params", {})
    
    # Se houver configuração no YAML, usamos ela
    if sweeper_params:
        for key, value in sweeper_params.items():
            # key ex: model.hidden_dim_encoder, model.loss_config.underestimate_weight

            # 1. Mapeamento genérico de Loss Config
            if key.startswith("model.loss_config."):
                loss_key = key.split("model.loss_config.", 1)[1]
                param_name = _loss_cfg_key_to_hparam_name(loss_key)
                params[param_name] = _parse_hydra_optuna_range(trial, param_name, value)
                continue

            # 2. General Params (model.lr -> lr, model.hidden_dim -> hidden_dim)
            if key.startswith("model."):
                param_name = key.split("model.")[1]
                # Ignora loss_config pois já tratamos (ou não é um hyperparam simples)
                if "loss_config" not in param_name:
                    params[param_name] = _parse_hydra_optuna_range(trial, param_name, value)
                    
        # Se encontramos parâmetros no YAML, retornamos (assumimos que o usuário configurou tudo que queria)
        # Se o usuário configurou PARCIALMENTE, o resto ficará fixo no default do model.yaml, 
        # o que é o comportamento esperado (não otimizar o que não está no sweeper).
        if params:
            return params

    # --- FALLBACK: Se não houver config no YAML, usa o padrão hardcoded ---
    # (Mantendo lógica original para retrocompatibilidade)
    
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }

    MAX_LAYERS = 6

    if ("lstm" in model_name and model_name != "p_slstm") or "seq2seq_basic" in model_name:
        params["hidden_dim"] = trial.suggest_int("hidden_dim", 32, 256, step=32)
        params["num_layers"] = trial.suggest_int("num_layers", 1, MAX_LAYERS)

    elif "seq2seq_attention" in model_name:
        params["hidden_dim_encoder"] = trial.suggest_int("hidden_dim_encoder", 32, 256, step=32)
        params["hidden_dim_decoder"] = trial.suggest_int("hidden_dim_decoder", 32, 256, step=32)
        params["num_layers"] = trial.suggest_int("num_layers", 1, MAX_LAYERS)
        
        if cfg.model.get("use_moe", False):
            params["num_experts"] = trial.suggest_int("num_experts", 2, 8)
        
        loss_type = cfg.model.get("loss_config", {}).get("type", "default")
        
        if loss_type in ("asymmetric", "adaptive_asymmetric"):
            params["loss_underestimate_weight"] = trial.suggest_float("loss_underestimate_weight", 2.0, 15.0)
            
        if loss_type == "adaptive_asymmetric":
            params["loss_gamma"] = trial.suggest_float("loss_gamma", 0.5, 5.0)
            params["loss_high_pollution_weight"] = trial.suggest_float("loss_high_pollution_weight", 1.0, 5.0)

        if loss_type == "regime_asymmetric_huber":
            params["loss_huber_delta"] = trial.suggest_float("loss_huber_delta", 0.5, 10.0)
            params["loss_moderate_weight"] = trial.suggest_float("loss_moderate_weight", 1.0, 4.0)
            params["loss_high_weight"] = trial.suggest_float("loss_high_weight", 1.0, 8.0)
            params["loss_high_underestimate_factor"] = trial.suggest_float(
                "loss_high_underestimate_factor", 1.0, 5.0
            )

    return params


def _objective(trial: optuna.Trial, cfg: DictConfig, cv_datasets, data_dims, parent_run_id):
    hparams_to_tune = get_search_space(trial, cfg)
    temp_cfg = _merge_hparams_into_cfg(cfg, hparams_to_tune)
        
    _configure_hardware(temp_cfg.training)

    model_class, _ = MODEL_CLASSES[temp_cfg.model.name]

    # Guardrail: falhar cedo com erro claro se faltar dimensão obrigatória.
    if temp_cfg.model.name == "seq2seq_basic":
        required_keys = ("encoder_input_dim", "decoder_input_dim", "out_seq_len")
    elif "seq2seq_attention" in temp_cfg.model.name:
        required_keys = ("encoder_input_dim", "decoder_input_dim_target_only", "decoder_exog_dim", "out_seq_len")
    else:
        required_keys = ("input_dim", "out_seq_len")

    missing_keys = [k for k in required_keys if k not in data_dims]
    if missing_keys:
        raise ValueError(
            f"Dimensões faltando para o modelo '{temp_cfg.model.name}': {missing_keys}. "
            f"data_dims={sorted(list(data_dims.keys()))}"
        )

    split_val_losses = []

    # Use CSVLogger/None instead of MLFlowLogger to avoid run spam in UI
    logger_internal = False 

    # Cross-validation temporal: cada fold reinicia o modelo e expande a janela de treino.
    for i, cv_data in enumerate(cv_datasets):
        # Reiniciar modelo a cada fold
        ds_train = cv_data["train"]
        ds_val = cv_data["val"]
        steps_per_epoch = max(1, int(np.ceil(len(ds_train) / temp_cfg.training.batch_size_train)))
        model_kwargs = {**data_dims, **temp_cfg.model, "scheduler": temp_cfg.training.scheduler}
        model_kwargs["compile_model"] = _should_compile_for_hpo(temp_cfg, steps_per_epoch=steps_per_epoch)
        model_kwargs["log_train_metrics"] = temp_cfg.training.get("log_train_metrics", True)
        log_attention, log_every = _resolve_attention_logging(temp_cfg.training, temp_cfg.model, mode="hpo")
        model_kwargs["log_attention"] = log_attention
        model_kwargs["log_attention_every_n_epochs"] = log_every
        model_kwargs["selection_metric_cfg"] = OmegaConf.to_container(
            temp_cfg.get("selection_metric", {}),
            resolve=True,
        ) or {}
        model_kwargs["ignore_imputed_target_for_loss"] = bool(
            temp_cfg.get("ignore_imputed_target_for_loss", True)
        )
        model_kwargs["ignore_imputed_target_for_metrics"] = bool(
            temp_cfg.get("ignore_imputed_target_for_metrics", True)
        )
        model = model_class(**model_kwargs)

        # Otimização para FastTensorDataset (Dataset em memória)
        optimal_workers = _resolve_num_workers(temp_cfg.training, len(ds_train))
        pin_memory = _resolve_pin_memory(temp_cfg.training)
        persistent_workers = optimal_workers > 0
        worker_kwargs = {}
        if persistent_workers:
            worker_kwargs["persistent_workers"] = True
            worker_kwargs["prefetch_factor"] = _resolve_prefetch_factor(temp_cfg.training)

        collate_fn = datasets.fast_collate_fn
        if getattr(ds_train, "fast_indexing", False):
            collate_fn = datasets.make_fast_collate_fn(ds_train)
        train_sampler = _build_train_sampler(temp_cfg.training, ds_train)

        dl_train = DataLoader(
            ds_train,
            batch_size=temp_cfg.training.batch_size_train,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=optimal_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            **worker_kwargs,
        )
        dl_val = DataLoader(
            ds_val,
            batch_size=temp_cfg.training.batch_size_val,
            shuffle=False,
            num_workers=optimal_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            **worker_kwargs,
        )

        # OTIMIZAÇÃO: Callbacks com Pruning do Optuna
        # Se a trial for ruim nas primeiras epochs, ela morre aqui e economiza tempo.
        patience_hpo = int(temp_cfg.training.get("patience_hpo", 5))
        monitor_metric_hpo, monitor_mode_hpo = _resolve_monitor_config(
            temp_cfg.training,
            metric_key="monitor_metric_hpo",
            mode_key="monitor_mode_hpo",
        )
        callbacks = [EarlyStopping(monitor=monitor_metric_hpo, patience=patience_hpo, mode=monitor_mode_hpo)]
        if i == 0 or not bool(temp_cfg.optimization.get("prune_first_fold_only", True)):
            # O Hyperband trata o "passo" como recurso (epocas, ate max_epochs). Por isso so a primeira dobra
            # reporta: com deslocamento por dobra os degraus (4, 12, 36...) cairiam na epoca 0 da dobra 3,
            # comparando modelos recem-inicializados. A metrica da tentativa continua sendo a media das dobras.
            callbacks.append(OptunaFoldPruningCallback(
                trial,
                monitor=monitor_metric_hpo,
                step_offset=0 if bool(temp_cfg.optimization.get("prune_first_fold_only", True))
                else i * int(temp_cfg.optimization.get("max_epochs", 1)),
            ))

        deterministic = temp_cfg.training.get("deterministic", False)
        accelerator, devices, precision = _resolve_trainer_runtime(temp_cfg.training, _get_gpu_info())
        trainer = pl.Trainer(
            max_epochs=temp_cfg.optimization.max_epochs,
            logger=logger_internal,
            callbacks=callbacks,
            accelerator=accelerator,
            devices=devices,
            precision=precision,
            deterministic=deterministic,
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            gradient_clip_val=temp_cfg.training.get("gradient_clip_val", 1.0),
            num_sanity_val_steps=0,
            benchmark=not deterministic,
        )

        try:
            trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)
            val_loss = trainer.callback_metrics.get(monitor_metric_hpo)
        except optuna.exceptions.TrialPruned:
            raise optuna.exceptions.TrialPruned()
        except Exception as e:
            print(f"ERRO NA TRIAL: {e}")
            return float("inf")

        if val_loss is not None:
            fold_metric = val_loss.item()
            split_val_losses.append(fold_metric)
            try:
                mlflow.log_metric(f"optuna_trial_fold_{i + 1}_val", fold_metric, step=trial.number)
            except Exception:
                pass
        else:
            split_val_losses.append(float("inf"))

    # Métrica final da trial é a média dos folds
    final_metric = np.mean([loss for loss in split_val_losses if not np.isinf(loss)]) if split_val_losses else float(
        "inf")

    # Log manual da métrica final no MLflow Parent Run
    try:
        mlflow.log_metric("optuna_trial_val_mean", final_metric, step=trial.number)
    except Exception:
        pass

    return final_metric


def run_optuna_study(cfg: DictConfig, dataset_path: str, parent_run_id: str) -> Dict[str, Any]:
    pl.seed_everything(cfg.seed, workers=True)
    _configure_hardware(cfg.training)

    # Dados únicos (carregados 1x)
    df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    unique_dates = sorted(df_full["Data e Hora"].unique())

    # Divisão treino+val para HPO (sem usar o teste final).
    # Em modo calendar_year, usa treino+validacao oficiais e reserva o ano de teste.
    train_dates_final, val_dates_final, _test_dates_final = processing.resolve_holdout_split_dates(
        unique_dates,
        split_cfg=cfg.training,
        default_val_ratio=float(cfg.training.get("val_ratio", 0.15)),
        default_test_ratio=float(cfg.training.get("test_ratio", 0.15)),
    )
    train_val_dates = sorted(train_dates_final + val_dates_final)
    df_train_val = df_full[df_full["Data e Hora"].isin(train_val_dates)]

    numeric_cols = sorted([c for c in df_full.columns if c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df_full[c])])
    data_summary = _summarize_dataset(df_full, numeric_cols)
    gpu_info = _get_gpu_info()
    dataset_device = _auto_select_dataset_device(
        cfg.training,
        data_summary["n_rows"],
        data_summary["feature_dim"],
        gpu_info
    )
    OmegaConf.update(cfg, "training.dataset_device", dataset_device)
    precision = _auto_select_precision(cfg.training, gpu_info)
    OmegaConf.update(cfg, "training.precision", precision)
    _apply_model_runtime_safety_overrides(cfg, gpu_info)
    fast_indexing = _resolve_fast_indexing(cfg.training, dataset_device)

    required_trials = int(cfg.optimization.n_trials or 0)
    min_completed_trials = int(cfg.optimization.get("min_completed_trials", 0) or 0)
    if required_trials <= 0 and min_completed_trials <= 0:
        return {}

    # Criar splits walk-forward. Em split anual oficial, isto gera folds por ano
    # completo dentro de treino+validacao, preservando o teste final fora do HPO.
    cv_strategy = processing.resolve_walk_forward_split_strategy(cfg.training)
    splits = processing.resolve_walk_forward_splits(
        train_val_dates,
        split_cfg=cfg.training,
    )
    if not splits:
        raise ValueError(
            "Nenhum fold de walk-forward foi criado para o HPO. "
            f"strategy={cv_strategy}, n_splits_validation={cfg.training.get('n_splits_validation')}"
        )

    cv_embargo_size = int(cfg.training.get("cv_embargo_size", cfg.training.get("embargo_size", 0)) or 0)
    if processing.leakage_checks_enabled(cfg.training.get("leakage_checks", None)):
        for train_dates, val_dates in splits:
            processing.validate_temporal_split(train_dates, val_dates, embargo_hours=cv_embargo_size)
    cv_mlflow_params = _build_cv_split_mlflow_params(splits, cv_strategy)
    use_hpo_fold_specific_imputation = bool(cfg.training.get("hpo_fold_specific_imputation", True))
    raw_wide_for_hpo = _load_hpo_raw_wide(cfg) if use_hpo_fold_specific_imputation else None

    # Dimensões do modelo derivadas do dataset
    num_numeric = len(numeric_cols)
    num_stations = df_full["Estacao"].nunique()
    include_station_features = cfg.model.get("include_station_features", True)
    feature_dim = num_numeric + (num_stations if include_station_features else 0)

    decoder_exog_indices = _resolve_decoder_exog_indices_for_cfg(cfg, numeric_cols, num_stations)
    decoder_exog_dim = len(decoder_exog_indices)
    aux_target_indices, aux_target_names = _resolve_multi_target_aux_indices_for_cfg(cfg, numeric_cols)
    dataset_return_full_target = bool(cfg.model.get("return_full_target", False)) or bool(aux_target_indices)
    dataset_full_target_indices = aux_target_indices if aux_target_indices else cfg.model.get("full_target_indices", None)
    data_dims = {
        "input_dim": feature_dim,
        "encoder_input_dim": feature_dim,
        # Para Seq2Seq básico, o decoder recebe [target_t, exógenas_t] em cada passo.
        # Para modelos com atenção, usamos a decomposição target-only + exógenas.
        "decoder_input_dim": 1 + decoder_exog_dim,
        "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": decoder_exog_dim,  # -1 remove o target
        "out_seq_len": cfg.experiment.out_seq_len,
        "target_idx_in_numeric": numeric_cols.index(cfg.data_source.target_col),
        "num_station_features": num_stations if include_station_features else 0,
        "aux_target_dim": len(aux_target_indices),
        "aux_target_indices_in_numeric": aux_target_indices,
        "aux_target_names": aux_target_names,
    }

    # Prepara datasets por fold para reduzir overhead de CPU entre trials
    _, dataset_class = MODEL_CLASSES[cfg.model.name]
    normalization_cfg = cfg.get("normalization", OmegaConf.create({"strategy": "station_train_only"}))
    normalization_strategy = normalization_cfg.get("strategy", "station_train_only")
    if normalization_strategy not in {"station_train_only", "global_train_only"}:
        warnings.warn(
            f"Unknown normalization.strategy={normalization_strategy!r}; using fold train-only station stats.",
            RuntimeWarning,
            stacklevel=2,
        )

    cv_datasets = []
    return_future_inputs = bool(cfg.model.get("use_known_future_inputs", False))
    known_future_mode = cfg.model.get("known_future_mode", cfg.get("known_future_mode", "strict_causal"))
    known_future_allow_prefixes = cfg.model.get("known_future_allowlist_prefixes", None)
    known_future_allow_exact = cfg.model.get("known_future_allowlist_exact", None)
    known_future_exclude_prefixes = cfg.model.get("known_future_exclude_prefixes", None)
    reference_columns = list(df_full.columns)
    for train_dates, val_dates in splits:
        if raw_wide_for_hpo is not None:
            df_train_split, df_val_split = _prepare_hpo_fold_processed_dataframes(
                cfg,
                raw_wide=raw_wide_for_hpo,
                train_dates=train_dates,
                val_dates=val_dates,
                reference_columns=reference_columns,
            )
        else:
            df_train_split = df_train_val[df_train_val["Data e Hora"].isin(train_dates)]
            df_val_split = df_train_val[df_train_val["Data e Hora"].isin(val_dates)]

        station_stats = processing.compute_station_stats(
            df_train_split,
            numeric_cols,
            ignore_imputed_values=bool(normalization_cfg.get("ignore_imputed_values", False)),
        )

        decoder_exog_exclude = cfg.model.get("decoder_exog_exclude_prefixes", [])
        decoder_exog_allow_prefixes = cfg.model.get("decoder_exog_allowlist_prefixes", None)
        decoder_exog_allow_exact = cfg.model.get("decoder_exog_allowlist_exact", None)
        decoder_exog_mode = cfg.model.get("decoder_exog_mode", "default")
        dataset_freq = cfg.get("dataset", {}).get("freq", "h")
        ds_train = dataset_class(
            df_train_split,
            cfg.experiment.in_seq_len,
            cfg.experiment.out_seq_len,
            cfg.data_source.target_col,
            station_stats,
            freq=dataset_freq,
            device=cfg.training.get("dataset_device", "cpu"),
            fast_indexing=fast_indexing,
            return_station=False,
            decoder_exog_exclude_prefixes=decoder_exog_exclude,
            decoder_exog_allowlist_prefixes=decoder_exog_allow_prefixes,
            decoder_exog_allowlist_exact=decoder_exog_allow_exact,
            decoder_exog_mode=decoder_exog_mode,
            include_station_features=include_station_features,
            return_full_target=dataset_return_full_target,
            full_target_indices=dataset_full_target_indices,
            return_time_features=cfg.get("dataset", {}).get("return_time_features", False),
            return_future_inputs=return_future_inputs,
            known_future_mode=known_future_mode,
            known_future_allowlist_prefixes=known_future_allow_prefixes,
            known_future_allowlist_exact=known_future_allow_exact,
            known_future_exclude_prefixes=known_future_exclude_prefixes,
            window_stride=cfg.get("dataset", {}).get("train_window_stride", 1),
            return_encoder_target_observed_mask=bool(cfg.model.get("residual_baseline_use_observed_mask", False)),
        )
        ds_val = dataset_class(
            df_val_split,
            cfg.experiment.in_seq_len,
            cfg.experiment.out_seq_len,
            cfg.data_source.target_col,
            station_stats,
            freq=dataset_freq,
            device=cfg.training.get("dataset_device", "cpu"),
            fast_indexing=fast_indexing,
            return_station=True,
            decoder_exog_exclude_prefixes=decoder_exog_exclude,
            decoder_exog_allowlist_prefixes=decoder_exog_allow_prefixes,
            decoder_exog_allowlist_exact=decoder_exog_allow_exact,
            decoder_exog_mode=decoder_exog_mode,
            include_station_features=include_station_features,
            return_full_target=dataset_return_full_target,
            full_target_indices=dataset_full_target_indices,
            return_time_features=cfg.get("dataset", {}).get("return_time_features", False),
            return_future_inputs=return_future_inputs,
            known_future_mode=known_future_mode,
            known_future_allowlist_prefixes=known_future_allow_prefixes,
            known_future_allowlist_exact=known_future_allow_exact,
            known_future_exclude_prefixes=known_future_exclude_prefixes,
            window_stride=cfg.get("dataset", {}).get("eval_window_stride", 1),
            return_encoder_target_observed_mask=bool(cfg.model.get("residual_baseline_use_observed_mask", False)),
        )
        cv_datasets.append({"train": ds_train, "val": ds_val})

    trials_to_run = required_trials

    # Optuna Setup
    storage_name = _resolve_optuna_storage_uri()
    study_name = _build_optuna_study_name(cfg)

    study = optuna.create_study(
        direction="minimize",
        study_name=study_name,
        storage=storage_name,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=int(cfg.get("seed", 42))),
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=int(cfg.optimization.get("pruner_min_resource", 1)),
            max_resource=cfg.optimization.max_epochs,
            reduction_factor=3
        )
    )

    if required_trials > 0:
        trials_to_run = _compute_optuna_trials_to_run(
            trials=study.trials,
            required_trials=required_trials,
            min_completed_trials=min_completed_trials,
        )
        if trials_to_run <= 0:
            completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if not completed_trials:
                raise ValueError("Estudo do Optuna não possui trials completas para retornar best_trial.")
            return study.best_trial.params
    elif trials_to_run <= 0:
        return {}

    # Ensure we are in the parent context for the lambda logging
    # RTX 3070 (8GB) agüenta n_jobs=2 para modelos de TCC com batch sizes controlados
    active_run = mlflow.active_run()
    if active_run and active_run.info.run_id == parent_run_id:
        # Run is already active (called from run_quick_experiment)
        if gpu_info:
            mlflow.set_tags({
                "hardware_gpu": gpu_info.get("name", "unknown"),
                "hardware_gpu_mem_gb": gpu_info.get("total_mem_gb", "unknown"),
                "hardware_gpu_cc": f"{gpu_info.get('cc_major', 0)}.{gpu_info.get('cc_minor', 0)}",
            })
        dataset_auto_fraction = _resolve_dataset_auto_fraction(cfg.training, gpu_info)
        mlflow.log_params({
            "data_rows": data_summary["n_rows"],
            "data_features": data_summary["feature_dim"],
            "data_numeric_cols": data_summary["n_numeric"],
            "data_stations": data_summary["n_stations"],
            "data_mem_mb": data_summary["approx_mem_mb"],
            "training_dataset_device": cfg.training.get("dataset_device"),
            "training_precision_effective": cfg.training.get("precision"),
            "training_dataset_auto_mem_fraction": dataset_auto_fraction,
            "training_fast_indexing": fast_indexing,
            "training_hpo_fold_specific_imputation": use_hpo_fold_specific_imputation,
        })
        if raw_wide_for_hpo is not None:
            mlflow.log_param("training_hpo_raw_wide_path", str(_resolve_hpo_raw_wide_path(cfg)))
        mlflow.log_params(cv_mlflow_params)
        study.optimize(
            lambda trial: _objective(trial, cfg, cv_datasets, data_dims, parent_run_id),
            n_trials=trials_to_run,
            timeout=cfg.optimization.timeout_seconds,
            gc_after_trial=True,
            n_jobs=1
        )
    else:
        # Run needs to be activated (called standalone or differently)
        with mlflow.start_run(run_id=parent_run_id):
            if gpu_info:
                mlflow.set_tags({
                    "hardware_gpu": gpu_info.get("name", "unknown"),
                    "hardware_gpu_mem_gb": gpu_info.get("total_mem_gb", "unknown"),
                    "hardware_gpu_cc": f"{gpu_info.get('cc_major', 0)}.{gpu_info.get('cc_minor', 0)}",
                })
            dataset_auto_fraction = _resolve_dataset_auto_fraction(cfg.training, gpu_info)
            mlflow.log_params({
                "data_rows": data_summary["n_rows"],
                "data_features": data_summary["feature_dim"],
                "data_numeric_cols": data_summary["n_numeric"],
                "data_stations": data_summary["n_stations"],
                "data_mem_mb": data_summary["approx_mem_mb"],
                "training_dataset_device": cfg.training.get("dataset_device"),
                "training_precision_effective": cfg.training.get("precision"),
                "training_dataset_auto_mem_fraction": dataset_auto_fraction,
                "training_fast_indexing": fast_indexing,
                "training_hpo_fold_specific_imputation": use_hpo_fold_specific_imputation,
            })
            if raw_wide_for_hpo is not None:
                mlflow.log_param("training_hpo_raw_wide_path", str(_resolve_hpo_raw_wide_path(cfg)))
            mlflow.log_params(cv_mlflow_params)
            study.optimize(
                lambda trial: _objective(trial, cfg, cv_datasets, data_dims, parent_run_id),
                n_trials=trials_to_run,
                timeout=cfg.optimization.timeout_seconds,
                gc_after_trial=True,
                n_jobs=1
            )

    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        return {}
    return study.best_trial.params


def run_final_model_training(cfg: DictConfig, dataset_path: str, best_params: Dict[str, Any], parent_run_id: str) -> \
Dict[str, float]:
    pl.seed_everything(cfg.seed, workers=True)
    final_cfg = _merge_hparams_into_cfg(cfg, best_params.copy())
        
    _configure_hardware(final_cfg.training)

    df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    if processing.leakage_checks_enabled(final_cfg.training.get("leakage_checks", None)):
        processing.validate_no_future_features(df_full)
    numeric_cols = sorted([c for c in df_full.columns if
                           c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df_full[c])])
    data_summary = _summarize_dataset(df_full, numeric_cols)
    gpu_info = _get_gpu_info()
    dataset_device = _auto_select_dataset_device(
        final_cfg.training,
        data_summary["n_rows"],
        data_summary["feature_dim"],
        gpu_info
    )
    OmegaConf.update(final_cfg, "training.dataset_device", dataset_device)
    precision = _auto_select_precision(final_cfg.training, gpu_info)
    OmegaConf.update(final_cfg, "training.precision", precision)
    _apply_model_runtime_safety_overrides(final_cfg, gpu_info)
    fast_indexing = _resolve_fast_indexing(final_cfg.training, dataset_device)
    try:
        with mlflow.start_run(run_id=parent_run_id):
            if gpu_info:
                mlflow.set_tags({
                    "hardware_gpu": gpu_info.get("name", "unknown"),
                    "hardware_gpu_mem_gb": gpu_info.get("total_mem_gb", "unknown"),
                    "hardware_gpu_cc": f"{gpu_info.get('cc_major', 0)}.{gpu_info.get('cc_minor', 0)}",
                })
            dataset_auto_fraction = _resolve_dataset_auto_fraction(final_cfg.training, gpu_info)
            mlflow.log_params({
                "data_rows": data_summary["n_rows"],
                "data_features": data_summary["feature_dim"],
                "data_numeric_cols": data_summary["n_numeric"],
                "data_stations": data_summary["n_stations"],
                "data_mem_mb": data_summary["approx_mem_mb"],
                "training_dataset_device": final_cfg.training.get("dataset_device"),
                "training_precision_effective": final_cfg.training.get("precision"),
                "training_dataset_auto_mem_fraction": dataset_auto_fraction,
                "training_fast_indexing": fast_indexing,
            })
    except Exception:
        pass
    unique_dates = sorted(df_full["Data e Hora"].unique())

    # Divisão Cronológica Estrita
    train_dates, val_dates, test_dates = processing.resolve_holdout_split_dates(
        unique_dates,
        split_cfg=final_cfg.training,
        default_val_ratio=float(final_cfg.training.get("val_ratio", 0.15)),
        default_test_ratio=float(final_cfg.training.get("test_ratio", 0.15)),
    )
    embargo_size = max(0, int(final_cfg.training.get("embargo_size", 0) or 0))
    if embargo_size > 0:
        if len(val_dates) <= embargo_size or len(test_dates) <= embargo_size:
            raise ValueError("Embargo muito grande para os splits de validacao/teste.")
        val_dates = val_dates[embargo_size:]
        test_dates = test_dates[embargo_size:]
    if processing.leakage_checks_enabled(final_cfg.training.get("leakage_checks", None)):
        processing.validate_temporal_split(
            train_dates,
            val_dates,
            test_dates=test_dates,
            embargo_hours=embargo_size
        )

    df_train = df_full[df_full["Data e Hora"].isin(train_dates)]
    df_val = df_full[df_full["Data e Hora"].isin(val_dates)]
    df_test = df_full[df_full["Data e Hora"].isin(test_dates)]

    # Stats calculados APENAS no treino final
    station_stats = processing.compute_station_stats(
        df_train,
        numeric_cols,
        ignore_imputed_values=bool(
            final_cfg.get("normalization", {}).get("ignore_imputed_values", False)
        ),
    )

    # Configuração do Modelo
    model_class, dataset_class = MODEL_CLASSES[final_cfg.model.name]

    num_numeric = len(numeric_cols)
    num_stations = df_full["Estacao"].nunique()
    include_station_features = final_cfg.model.get("include_station_features", True)
    feature_dim = num_numeric + (num_stations if include_station_features else 0)

    log_attention, log_every = _resolve_attention_logging(final_cfg.training, final_cfg.model, mode="final")
    log_test_artifacts = _resolve_log_test_artifacts(
        final_cfg.training, data_summary, final_cfg.experiment.out_seq_len
    )

    decoder_exog_indices = _resolve_decoder_exog_indices_for_cfg(final_cfg, numeric_cols, num_stations)
    decoder_exog_dim = len(decoder_exog_indices)
    aux_target_indices, aux_target_names = _resolve_multi_target_aux_indices_for_cfg(final_cfg, numeric_cols)
    dataset_return_full_target = bool(final_cfg.model.get("return_full_target", False)) or bool(aux_target_indices)
    dataset_full_target_indices = (
        aux_target_indices if aux_target_indices else final_cfg.model.get("full_target_indices", None)
    )
    model_hparams = {
        "input_dim": feature_dim,
        "encoder_input_dim": feature_dim,
        "decoder_input_dim": 1 + decoder_exog_dim,
        "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": decoder_exog_dim,
        "out_seq_len": final_cfg.experiment.out_seq_len,
        "target_idx_in_numeric": numeric_cols.index(final_cfg.data_source.target_col),
        "num_station_features": num_stations if include_station_features else 0,
        "aux_target_dim": len(aux_target_indices),
        "aux_target_indices_in_numeric": aux_target_indices,
        "aux_target_names": aux_target_names,
        "log_target": final_cfg.get("log_target", False),  # Explicitly pass log_target
        **final_cfg.model,
        "scheduler": final_cfg.training.scheduler,
        "log_train_metrics": final_cfg.training.get("log_train_metrics", True),
        "log_attention": log_attention,
        "log_attention_every_n_epochs": log_every,
        "log_test_artifacts": log_test_artifacts,
        "selection_metric_cfg": OmegaConf.to_container(
            final_cfg.get("selection_metric", {}),
            resolve=True,
        ) or {},
        "ignore_imputed_target_for_loss": bool(final_cfg.get("ignore_imputed_target_for_loss", True)),
        "ignore_imputed_target_for_metrics": bool(final_cfg.get("ignore_imputed_target_for_metrics", True)),
    }

    model = model_class(**model_hparams)
    local_run_dir = _resolve_local_run_dir(final_cfg.mlflow.experiment_name, parent_run_id)
    checkpoint_dir = _resolve_checkpoint_dir(final_cfg.mlflow.experiment_name, parent_run_id)

    # Callbacks
    monitor_metric_final, monitor_mode_final = _resolve_monitor_config(
        final_cfg.training,
        metric_key="monitor_metric_final",
        mode_key="monitor_mode_final",
    )
    callbacks = [
        ModelCheckpoint(
            monitor=monitor_metric_final,
            save_top_k=1,
            filename="best_model",
            mode=monitor_mode_final,
            dirpath=str(checkpoint_dir),
        ),
        EarlyStopping(
            monitor=monitor_metric_final,
            patience=final_cfg.training.patience_final,
            mode=monitor_mode_final,
        ),
        TeacherForcingRatioLogger(),
    ]
    if final_cfg.training.get("log_learning_curves", True):
        callbacks.append(LearningCurveCallback())
    if final_cfg.training.get("enable_rich_progress", False):
        callbacks.append(RichProgressBar())
    if final_cfg.training.get("enable_lr_monitor", False):
        callbacks.append(LearningRateMonitor(logging_interval='epoch'))

    mlf_logger = MLFlowLogger(
        experiment_name=final_cfg.mlflow.experiment_name,
        run_id=parent_run_id,
        tracking_uri=mlflow.get_tracking_uri(),
    )

    deterministic = final_cfg.training.get("deterministic", False)
    accelerator, devices, precision = _resolve_trainer_runtime(final_cfg.training, gpu_info)
    trainer = pl.Trainer(
        max_epochs=final_cfg.training.max_epochs_final,
        logger=mlf_logger,
        callbacks=callbacks,
        default_root_dir=str(local_run_dir),
        accelerator=accelerator,
        devices=devices,
        precision=precision,
        gradient_clip_val=final_cfg.training.get("gradient_clip_val", 1.0),
        deterministic=deterministic,
        accumulate_grad_batches=final_cfg.training.accumulate_grad_batches,
        # Benchmark ajuda a encontrar o melhor algoritmo de convolução/RNN para o hardware
        benchmark=not deterministic
    )

    # DataLoaders
    decoder_exog_exclude = final_cfg.model.get("decoder_exog_exclude_prefixes", [])
    decoder_exog_allow_prefixes = final_cfg.model.get("decoder_exog_allowlist_prefixes", None)
    decoder_exog_allow_exact = final_cfg.model.get("decoder_exog_allowlist_exact", None)
    decoder_exog_mode = final_cfg.model.get("decoder_exog_mode", "default")
    return_future_inputs = bool(final_cfg.model.get("use_known_future_inputs", False))
    known_future_mode = final_cfg.model.get("known_future_mode", final_cfg.get("known_future_mode", "strict_causal"))
    known_future_allow_prefixes = final_cfg.model.get("known_future_allowlist_prefixes", None)
    known_future_allow_exact = final_cfg.model.get("known_future_allowlist_exact", None)
    known_future_exclude_prefixes = final_cfg.model.get("known_future_exclude_prefixes", None)
    dataset_freq = final_cfg.get("dataset", {}).get("freq", "h")
    ds_train = dataset_class(
        df_train,
        final_cfg.experiment.in_seq_len,
        final_cfg.experiment.out_seq_len,
        final_cfg.data_source.target_col,
        station_stats,
        freq=dataset_freq,
        device=final_cfg.training.get("dataset_device", "cpu"),
        fast_indexing=fast_indexing,
        return_station=False,
        decoder_exog_exclude_prefixes=decoder_exog_exclude,
        decoder_exog_allowlist_prefixes=decoder_exog_allow_prefixes,
        decoder_exog_allowlist_exact=decoder_exog_allow_exact,
        decoder_exog_mode=decoder_exog_mode,
        include_station_features=include_station_features,
        return_full_target=dataset_return_full_target,
        full_target_indices=dataset_full_target_indices,
        return_time_features=final_cfg.get("dataset", {}).get("return_time_features", False),
        return_future_inputs=return_future_inputs,
        known_future_mode=known_future_mode,
        known_future_allowlist_prefixes=known_future_allow_prefixes,
        known_future_allowlist_exact=known_future_allow_exact,
        known_future_exclude_prefixes=known_future_exclude_prefixes,
        window_stride=final_cfg.get("dataset", {}).get("train_window_stride", 1),
        return_encoder_target_observed_mask=bool(final_cfg.model.get("residual_baseline_use_observed_mask", False)),
    )
    ds_val = dataset_class(
        df_val,
        final_cfg.experiment.in_seq_len,
        final_cfg.experiment.out_seq_len,
        final_cfg.data_source.target_col,
        station_stats,
        freq=dataset_freq,
        return_dates=True,
        device=final_cfg.training.get("dataset_device", "cpu"),
        fast_indexing=fast_indexing,
        return_station=True,
        decoder_exog_exclude_prefixes=decoder_exog_exclude,
        decoder_exog_allowlist_prefixes=decoder_exog_allow_prefixes,
        decoder_exog_allowlist_exact=decoder_exog_allow_exact,
        decoder_exog_mode=decoder_exog_mode,
        include_station_features=include_station_features,
        return_full_target=dataset_return_full_target,
        full_target_indices=dataset_full_target_indices,
        return_time_features=final_cfg.get("dataset", {}).get("return_time_features", False),
        return_future_inputs=return_future_inputs,
        known_future_mode=known_future_mode,
        known_future_allowlist_prefixes=known_future_allow_prefixes,
        known_future_allowlist_exact=known_future_allow_exact,
        known_future_exclude_prefixes=known_future_exclude_prefixes,
        window_stride=final_cfg.get("dataset", {}).get("eval_window_stride", 1),
        return_encoder_target_observed_mask=bool(final_cfg.model.get("residual_baseline_use_observed_mask", False)),
    )
    ds_test = dataset_class(
        df_test,
        final_cfg.experiment.in_seq_len,
        final_cfg.experiment.out_seq_len,
        final_cfg.data_source.target_col,
        station_stats,
        freq=dataset_freq,
        return_dates=True,
        device=final_cfg.training.get("dataset_device", "cpu"),
        fast_indexing=fast_indexing,
        return_station=True,
        decoder_exog_exclude_prefixes=decoder_exog_exclude,
        decoder_exog_allowlist_prefixes=decoder_exog_allow_prefixes,
        decoder_exog_allowlist_exact=decoder_exog_allow_exact,
        decoder_exog_mode=decoder_exog_mode,
        include_station_features=include_station_features,
        return_full_target=dataset_return_full_target,
        full_target_indices=dataset_full_target_indices,
        return_time_features=final_cfg.get("dataset", {}).get("return_time_features", False),
        return_future_inputs=return_future_inputs,
        known_future_mode=known_future_mode,
        known_future_allowlist_prefixes=known_future_allow_prefixes,
        known_future_allowlist_exact=known_future_allow_exact,
        known_future_exclude_prefixes=known_future_exclude_prefixes,
        window_stride=final_cfg.get("dataset", {}).get("eval_window_stride", 1),
        return_encoder_target_observed_mask=bool(final_cfg.model.get("residual_baseline_use_observed_mask", False)),
    )

    # Otimização de Workers para Dataset em Memória
    optimal_workers = _resolve_num_workers(final_cfg.training, len(ds_train))
    pin_memory = _resolve_pin_memory(final_cfg.training)
    worker_kwargs = {}
    if optimal_workers > 0:
        worker_kwargs["persistent_workers"] = True
        worker_kwargs["prefetch_factor"] = _resolve_prefetch_factor(final_cfg.training)

    collate_fn = datasets.fast_collate_fn
    if getattr(ds_train, "fast_indexing", False):
        collate_fn = datasets.make_fast_collate_fn(ds_train)
    train_sampler = _build_train_sampler(final_cfg.training, ds_train)

    dl_train = DataLoader(
        ds_train, 
        batch_size=final_cfg.training.batch_size_train, 
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=optimal_workers, 
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        **worker_kwargs,
    )
    dl_val = DataLoader(
        ds_val, 
        batch_size=final_cfg.training.batch_size_val, 
        shuffle=False,
        num_workers=optimal_workers, 
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        **worker_kwargs,
    )
    dl_test = DataLoader(
        ds_test,
        batch_size=final_cfg.training.batch_size_test,
        num_workers=optimal_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        **worker_kwargs,
    )

    # Fit & Test
    trainer.fit(model, train_dataloaders=dl_train, val_dataloaders=dl_val)

    # Exporta métricas e artefatos do split de validação usando o melhor checkpoint.
    # O teste final permanece separado para preservar a leitura experimental.
    if hasattr(model, "set_evaluation_context"):
        model.set_evaluation_context(metric_prefix="val", artifact_context="validation")
    trainer.test(model, dataloaders=dl_val, ckpt_path="best", weights_only=False)

    if hasattr(model, "set_evaluation_context"):
        model.set_evaluation_context(metric_prefix="test", artifact_context="test")

    # Avalia no melhor checkpoint no conjunto de teste final
    test_metrics = trainer.test(model, dataloaders=dl_test, ckpt_path="best", weights_only=False)[0]

    # Salva modelo final no MLflow
    if trainer.checkpoint_callback.best_model_path:
        best_model = model_class.load_from_checkpoint(
            trainer.checkpoint_callback.best_model_path,
            weights_only=False,
        )

        # Log do modelo PyTorch no MLflow (importante para reprodutibilidade)
        try:
            # Garante que estamos no contexto do run correto para logar artefatos via MLflow API puro
            active_run = mlflow.active_run()
            if active_run and active_run.info.run_id == parent_run_id:
                # Log da configuração completa como artefato JSON
                _log_config_artifact(final_cfg, parent_run_id)

                # Log dos hiperparâmetros finais usados
                mlflow.log_params({
                    "final_hidden_dim": best_params.get("hidden_dim", best_params.get("hidden_dim_encoder", "N/A")),
                    "final_lr": best_params.get("lr", "N/A"),
                    "final_dropout": best_params.get("dropout", "N/A"),
                    "final_num_layers": best_params.get("num_layers", "N/A"),
                })

                # Log informações de treinamento
                _log_final_training_state(trainer, monitor_metric_final)

                # ---------------------------------------------------------
                # CORREÇÃO: Usar log_model para registro correto no MLflow
                # ---------------------------------------------------------
                print("Salvando modelo completo com mlflow.pytorch.log_model...")
                mlflow.pytorch.log_model(
                    pytorch_model=best_model,
                    artifact_path="model",
                    registered_model_name=final_cfg.run_name_tag  # Opcional: já registra no Registry
                )
                # ---------------------------------------------------------
            else:
                with mlflow.start_run(run_id=parent_run_id):
                    # Log da configuração completa como artefato JSON
                    _log_config_artifact(final_cfg, parent_run_id)

                    # Log dos hiperparâmetros finais usados
                    mlflow.log_params({
                        "final_hidden_dim": best_params.get("hidden_dim", best_params.get("hidden_dim_encoder", "N/A")),
                        "final_lr": best_params.get("lr", "N/A"),
                        "final_dropout": best_params.get("dropout", "N/A"),
                        "final_num_layers": best_params.get("num_layers", "N/A"),
                    })

                    # Log informações de treinamento
                    _log_final_training_state(trainer, monitor_metric_final)

                    # ---------------------------------------------------------
                    # CORREÇÃO: Usar log_model para registro correto no MLflow
                    # ---------------------------------------------------------
                    print("Salvando modelo completo com mlflow.pytorch.log_model...")
                    mlflow.pytorch.log_model(
                        pytorch_model=best_model,
                        artifact_path="model",
                        registered_model_name=final_cfg.run_name_tag  # Opcional: já registra no Registry
                    )
                    # ---------------------------------------------------------

        except Exception as e:
            print(f"AVISO: Falha ao salvar artefatos do modelo no MLflow: {e}")

    return test_metrics
