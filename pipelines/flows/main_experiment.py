import json
import hashlib
import mlflow
import time
from pathlib import Path
from typing import Any, Mapping
from omegaconf import DictConfig, OmegaConf
from prefect import flow, task, get_run_logger
from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.flows.model_training import model_training_flow
from pipelines.flows.baseline_flow import baseline_flow
from pipelines.tasks.data_tasks import create_consolidated_report_task
from pipelines.utils import config_materialization as config_utils
import subprocess
from hydra.errors import MissingConfigException
import os
import sys
import torch  # <--- Adicionado

# Configurações de ambiente para performance
# CUBLAS_WORKSPACE_CONFIG deve ser definido apenas para determinismo estrito.

# Otimização para RTX 30xx+ (Tensor Cores)
# 'medium' perde precisão insignificante para ganho massivo de performance
torch.set_float32_matmul_precision('medium')

os.environ["PYTORCH_ALLOC_CONF"] = "max_split_size_mb:128"

# --- FIX: Resolução Robusta de Caminhos ---
# Tenta pegar do ENV (definido no prefect.yaml), senão calcula relativo
env_root = os.getenv("PROJECT_ROOT")
if env_root:
    BASE_DIR = Path(env_root)
else:
    # Fallback seguro: resolve o arquivo e sobe 2 níveis (pipelines/flows/ -> root)
    BASE_DIR = Path(__file__).resolve().parents[2]

CONFIGS_DIR = BASE_DIR / "configs"

# Garante que o root está no path para imports funcionarem
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))


# ------------------------------------------

# Cache global para baselines - evita retreinar XGBoost para configs de dados idênticas
# Chave: (imputation, feature_set, experiment, period) -> baseline_metrics
_BASELINE_CACHE = {}
BASELINE_CACHE_DIR = BASE_DIR / "data" / "baseline_cache"
BASELINE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
BASELINE_CACHE_REQUIRED_METRICS = (
    "test/input_contract_version",
    "test/overall_mae",
    "test/overall_mape",
    "test/timeline_overall_mape",
)
BASELINE_INPUT_CONTRACT_VERSION = 3


def _baseline_cache_path(key: str) -> Path:
    return BASELINE_CACHE_DIR / f"{key}.json"


def _baseline_cache_is_current(metrics: dict) -> bool:
    if not all(metric in metrics for metric in BASELINE_CACHE_REQUIRED_METRICS):
        return False
    try:
        return float(metrics.get("test/input_contract_version")) == float(BASELINE_INPUT_CONTRACT_VERSION)
    except Exception:
        return False


def _load_baseline_cache_from_disk() -> None:
    for path in BASELINE_CACHE_DIR.glob("*.json"):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if isinstance(data, dict) and _baseline_cache_is_current(data):
                _BASELINE_CACHE[path.stem] = data
        except Exception:
            continue


def _read_baseline_cache(key: str):
    if key in _BASELINE_CACHE:
        cached = _BASELINE_CACHE[key]
        if _baseline_cache_is_current(cached):
            return cached
        _BASELINE_CACHE.pop(key, None)
        return None
    path = _baseline_cache_path(key)
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, dict) and _baseline_cache_is_current(data):
            _BASELINE_CACHE[key] = data
            return data
    except Exception:
        return None
    return None


def _write_baseline_cache(key: str, metrics: dict) -> None:
    if not metrics:
        return
    safe_metrics = {}
    for k, v in metrics.items():
        try:
            safe_metrics[k] = float(v)
        except Exception:
            continue
    _BASELINE_CACHE[key] = safe_metrics
    path = _baseline_cache_path(key)
    try:
        with open(path, "w") as f:
            json.dump(safe_metrics, f, indent=2)
    except Exception:
        pass


_load_baseline_cache_from_disk()


def _cache_disabled_for_cfg(cfg: Any) -> bool:
    if os.environ.get("DISABLE_DATASET_CACHE", "0") == "1":
        return True
    data_source = cfg.get("data_source", {}) if cfg is not None else {}
    if isinstance(data_source, DictConfig):
        return bool(data_source.get("disable_cache", False))
    if isinstance(data_source, dict):
        return bool(data_source.get("disable_cache", False))
    return False


def _baseline_signature(baseline_cfg: dict) -> str:
    if not baseline_cfg:
        baseline_cfg = {}
    signature_keys = [
        "horizons",
        "max_horizons",
        "horizon_stride",
        "multi_strategy",
        "train_window_stride",
        "eval_window_stride",
        "include_historical_target",
        "n_estimators",
        "learning_rate",
        "max_bin",
        "max_depth",
        "subsample",
        "colsample_bytree",
        "early_stopping_rounds",
        "max_cached_hist_node",
    ]
    payload = {k: baseline_cfg.get(k) for k in signature_keys}
    append_known_future_inputs = bool(baseline_cfg.get("append_known_future_inputs", False))
    payload["append_known_future_inputs"] = append_known_future_inputs
    if append_known_future_inputs:
        payload["known_future_mode"] = str(
            baseline_cfg.get("known_future_mode", "strict_causal") or "strict_causal"
        )
    payload = {k: v for k, v in payload.items() if v is not None}
    payload["input_contract_version"] = BASELINE_INPUT_CONTRACT_VERSION
    raw = json.dumps(payload, sort_keys=True)
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:8]
    return f"b{digest}"


def _plain_mapping(value: Any) -> dict:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True) or {}
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _section(cfg: Any, name: str) -> dict:
    if cfg is None:
        return {}
    if isinstance(cfg, DictConfig):
        return _plain_mapping(cfg.get(name, {}))
    if isinstance(cfg, Mapping):
        return _plain_mapping(cfg.get(name, {}))
    getter = getattr(cfg, "get", None)
    if callable(getter):
        return _plain_mapping(getter(name, {}))
    return {}


def _baseline_input_contract_signature(cfg: Any) -> str:
    dataset_cfg = _section(cfg, "dataset")
    model_cfg = _section(cfg, "model")
    baseline_cfg = _section(cfg, "baseline")

    append_known_future_inputs = bool(baseline_cfg.get("append_known_future_inputs", False))
    train_window_stride = baseline_cfg.get("train_window_stride", None)
    if train_window_stride is None:
        train_window_stride = dataset_cfg.get("train_window_stride", 1)
    eval_window_stride = baseline_cfg.get("eval_window_stride", None)
    if eval_window_stride is None:
        eval_window_stride = dataset_cfg.get("eval_window_stride", 1)
    payload = {
        "version": BASELINE_INPUT_CONTRACT_VERSION,
        "train_window_stride": train_window_stride,
        "eval_window_stride": eval_window_stride,
        "include_historical_target": bool(baseline_cfg.get("include_historical_target", True)),
        "include_station_features": bool(model_cfg.get("include_station_features", True)),
        "regular_hourly_windows": True,
        "xgb_multi_strategy": str(baseline_cfg.get("multi_strategy", "multi_output_tree") or "multi_output_tree"),
        "xgb_target_contract": "complete_rows_all_selected_horizons",
        "append_known_future_inputs": append_known_future_inputs,
    }
    if append_known_future_inputs:
        payload.update(
            {
                "known_future_mode": str(
                    baseline_cfg.get("known_future_mode", "strict_causal") or "strict_causal"
                ),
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
            }
        )
    raw = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:8]
    return f"i{digest}"


def _split_signature(training_cfg) -> str:
    if isinstance(training_cfg, DictConfig):
        training_cfg = OmegaConf.to_container(training_cfg, resolve=True) or {}
    if not isinstance(training_cfg, dict):
        training_cfg = {}

    signature_keys = [
        "split_strategy",
        "holdout_strategy",
        "train_years",
        "val_years",
        "test_years",
        "val_ratio",
        "test_ratio",
        "embargo_size",
    ]
    payload = {k: training_cfg.get(k) for k in signature_keys}
    payload = {k: v for k, v in payload.items() if v is not None}
    if not payload:
        return "s0"
    raw = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:8]
    return f"s{digest}"


def _get_data_config_key(cfg) -> str:
    """Gera chave única baseada na configuração de dados (não inclui modelo DL)."""
    log_tag = "log" if cfg.get("log_target", False) else "raw"
    baseline_cfg = cfg.get("baseline", {})
    if isinstance(baseline_cfg, DictConfig):
        baseline_cfg = OmegaConf.to_container(baseline_cfg, resolve=True) or {}
    baseline_sig = _baseline_signature(baseline_cfg)
    input_sig = _baseline_input_contract_signature(cfg)
    split_sig = _split_signature(cfg.get("training", {}))
    return (
        f"{cfg.imputation.name}_{cfg.feature_set.name}_"
        f"{cfg.experiment.name}_{cfg.period.name}_{log_tag}_{split_sig}_{baseline_sig}_{input_sig}"
    )


def _get_data_config_key_from_dict(cfg_dict: dict) -> str:
    log_tag = "log" if cfg_dict.get("log_target", False) else "raw"
    baseline_cfg = cfg_dict.get("baseline", {}) or {}
    baseline_sig = _baseline_signature(baseline_cfg)
    input_sig = _baseline_input_contract_signature(cfg_dict)
    split_sig = _split_signature(cfg_dict.get("training", {}))
    return (
        f"{cfg_dict['imputation']['name']}_"
        f"{cfg_dict['feature_set']['name']}_"
        f"{cfg_dict['experiment']['name']}_"
        f"{cfg_dict['period']['name']}_"
        f"{log_tag}_{split_sig}_{baseline_sig}_{input_sig}"
    )


def _flatten_dict(d, parent_key='', sep='.'):
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def _is_ablation_config(config_name: str) -> bool:
    return config_utils.is_ablation_config(config_name)


def _apply_ablation_guardrails(cfg: DictConfig) -> DictConfig:
    return config_utils.apply_ablation_guardrails(cfg)


def set_or_create_mlflow_experiment(experiment_name: str):
    try:
        mlflow.set_experiment(experiment_name)
    except Exception:
        try:
            mlflow.create_experiment(experiment_name)
            mlflow.set_experiment(experiment_name)
        except Exception as e:
            print(f"Warning: Could not create/set experiment {experiment_name}: {e}")


def _prepare_reused_campaign_datasets(materialized_configs: list[DictConfig], logger) -> dict[str, str]:
    unique_configs: dict[str, DictConfig] = {}
    for cfg in materialized_configs:
        key = config_utils.data_preparation_contract_key(cfg)
        unique_configs.setdefault(key, cfg)

    logger.info(
        f"📁 Preparando datasets compartilhados: {len(unique_configs)} contrato(s) de dados únicos."
    )
    dataset_paths: dict[str, str] = {}
    for key, cfg in unique_configs.items():
        started = time.perf_counter()
        logger.info(
            "   🧱 Preparando dataset compartilhado "
            f"{key}: {cfg.imputation.name}/{cfg.feature_set.name}/{cfg.experiment.name}/{cfg.period.name}"
        )
        dataset_paths[key] = data_preparation_flow(cfg_full=cfg)
        logger.info(
            f"   ✓ Dataset compartilhado pronto em {time.perf_counter() - started:.1f}s: "
            f"{dataset_paths[key]}"
        )
    return dataset_paths


@task(name="Experiment Run", task_run_name="run-{cfg_full_dict[run_name_tag]}", log_prints=True, retries=0)
def run_single_experiment_task(cfg_full_dict: dict):
    """
    Task principal que executa um experimento completo:
    1. Preparação de dados
    2. Treinamento do modelo DL com HPO
    3. Baseline XGBoost
    """
    logger = get_run_logger()
    experiment_started = time.perf_counter()

    # Reconstruindo Config object
    cfg_full = OmegaConf.create(cfg_full_dict)
    OmegaConf.set_struct(cfg_full, False)
    config_utils.validate_concrete_config(cfg_full)
    precomputed_dataset_path = config_utils.validate_precomputed_dataset_contract(cfg_full)
    dataset_contract_key = config_utils.data_preparation_contract_key(cfg_full)

    # Recupera tag única já definida no flow
    run_name_tag = cfg_full.run_name_tag

    # Log estruturado do início do experimento
    logger.info("=" * 70)
    logger.info("🔬 INÍCIO DO EXPERIMENTO")
    logger.info("=" * 70)
    logger.info(f"📋 Identificador: {run_name_tag}")
    logger.info("")
    logger.info("📊 CONFIGURAÇÃO DO EXPERIMENTO:")
    logger.info("-" * 40)
    logger.info(f"   🧠 Modelo:       {cfg_full.model.name}")
    logger.info(f"   📈 Imputação:    {cfg_full.imputation.name}")
    logger.info(f"   📦 Features:     {cfg_full.feature_set.name}")
    logger.info(f"   ⏱️  Janela:       in={cfg_full.experiment.in_seq_len}h → out={cfg_full.experiment.out_seq_len}h")
    logger.info(f"   📅 Período:      {cfg_full.period.name}")
    logger.info(f"   🎲 Seed:         {cfg_full.seed}")
    logger.info("")
    logger.info("🔧 PARÂMETROS DE TREINAMENTO:")
    logger.info("-" * 40)
    logger.info(f"   - Trials Optuna:     {cfg_full.optimization.n_trials}")
    logger.info(f"   - Épocas/Trial:      {cfg_full.optimization.max_epochs}")
    logger.info(f"   - Épocas Final:      {cfg_full.training.max_epochs_final}")
    logger.info(f"   - Batch Train:       {cfg_full.training.batch_size_train}")
    logger.info(f"   - CV Splits:         {cfg_full.training.n_splits_validation}")
    logger.info("=" * 70)

    # Setup MLflow
    set_or_create_mlflow_experiment(cfg_full.mlflow.experiment_name)

    with mlflow.start_run(run_name=run_name_tag) as parent_run:
        parent_run_id = parent_run.info.run_id
        logger.info(f"📍 MLflow Run ID: {parent_run_id}")

        # Log Git Commit (Rastreabilidade de TCC)
        try:
            git_commit = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).strip().decode('utf-8')
            mlflow.set_tag("git_commit", git_commit)
            logger.info(f"📝 Git Commit: {git_commit}")
        except:
            mlflow.set_tag("git_commit", "unknown")

        # Tags adicionais para facilitar buscas
        for tag_key, tag_value in config_utils.config_contract_tags(cfg_full).items():
            mlflow.set_tag(tag_key, tag_value)
        mlflow.set_tag("model_type", cfg_full.model.name)
        mlflow.set_tag("imputation_method", cfg_full.imputation.name)
        mlflow.set_tag("feature_set", cfg_full.feature_set.name)
        mlflow.set_tag("experiment_window", f"in{cfg_full.experiment.in_seq_len}_out{cfg_full.experiment.out_seq_len}")
        mlflow.set_tag("period", cfg_full.period.name)
        mlflow.set_tag("log_target", str(cfg_full.get("log_target", False)))
        if "residual_learning" in cfg_full.model:
            mlflow.set_tag("residual_learning", str(cfg_full.model.get("residual_learning")))
        loss_cfg = cfg_full.model.get("loss_config", {}) if cfg_full.model else {}
        if isinstance(loss_cfg, dict):
            mlflow.set_tag("loss_type", str(loss_cfg.get("type", "default")))
        mlflow.set_tag("run_name_tag", run_name_tag)

        # Log Parameters (Flattened para facilitar busca no UI)
        params_to_log = {
            "model": OmegaConf.to_container(cfg_full.model, resolve=True),
            "imputation": OmegaConf.to_container(cfg_full.imputation, resolve=True),
            "experiment": OmegaConf.to_container(cfg_full.experiment, resolve=True),
            "period": OmegaConf.to_container(cfg_full.period, resolve=True),
            "feature_set": OmegaConf.to_container(cfg_full.feature_set, resolve=True),
            "log_target": cfg_full.get("log_target", False),
        }
        mlflow.log_params(_flatten_dict(params_to_log))
        mlflow.log_param("dataset_contract_key", dataset_contract_key)
        mlflow.log_param("dataset_precomputed", bool(precomputed_dataset_path))

        # --- FASE 1: PREPARAÇÃO DE DADOS ---
        logger.info("")
        logger.info("📁 FASE 1: Preparação de Dados")
        logger.info("-" * 40)
        data_prep_started = time.perf_counter()
        if precomputed_dataset_path:
            dataset_path = precomputed_dataset_path
            data_preparation_seconds = 0.0
            logger.info(f"   ♻️  Dataset precomputado validado: {dataset_path}")
        else:
            dataset_path = data_preparation_flow(cfg_full=cfg_full)
            data_preparation_seconds = time.perf_counter() - data_prep_started
            logger.info(f"   ✅ Dataset pronto: {dataset_path}")
        mlflow.log_param("dataset_path", dataset_path)
        mlflow.log_metric("runtime/data_preparation_seconds", data_preparation_seconds)

        # --- FASE 2: MODELO DEEP LEARNING ---
        logger.info("")
        logger.info("🧠 FASE 2: Treinamento Deep Learning")
        logger.info("-" * 40)
        model_training_started = time.perf_counter()
        model_metrics = model_training_flow(
            dataset_path=dataset_path,
            cfg_full=cfg_full,
            parent_run_id=parent_run_id
        )
        model_training_seconds = time.perf_counter() - model_training_started
        mlflow.log_metric("runtime/model_training_seconds", model_training_seconds)

        # --- FASE 3: BASELINE XGBOOST (com cache) ---
        logger.info("")
        logger.info("🌲 FASE 3: Baseline XGBoost")
        logger.info("-" * 40)
        baseline_started = time.perf_counter()

        baseline_cfg = cfg_full.get("baseline", {})
        baseline_enabled = baseline_cfg.get("enabled", True) if baseline_cfg else True
        baseline_mode = baseline_cfg.get("mode", "per_experiment") if baseline_cfg else "per_experiment"
        baseline_metrics = None

        if not baseline_enabled:
            logger.info("   ⏭️  Baseline desativado via config.")
        elif baseline_mode != "per_experiment":
            logger.info(f"   ⏭️  Baseline adiado (mode={baseline_mode}).")
        else:
            # Gera chave única para config de dados (não inclui modelo DL)
            data_config_key = _get_data_config_key(cfg_full)
            baseline_cache_disabled = _cache_disabled_for_cfg(cfg_full)
            baseline_metrics = None if baseline_cache_disabled else _read_baseline_cache(data_config_key)
            if baseline_cache_disabled:
                logger.info(f"   ⚠️  Cache de baseline desativado; treinando novo baseline para: {data_config_key}")
            if baseline_metrics:
                logger.info(f"   ♻️  Reutilizando baseline cacheado: {data_config_key}")
                logger.info(f"   📊 MAE do cache: {baseline_metrics.get('test/overall_mae', 'N/A'):.4f}" if baseline_metrics.get('test/overall_mae') else "")
            else:
                # Treina novo baseline e adiciona ao cache
                if not baseline_cache_disabled:
                    logger.info(f"   🆕 Treinando novo baseline para: {data_config_key}")
                baseline_metrics = baseline_flow(
                    dataset_path=dataset_path,
                    cfg_full=cfg_full,
                    parent_run_id=parent_run_id
                )
                if baseline_metrics and not baseline_cache_disabled:
                    _write_baseline_cache(data_config_key, baseline_metrics)
                    logger.info(f"   💾 Baseline salvo no cache")
        baseline_seconds = time.perf_counter() - baseline_started
        mlflow.log_metric("runtime/baseline_seconds", baseline_seconds)
        mlflow.log_metric("runtime/experiment_total_seconds", time.perf_counter() - experiment_started)

        # Logging Metrics no MLflow
        if model_metrics:
            mlflow.log_metrics(model_metrics)

        if baseline_metrics:
            # Prefixo para diferenciar do DL
            metrics_to_log = {f"baseline_{k.replace('test/', '')}": v for k, v in baseline_metrics.items()}
            mlflow.log_metrics(metrics_to_log)

        # --- RESUMO FINAL ---
        logger.info("")
        logger.info("=" * 70)
        logger.info("✅ EXPERIMENTO CONCLUÍDO")
        logger.info("=" * 70)
        logger.info(f"📋 Run: {run_name_tag}")
        logger.info("")
        if model_metrics:
            logger.info("📈 MÉTRICAS DO MODELO DL:")
            logger.info(f"   - MAE:  {model_metrics.get('test/overall_mae', 'N/A'):.4f}" if model_metrics.get('test/overall_mae') else "   - MAE: N/A")
            logger.info(f"   - RMSE: {model_metrics.get('test/overall_rmse', 'N/A'):.4f}" if model_metrics.get('test/overall_rmse') else "   - RMSE: N/A")
            logger.info(f"   - MAPE: {model_metrics.get('test/overall_mape', 'N/A'):.2f}%" if model_metrics.get('test/overall_mape') else "   - MAPE: N/A")
            logger.info(f"   - R²:   {model_metrics.get('test/overall_r2', 'N/A'):.4f}" if model_metrics.get('test/overall_r2') else "   - R²: N/A")

        if baseline_metrics:
            logger.info("")
            logger.info("🌲 MÉTRICAS DO BASELINE XGBOOST:")
            logger.info(f"   - MAE:  {baseline_metrics.get('test/overall_mae', 'N/A'):.4f}" if baseline_metrics.get('test/overall_mae') else "   - MAE: N/A")
            logger.info(f"   - RMSE: {baseline_metrics.get('test/overall_rmse', 'N/A'):.4f}" if baseline_metrics.get('test/overall_rmse') else "   - RMSE: N/A")
            logger.info(f"   - MAPE: {baseline_metrics.get('test/overall_mape', 'N/A'):.2f}%" if baseline_metrics.get('test/overall_mape') else "   - MAPE: N/A")

        # Comparação
        if model_metrics and baseline_metrics:
            dl_mae = model_metrics.get('test/overall_mae', float('inf'))
            xgb_mae = baseline_metrics.get('test/overall_mae', float('inf'))
            if dl_mae < xgb_mae:
                improvement = ((xgb_mae - dl_mae) / xgb_mae) * 100
                logger.info("")
                logger.info(f"🏆 Modelo DL superou XGBoost por {improvement:.1f}% em MAE!")
            else:
                logger.info("")
                logger.info(f"⚠️ XGBoost teve melhor desempenho nesta configuração")

        logger.info("=" * 70)


def _run_campaign_baselines(configs_to_run: list, dataset_paths_by_key: dict[str, str] | None = None) -> None:
    logger = get_run_logger()
    unique_configs = {}
    for cfg_dict in configs_to_run:
        key = _get_data_config_key_from_dict(cfg_dict)
        if key not in unique_configs:
            unique_configs[key] = cfg_dict

    logger.info(f"🌲 Baselines em modo campaign_end: {len(unique_configs)} configurações únicas.")
    for key, cfg_dict in unique_configs.items():
        cfg_full = OmegaConf.create(cfg_dict)
        OmegaConf.set_struct(cfg_full, False)
        config_utils.validate_concrete_config(cfg_full)
        run_name_tag = f"baseline_{key}"
        OmegaConf.update(cfg_full, "run_name_tag", run_name_tag)
        OmegaConf.set_struct(cfg_full, True)

        baseline_cache_disabled = _cache_disabled_for_cfg(cfg_full)
        cached_metrics = None if baseline_cache_disabled else _read_baseline_cache(key)
        if baseline_cache_disabled:
            logger.info(f"   ⚠️  Cache de baseline desativado; treinando novo baseline para: {key}")
        elif cached_metrics:
            logger.info(f"   ♻️  Baseline cacheado detectado: {key} (sem re-treino)")
        else:
            logger.info(f"   🆕 Treinando baseline para: {key}")

        set_or_create_mlflow_experiment(cfg_full.mlflow.experiment_name)
        with mlflow.start_run(run_name=run_name_tag) as parent_run:
            parent_run_id = parent_run.info.run_id
            try:
                git_commit = subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"]
                ).strip().decode("utf-8")
                mlflow.set_tag("git_commit", git_commit)
            except Exception:
                mlflow.set_tag("git_commit", "unknown")
            for tag_key, tag_value in config_utils.config_contract_tags(cfg_full).items():
                mlflow.set_tag(tag_key, tag_value)
            mlflow.set_tag("model_type", "xgboost_baseline")
            mlflow.set_tag("baseline_mode", "campaign_end")
            mlflow.set_tag("data_config_key", key)
            mlflow.set_tag("run_name_tag", run_name_tag)
            dataset_contract_key = config_utils.data_preparation_contract_key(cfg_full)
            mlflow.log_param("dataset_contract_key", dataset_contract_key)

            if cached_metrics:
                metrics_to_log = {f"baseline_{k.replace('test/', '')}": v for k, v in cached_metrics.items()}
                mlflow.log_metrics(metrics_to_log)
                continue

            data_prep_started = time.perf_counter()
            if dataset_paths_by_key and dataset_contract_key in dataset_paths_by_key:
                dataset_path = dataset_paths_by_key[dataset_contract_key]
                data_preparation_seconds = 0.0
                logger.info(f"   ♻️  Reutilizando dataset compartilhado para baseline: {dataset_path}")
            else:
                dataset_path = data_preparation_flow(cfg_full=cfg_full)
                data_preparation_seconds = time.perf_counter() - data_prep_started
            mlflow.log_param("dataset_path", dataset_path)
            mlflow.log_param("dataset_precomputed", data_preparation_seconds == 0.0)
            mlflow.log_metric("runtime/data_preparation_seconds", data_preparation_seconds)
            baseline_started = time.perf_counter()
            baseline_metrics = baseline_flow(
                dataset_path=dataset_path,
                cfg_full=cfg_full,
                parent_run_id=parent_run_id
            )
            mlflow.log_metric("runtime/baseline_seconds", time.perf_counter() - baseline_started)
            if baseline_metrics:
                metrics_to_log = {f"baseline_{k.replace('test/', '')}": v for k, v in baseline_metrics.items()}
                mlflow.log_metrics(metrics_to_log)
                if not baseline_cache_disabled:
                    _write_baseline_cache(key, baseline_metrics)


@flow(name="Generate Final Report Flow", log_prints=True)
def generate_final_report_flow(
    experiment_name: str,
    filter_tags: Mapping[str, Any] | None = None,
    selection_metric: str = "test/overall_mae",
    selection_mode: str = "min",
) -> str:
    logger = get_run_logger()
    logger.info("Gerando relatório final de TCC...")
    # Tarefa que gera markdown e consolida resultados
    markdown_content = create_consolidated_report_task(
        experiment_name,
        filter_tags=_normalize_report_filter_tags(filter_tags),
        selection_metric=selection_metric,
        selection_mode=selection_mode,
    )
    return markdown_content


def _resolve_config_name(config_name: str) -> str:
    """Resolve o nome da config, permitindo passar caminho parcial ou completo."""
    # Se for caminho absoluto ou relativo exato
    if (CONFIGS_DIR / f"{config_name}.yaml").exists():
        return config_name

    # Se for apenas o nome do arquivo, busca recursivamente
    matches = list(CONFIGS_DIR.rglob(f"{config_name}.yaml"))
    if matches:
        # Retorna relativo ao CONFIGS_DIR (ex: 'ablation_new/step1_delta_impact')
        return matches[0].relative_to(CONFIGS_DIR).with_suffix("").as_posix()

    raise MissingConfigException(f"Config '{config_name}' não encontrado em {CONFIGS_DIR}")


def _get_pipeline_list(pipeline_cfg, key_new, key_old, base_cfg_obj):
    """Helper para extrair lista de configurações para Ablation Study."""
    return config_utils.get_pipeline_list(pipeline_cfg, key_new, key_old, base_cfg_obj)


def _normalize_variant_list(value):
    return config_utils.normalize_variant_list(value)


def _coerce_bool(value):
    return config_utils.coerce_bool(value)


def _resolve_loss_type(loss_variant):
    return config_utils.resolve_loss_type(loss_variant)


def _normalize_config_overrides(config_overrides: list[str] | tuple[str, ...] | None) -> list[str]:
    if config_overrides is None:
        return []
    if isinstance(config_overrides, (list, tuple)):
        return [str(value) for value in config_overrides if value is not None and str(value).strip()]
    value = str(config_overrides).strip()
    return [value] if value else []


def _normalize_report_filter_tags(filter_tags: Mapping[str, Any] | None) -> dict[str, str]:
    if not filter_tags:
        return {}
    return {
        str(key): str(value)
        for key, value in filter_tags.items()
        if key is not None and value is not None
    }


@flow(name="Main TCC Experiment Flow", flow_run_name="{config_name}", log_prints=True)
def main_experiment_flow(
    config_name: str = "config",
    config_overrides: list[str] | tuple[str, ...] | None = None,
    report_filter_tags: Mapping[str, Any] | None = None,
    report_selection_metric: str = "test/overall_mae",
    report_selection_mode: str = "min",
):
    logger = get_run_logger()

    try:
        resolved_config_name = _resolve_config_name(config_name)
        logger.info(f"Carregando configuração: '{resolved_config_name}' a partir de {CONFIGS_DIR}")
        compose_overrides = _normalize_config_overrides(config_overrides)
        report_filter_tags_norm = _normalize_report_filter_tags(report_filter_tags)
        if compose_overrides:
            logger.info(f"Aplicando {len(compose_overrides)} overrides Hydra ao flow principal.")

        raw_cfg = config_utils.load_hydra_config(
            resolved_config_name,
            config_dir=CONFIGS_DIR,
            overrides=compose_overrides,
        )

    except Exception as e:
        logger.error(f"Erro crítico ao carregar Hydra: {e}")
        # Fail fast: se não carregar config, aborta tudo
        raise e

    base_cfg = raw_cfg
    if _is_ablation_config(resolved_config_name):
        base_cfg = _apply_ablation_guardrails(base_cfg)
        logger.info("🛡️ Guardrail de ablation aplicado: exclude_covid_period=false")

    # Lógica de Ablation / Grid Search
    if "pipeline" in base_cfg and base_cfg.pipeline:
        logger.info("📦 MODO CAMPANHA/ABLATION DETECTADO")
        pipeline_cfg = base_cfg.pipeline

        materialized_configs = config_utils.expand_campaign_configs(
            base_cfg,
            config_dir=CONFIGS_DIR,
            source_config_name=resolved_config_name,
        )
        logger.info(f"Preparando {len(materialized_configs)} configurações de experimento materializadas...")
        reuse_prepared_datasets = bool(pipeline_cfg.get("reuse_prepared_datasets", True))
        dataset_paths_by_key: dict[str, str] = {}
        if reuse_prepared_datasets:
            dataset_paths_by_key = _prepare_reused_campaign_datasets(materialized_configs, logger)
            materialized_configs = [
                config_utils.attach_precomputed_dataset(
                    run_cfg,
                    dataset_paths_by_key[config_utils.data_preparation_contract_key(run_cfg)],
                )
                for run_cfg in materialized_configs
            ]
        else:
            logger.info("📁 Reuso de datasets preparados desativado via pipeline.reuse_prepared_datasets=false.")
        configs_to_run = [
            OmegaConf.to_container(run_cfg, resolve=True)
            for run_cfg in materialized_configs
        ]
        logger.info(f"Submetendo {len(configs_to_run)} tarefas ao worker.")
        
        # Verifica se há limitação de concorrência configurada
        concurrency = pipeline_cfg.get("concurrency", None)
        baseline_cfg = base_cfg.get("baseline", {})
        baseline_enabled = baseline_cfg.get("enabled", True) if baseline_cfg else True
        baseline_mode = baseline_cfg.get("mode", "per_experiment") if baseline_cfg else "per_experiment"
        experiment_futures = []
        
        if concurrency == 1:
            logger.info("🔒 Modo Sequencial Ativado (concurrency=1)")
            for cfg in configs_to_run:
                run_single_experiment_task(cfg_full_dict=cfg)
        else:
            # Mapeia a task para execução paralela (controlada pelo worker concurrency)
            experiment_futures = run_single_experiment_task.map(cfg_full_dict=configs_to_run)

        for future in experiment_futures:
            future.result()

        if baseline_enabled and baseline_mode == "campaign_end":
            _run_campaign_baselines(configs_to_run, dataset_paths_by_key=dataset_paths_by_key)

    else:
        logger.info("🎯 MODO EXECUÇÃO ÚNICA")
        base_cfg = config_utils.materialize_single_config(
            base_cfg,
            source_config_name=resolved_config_name,
        )

        cfg_dict = OmegaConf.to_container(base_cfg, resolve=True)
        # Executa o experimento principal (treinamento e teste)
        future = run_single_experiment_task(cfg_full_dict=cfg_dict)
        
        # Aguarda conclusão se for um futuro
        if future is not None and hasattr(future, "result"):
            future.result()

            baseline_cfg = base_cfg.get("baseline", {})
            baseline_enabled = baseline_cfg.get("enabled", True) if baseline_cfg else True
            baseline_mode = baseline_cfg.get("mode", "per_experiment") if baseline_cfg else "per_experiment"
            if baseline_enabled and baseline_mode == "campaign_end":
                _run_campaign_baselines([cfg_dict])

    # Ao final de tudo, gera o relatório
    generate_final_report_flow(
        base_cfg.mlflow.experiment_name,
        filter_tags=report_filter_tags_norm,
        selection_metric=report_selection_metric,
        selection_mode=report_selection_mode,
    )


if __name__ == "__main__":
    # Fallback para execução local direta sem Prefect agent (debug)
    # Tenta pegar config_name dos argumentos (ex: python script.py config_name=smoke_test_config)
    cfg_name = "dry_run_config"
    for arg in sys.argv:
        if arg.startswith("config_name="):
            cfg_name = arg.split("=")[1]
            
    main_experiment_flow(config_name=cfg_name)
