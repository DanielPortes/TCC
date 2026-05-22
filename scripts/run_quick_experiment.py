#!/usr/bin/env python3
"""
Script de teste rápido para iterações de melhoria do modelo.
Roda um único modelo sem o overhead do Prefect.

Uso:
    python scripts/run_quick_experiment.py --config experiment_asymmetric_loss
    python scripts/run_quick_experiment.py --config experiment_asymmetric_loss -d  # Usa params do config
    python scripts/run_quick_experiment.py --config experiment_asymmetric_loss -s  # Skip HPO
"""

import argparse
import hashlib
import json
import os
import sys

# Adiciona o diretório raiz ao path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import mlflow
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from src.training.trainer import run_optuna_study, run_final_model_training
from src.data import processing
from src.data.processing import (
    add_time_features,
    add_lag_features,
    filter_dataframe_by_period,
    prepare_features
)
from src.data.imputation import (
    filter_wide_by_period,
    impute_wide_fit_train_transform_all,
)


def _stable_hash(obj) -> str:
    """Gera hash estável para objetos."""
    serialized = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Direcao do Vento": "Direção do Vento",
        "Precipitacao": "Precipitação",
        "Radiacao Solar": "Radiação Solar",
        "Pressao Atmosferica": "Pressão Atmosférica",
    }
    for src, dst in rename_map.items():
        if src in df.columns and dst not in df.columns:
            df = df.rename(columns={src: dst})
        elif src in df.columns and dst in df.columns:
            df = df.drop(columns=[src])
    return df


def _resolve_raw_file_path(data_root: str, filename: str) -> str:
    if os.path.isabs(filename) and os.path.exists(filename):
        return filename
    candidates = [
        os.path.join(data_root, filename),
        os.path.join(data_root, "raw", filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def _wide_to_station_long(df_wide: pd.DataFrame, stations: list[str] | None = None) -> pd.DataFrame:
    """Converte formato wide para long por estação."""
    df_reset = df_wide.reset_index()
    if "Data e Hora" not in df_reset.columns:
        df_reset = df_reset.rename(columns={'index': 'Data e Hora'})

    df_reset["Data e Hora"] = pd.to_datetime(df_reset["Data e Hora"], format='mixed', errors='coerce')
    value_cols = [col for col in df_reset.columns if col != "Data e Hora"]

    parsed = []
    usable_cols = []
    stations_sorted = sorted(stations or [], key=len, reverse=True)
    for col in value_cols:
        if "_" not in col:
            continue
        variable = None
        station = None
        is_miss = False
        base_col = col
        if col.endswith("__miss"):
            base_col = col[:-6]
            is_miss = True
        if stations_sorted:
            for st in stations_sorted:
                suffix = f"_{st}"
                if base_col.endswith(suffix):
                    variable = base_col[: -len(suffix)]
                    station = st
                    break
        if variable is None or station is None:
            variable, station = base_col.rsplit("_", 1)
        if variable == "Estacao":
            continue
        if not variable:
            continue
        if is_miss:
            variable = f"{variable}__miss"
        usable_cols.append(col)
        parsed.append((variable, station))

    if not parsed:
        raise ValueError("Nenhuma coluna no formato '<variavel>_<estacao>' foi encontrada.")

    multi_cols = pd.MultiIndex.from_tuples(parsed, names=["Variavel", "Estacao"])
    df_values = df_reset[usable_cols].copy()
    df_values.columns = multi_cols
    df_values.index = df_reset["Data e Hora"]

    df_long = (
        df_values
        .stack(level="Estacao", future_stack=True)
        .reset_index()
    )
    df_long = df_long.sort_values(["Data e Hora", "Estacao"]).drop_duplicates(
        subset=["Data e Hora", "Estacao"], keep="last"
    )
    return df_long


def prepare_dataset_simple(cfg: DictConfig) -> str:
    """
    Prepara dataset de forma simplificada (sem Prefect tasks).
    Retorna o caminho do dataset processado.
    """
    # Resolve período efetivo
    cfg_data_source = cfg.data_source
    if cfg.get("period") is not None:
        period_overrides = {}
        for key in ("start_date", "end_date", "exclude_covid_period"):
            if cfg.period.get(key, None) is not None:
                period_overrides[key] = cfg.period.get(key)

        period_ds = cfg.period.get("data_source")
        if period_ds is not None:
            period_ds_dict = OmegaConf.to_container(period_ds, resolve=True) or {}
            if isinstance(period_ds_dict, dict):
                period_overrides.update(period_ds_dict)

        if period_overrides:
            cfg_data_source = OmegaConf.merge(cfg.data_source, OmegaConf.create(period_overrides))

    # Gerar hash para cache
    # IMPORTANTE: log_target afeta o dataset (aplica log1p ao target)
    config_dict = {
        "data_source": OmegaConf.to_container(cfg_data_source, resolve=True),
        "imputation": OmegaConf.to_container(cfg.imputation, resolve=True),
        "feature_set": OmegaConf.to_container(cfg.feature_set, resolve=True),
        "holdout_split": {
            key: OmegaConf.to_container(cfg.training.get(key), resolve=True)
            if hasattr(cfg.training.get(key), "_metadata")
            else cfg.training.get(key)
            for key in ("split_strategy", "train_years", "val_years", "test_years", "val_ratio", "test_ratio")
        },
        "log_target": cfg.get("log_target", False),
    }
    config_hash = _stable_hash(config_dict)[:12]

    # Verificar cache (opcional)
    disable_cache = bool(cfg_data_source.get("disable_cache", False)) or os.environ.get("DISABLE_DATASET_CACHE", "0") == "1"
    if not disable_cache:
        for ext in [".parquet", ".csv"]:
            cached_path = f"data/processed/dataset_{config_hash}{ext}"
            if os.path.exists(cached_path):
                print(f"   ♻️  Cache encontrado: {cached_path}")
                return cached_path
    else:
        print("   ⚠️  Cache desativado para este experimento (reprocessando dataset).")

    # Etapa 1: Consolidar dados brutos
    print("   📥 Consolidando dados brutos...")
    data_root = cfg.data_source.data_root
    raw_files = cfg.data_source.raw_files
    consolidated_path = os.path.join(data_root, cfg.data_source.consolidated_raw_name)

    if os.path.exists(consolidated_path) and cfg.data_source.get("skip_consolidation", False):
        print(f"   ℹ️  Pulando consolidação (arquivo já existe): {consolidated_path}")
        df_wide = pd.read_csv(consolidated_path, parse_dates=["Data e Hora"])
        if "Data e Hora" in df_wide.columns:
            df_wide = df_wide.set_index("Data e Hora")
    else:
        dfs = []
        for station, filename in raw_files.items():
            filepath = _resolve_raw_file_path(data_root, filename)
            if os.path.exists(filepath):
                df_station = pd.read_csv(filepath, parse_dates=["Data e Hora"])
                df_station = _normalize_columns(df_station)
                df_station = df_station.drop_duplicates(subset=["Data e Hora"], keep="last")
                df_station = df_station.set_index("Data e Hora")
                df_station.columns = [f"{col}_{station}" for col in df_station.columns]
                dfs.append(df_station)

        if not dfs:
            raise ValueError("Nenhum arquivo de dados encontrado!")

        df_wide = pd.concat(dfs, axis=1)
        df_wide = df_wide.sort_index()

        # Salvar consolidado
        os.makedirs(data_root, exist_ok=True)
        df_wide.to_csv(consolidated_path)
        print(f"   ✓ Dados consolidados: {consolidated_path}")

    # Etapa 2: Imputação
    print(f"   🔧 Imputação ({cfg.imputation.name})...")
    df_wide = filter_wide_by_period(
        df_wide=df_wide,
        start_date=cfg_data_source.get("start_date"),
        end_date=cfg_data_source.get("end_date"),
        exclude_covid=bool(cfg_data_source.get("exclude_covid_period", False)),
    )

    # Inferir end_training_date a partir do holdout real. A imputação deve ser
    # ajustada apenas no treino, sem usar validação/teste como âncora.
    unique_dates = sorted(df_wide.index.unique())
    end_training_date = cfg_data_source.get("end_training_date", None)
    if end_training_date is None:
        end_training_date = processing.infer_end_training_date_for_holdout(
            unique_dates,
            split_cfg=cfg.training,
            default_val_ratio=float(cfg.training.get("val_ratio", 0.15)),
            default_test_ratio=float(cfg.training.get("test_ratio", 0.15)),
        )

    params = cfg.imputation.get("params", {}) or {}
    result = impute_wide_fit_train_transform_all(
        df_wide=df_wide,
        method_name=cfg.imputation.name,
        end_training_date=end_training_date,
        params=params,
    )
    df_wide = result.df_imputed
    print(f"   ✓ Imputação: train_end={result.train_end.date()}")

    # Converter para Long
    df_long = _wide_to_station_long(df_wide, stations=list(cfg_data_source.estacoes))

    # Filtrar período
    df_filtered = filter_dataframe_by_period(
        df=df_long,
        start_date=cfg_data_source.start_date,
        end_date=cfg_data_source.end_date,
        exclude_covid=cfg_data_source.get("exclude_covid_period", False)
    )

    # Verificar se todas as estações esperadas estão presentes
    expected_stations = set(cfg_data_source.estacoes or [])
    if expected_stations and "Estacao" in df_filtered.columns:
        present_stations = set(df_filtered["Estacao"].unique())
        missing_stations = expected_stations - present_stations
        if missing_stations:
            raise ValueError(
                f"Estacoes ausentes no dataset filtrado: {sorted(missing_stations)}. "
                f"Presentes: {sorted(present_stations)}. Verifique data_source.estacoes, "
                f"periodo e arquivos de entrada."
            )

    # Etapa 3: Features
    print(f"   ⚙️ Features ({cfg.feature_set.name})...")
    feature_cols = list(cfg.feature_set.get("use_cols", cfg.data_source.use_cols))

    df_final = prepare_features(
        df=df_filtered,
        target_col=cfg.data_source.target_col,
        feature_cols=feature_cols,
        use_time_features=cfg.feature_set.get('use_time_features', False),
        fourier_order=cfg.feature_set.get('fourier_order', 0),
        use_lag_24=cfg.feature_set.get('use_lag_24', False),
        log_target=cfg.get("log_target", False),
        use_physics_features=cfg.feature_set.get("use_physics_features", False),
        use_multistation_context=cfg.feature_set.get("use_multistation_context", False),
        use_traffic_features=cfg.feature_set.get("use_traffic_features", False),
        use_rolling_stats=cfg.feature_set.get("use_rolling_stats", False),
        rolling_windows=cfg.feature_set.get("rolling_windows", None),
        use_long_lags=cfg.feature_set.get("use_long_lags", False),
        use_chemical_features=cfg.feature_set.get("use_chemical_features", False),
        use_missingness_features=cfg.feature_set.get("use_missingness_features", False),
        use_normalization_features=cfg.feature_set.get("use_normalization_features", False),
        use_causal_meteo_proxies=cfg.feature_set.get("use_causal_meteo_proxies", False),
        causal_proxy_lag_hours=cfg.feature_set.get("causal_proxy_lag_hours", 24),
        causal_proxy_short_lag_hours=cfg.feature_set.get("causal_proxy_short_lag_hours", 1),
        causal_proxy_trend_lag_hours=cfg.feature_set.get("causal_proxy_trend_lag_hours", 3),
        causal_proxy_columns=cfg.feature_set.get("causal_proxy_columns", None),
        use_history_compaction=cfg.feature_set.get("use_history_compaction", False),
        history_compaction_window=cfg.feature_set.get("history_compaction_window", 168),
        history_compaction_block=cfg.feature_set.get("history_compaction_block", 6),
        history_compaction_columns=cfg.feature_set.get("history_compaction_columns", None),
        drop_constant_features=cfg.feature_set.get("drop_constant_features", False),
    )

    # Verificar novamente se todas as estações esperadas permanecem após engenharia de features
    expected_stations = set(cfg_data_source.estacoes or [])
    if expected_stations and "Estacao" in df_final.columns:
        present_stations = set(df_final["Estacao"].unique())
        missing_stations = expected_stations - present_stations
        if missing_stations:
            raise ValueError(
                f"Estacoes ausentes após feature engineering: {sorted(missing_stations)}. "
                f"Presentes: {sorted(present_stations)}. "
                "Verifique colunas com NaN total por estação e configurações de features."
            )

    # Salvar
    os.makedirs("data/processed", exist_ok=True)
    dataset_path = f"data/processed/dataset_{config_hash}.parquet"
    df_final.to_parquet(dataset_path, index=False)
    print(f"   ✓ Dataset salvo: {dataset_path} ({len(df_final)} registros)")

    return dataset_path


def run_experiment(cfg: DictConfig, skip_hpo: bool = False, use_default_params: bool = False):
    """Executa um experimento completo de forma simplificada."""

    # Determinar nome do experimento
    loss_type = cfg.model.get("loss_config", {}).get("type", "default")
    run_name = cfg.get("run_name_tag", f"{cfg.model.name}_{loss_type}")
    n_trials = int(cfg.optimization.get("n_trials", 0) or 0)
    if n_trials <= 0:
        use_default_params = True

    print("=" * 60)
    print(f"🚀 EXPERIMENTO: {run_name}")
    print("=" * 60)
    print(f"📋 Configuração:")
    print(f"   - Modelo: {cfg.model.name}")
    print(f"   - Loss: {loss_type}")
    print(f"   - Imputação: {cfg.imputation.name}")
    print(f"   - Features: {cfg.feature_set.name}")
    print(f"   - Janela: in={cfg.experiment.in_seq_len}h, out={cfg.experiment.out_seq_len}h")
    print(f"   - Período: {cfg.data_source.start_date} a {cfg.data_source.end_date}")
    print(f"   - Estações: {cfg.data_source.estacoes}")
    if loss_type == "asymmetric":
        loss_cfg = cfg.model.get("loss_config", {})
        print(f"   - Underestimate weight: {loss_cfg.get('underestimate_weight', 2.0)}")
    print("-" * 60)

    # Prepara dataset
    print("\n📊 Preparando dataset...")
    dataset_path = prepare_dataset_simple(cfg)

    # Setup MLflow - IMPORTANTE: definir URI antes de qualquer operação
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    print(f"\n📊 MLflow Tracking: {tracking_uri}")
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run(run_name=run_name) as parent_run:
        parent_run_id = parent_run.info.run_id

        # Log configuração
        mlflow.log_params({
            "model_name": cfg.model.name,
            "loss_type": loss_type,
            "in_seq_len": cfg.experiment.in_seq_len,
            "out_seq_len": cfg.experiment.out_seq_len,
            "imputation": cfg.imputation.name,
            "feature_set": cfg.feature_set.name,
        })

        if loss_type == "asymmetric":
            loss_cfg = cfg.model.get("loss_config", {})
            mlflow.log_params({
                "loss_underestimate_weight": loss_cfg.get("underestimate_weight", 2.0),
                "loss_overestimate_weight": loss_cfg.get("overestimate_weight", 1.0),
                "loss_use_huber": loss_cfg.get("use_huber", True),
            })

        if use_default_params:
            # Usa parâmetros do config sem HPO
            print("\n🔧 Usando parâmetros padrão (sem HPO)...")
            best_params = {
                "lr": cfg.model.lr,
                "dropout": cfg.model.dropout,
            }
            if "hidden_dim" in cfg.model:
                best_params["hidden_dim"] = cfg.model.hidden_dim
            if "hidden_dim_encoder" in cfg.model:
                best_params["hidden_dim_encoder"] = cfg.model.hidden_dim_encoder
                best_params["hidden_dim_decoder"] = cfg.model.hidden_dim_decoder
            if "num_layers" in cfg.model:
                best_params["num_layers"] = cfg.model.num_layers
            if "d_inner" in cfg.model:
                best_params["d_inner"] = cfg.model.d_inner
            if "n_layers" in cfg.model:
                best_params["n_layers"] = cfg.model.n_layers
            if "segment_len" in cfg.model:
                best_params["segment_len"] = cfg.model.segment_len
        elif skip_hpo:
            # Parâmetros fixos para teste rápido
            print("\n🔧 Usando parâmetros fixos para teste rápido...")
            best_params = {
                "lr": 0.003,
                "dropout": 0.25,
                "hidden_dim_encoder": 64,
                "hidden_dim_decoder": 64,
                "num_layers": 1,
            }
        else:
            # Executa HPO
            print("\n📊 FASE 1: Otimização de Hiperparâmetros (Optuna)")
            best_params = run_optuna_study(cfg, dataset_path, parent_run_id)
            print(f"   ✓ Melhores parâmetros: {best_params}")

        # Treinamento final
        print("\n🚀 FASE 2: Treinamento Final")
        test_metrics = run_final_model_training(cfg, dataset_path, best_params, parent_run_id)

        print("\n" + "=" * 60)
        print("✅ EXPERIMENTO CONCLUÍDO")
        print("=" * 60)
        print("\n📈 Métricas de Teste:")
        for k, v in sorted(test_metrics.items()):
            if isinstance(v, float):
                print(f"   - {k}: {v:.4f}")

        # Métricas principais destacadas
        print("\n" + "-" * 40)
        print("📊 RESUMO:")
        print(f"   MAE:  {test_metrics.get('test/overall_mae', 0):.4f}")
        print(f"   RMSE: {test_metrics.get('test/overall_rmse', 0):.4f}")
        print(f"   R²:   {test_metrics.get('test/overall_r2', 0):.4f}")
        print(f"   MBE:  {test_metrics.get('test/overall_mbe', 0):.4f}")
        print("-" * 40)

        print(f"\n🔗 MLflow Run ID: {parent_run_id}")
        exp = mlflow.get_experiment_by_name(cfg.mlflow.experiment_name)
        print(f"   URL: http://127.0.0.1:5000/#/experiments/{exp.experiment_id}/runs/{parent_run_id}")

        return test_metrics


@hydra.main(version_base=None, config_path="../configs", config_name="experiment_asymmetric_loss")
def main(cfg: DictConfig):
    """Entry point via Hydra."""
    # Parse argumentos via variáveis de ambiente (Hydra não processa args customizados)
    # Use: SKIP_HPO=1 python script.py --config-name xxx
    # Use: USE_DEFAULT=1 python script.py --config-name xxx
    skip_hpo = os.environ.get("SKIP_HPO", "0") == "1"
    use_default = os.environ.get("USE_DEFAULT", "0") == "1"

    # Override de épocas via env
    epochs_str = os.environ.get("EPOCHS", "")
    if epochs_str:
        try:
            epochs = int(epochs_str)
            OmegaConf.update(cfg, "training.max_epochs_final", epochs)
            OmegaConf.update(cfg, "optimization.max_epochs", min(epochs, 5))
        except ValueError:
            pass

    run_experiment(cfg, skip_hpo=skip_hpo, use_default_params=use_default)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🔬 Script de Teste Rápido para Iterações de Modelo")
    print("=" * 60)
    print("\n📌 Variáveis de ambiente:")
    print("   SKIP_HPO=1     Pula HPO, usa parâmetros fixos")
    print("   USE_DEFAULT=1  Usa parâmetros do config YAML (sem HPO)")
    print("   EPOCHS=N       Define número de épocas")
    print("\n📌 Exemplos:")
    print("   USE_DEFAULT=1 python scripts/run_quick_experiment.py")
    print("   USE_DEFAULT=1 python scripts/run_quick_experiment.py --config-name experiment_quick_test")
    print("   SKIP_HPO=1 EPOCHS=10 python scripts/run_quick_experiment.py --config-name experiment_asymmetric_loss")
    print("\n")
    main()
