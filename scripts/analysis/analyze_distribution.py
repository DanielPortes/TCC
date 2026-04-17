import sys
import os
from pathlib import Path
import hydra
import pandas as pd
import numpy as np
from omegaconf import DictConfig, OmegaConf
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona o root ao path para imports funcionarem independentemente do cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import processing
from pipelines.flows.data_preparation import data_preparation_flow
from pipelines.tasks.data_tasks import _get_file_hash, _stable_dict_to_str

@hydra.main(config_path="../../configs", config_name="experiment_ibirite_champion", version_base=None)
def analyze_distribution(cfg: DictConfig):
    print("=" * 60)
    print("📊 ANÁLISE DE DISTRIBUIÇÃO DO DATASET (Engenharia Reversa)")
    print("=" * 60)

    # 1. Força a preparação dos dados para garantir que pegamos o mesmo dataset do treino
    # Como o cache está ativo ou desativado na config, ele vai respeitar a lógica do pipeline
    print("📥 Carregando/Gerando Dataset Processado...")
    try:
        # Hack para rodar o flow de preparação isoladamente sem o Prefect overhead total
        # ou pegamos direto se soubermos o caminho, mas via flow é mais seguro quanto a configs
        dataset_path = data_preparation_flow(cfg_full=cfg)
    except Exception as e:
        print(f"❌ Erro ao rodar pipeline de dados: {e}")
        print("↪️  Fallback: tentando resolver o caminho do dataset via hash local...")

        # Replica a lógica de overrides de período do flow
        cfg_data_source_effective = cfg.data_source
        if cfg.get("period") is not None:
            period_overrides = {}
            for key in ("start_date", "end_date", "end_training_date", "exclude_covid_period"):
                if cfg.period.get(key, None) is not None:
                    period_overrides[key] = cfg.period.get(key)

            period_ds = cfg.period.get("data_source")
            if period_ds is not None:
                period_ds_dict = OmegaConf.to_container(period_ds, resolve=True) or {}
                if isinstance(period_ds_dict, dict):
                    period_overrides.update(period_ds_dict)

            if period_overrides:
                cfg_data_source_effective = OmegaConf.merge(cfg.data_source, OmegaConf.create(period_overrides))

        consolidated_data_path = f"{cfg_data_source_effective.data_root}/{cfg_data_source_effective.consolidated_raw_name}"
        data_config_dict = {
            "data_source": OmegaConf.to_container(cfg_data_source_effective, resolve=True),
            "imputation": OmegaConf.to_container(cfg.imputation, resolve=True),
            "feature_set": OmegaConf.to_container(cfg.feature_set, resolve=True),
        }
        file_hash = _get_file_hash(consolidated_data_path)
        config_str = _stable_dict_to_str(data_config_dict)
        import hashlib
        config_hash = hashlib.sha256((config_str + file_hash).encode()).hexdigest()[:12]

        dataset_path = f"data/processed/dataset_{config_hash}.parquet"
        if not os.path.exists(dataset_path):
            alt_path = f"data/processed/dataset_{config_hash}.csv"
            if os.path.exists(alt_path):
                dataset_path = alt_path
            else:
                # Fallback final: usar o dataset processado mais recente
                import glob
                candidates = glob.glob("data/processed/dataset_*.parquet")
                if candidates:
                    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                    dataset_path = candidates[0]
                    print(f"⚠️  Usando dataset mais recente encontrado: {dataset_path}")
                else:
                    print(f"❌ Dataset processado não encontrado: {dataset_path}")
                    return

    print(f"📂 Lendo arquivo: {dataset_path}")
    
    if dataset_path.endswith(".parquet"):
        df = pd.read_parquet(dataset_path)
    else:
        df = pd.read_csv(dataset_path)

    target_col = cfg.data_source.target_col
    print(f"🎯 Target Column: {target_col}")

    # 2. Estatísticas Descritivas Globais
    print("\n📈 Estatísticas Globais do Target:")
    stats = df[target_col].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    print(stats)

    # 3. Análise por Estação
    if "Estacao" in df.columns:
        print("\n📍 Estatísticas por Estação:")
        print(df.groupby("Estacao")[target_col].describe(percentiles=[0.5, 0.9, 0.95, 0.99]))

    # 4. Verificação de Zeros e Valores Negativos
    zeros = (df[target_col] == 0).sum()
    negatives = (df[target_col] < 0).sum()
    total = len(df)
    print(f"\n0️⃣ Zeros: {zeros} ({zeros/total*100:.2f}%)")
    print(f"➖ Negativos: {negatives} ({negatives/total*100:.2f}%)")

    # 5. Análise de Picos (Thresholds potenciais)
    print("\n🏔️ Análise de Thresholds (Sugestão para Loss Assimétrica):")
    print(f"   - Limiar 90% (Alta Poluição Moderada): {df[target_col].quantile(0.90):.2f}")
    print(f"   - Limiar 95% (Alta Poluição Crítica): {df[target_col].quantile(0.95):.2f}")
    print(f"   - Limiar 99% (Eventos Extremos): {df[target_col].quantile(0.99):.2f}")

    # 6. Autocorrelação (Para validar janela de entrada)
    print("\nsw⏳ Autocorrelação (Lag Analysis):")
    # Pega a primeira estação para teste
    first_station = df["Estacao"].unique()[0]
    ts = df[df["Estacao"] == first_station].set_index("Data e Hora")[target_col].sort_index()
    
    for lag in [1, 6, 12, 24, 48, 72, 168]:
        corr = ts.autocorr(lag=lag)
        print(f"   - Lag {lag}h: {corr:.4f}")

    # Opcional: Salvar histograma simples (ASCII style se não tiver GUI)
    print("\n📊 Histograma Rápido (Target):")
    counts, bins = np.histogram(df[target_col].dropna(), bins=10)
    max_val = max(counts)
    for count, bin_edge in zip(counts, bins):
        bar = '#' * int(50 * count / max_val)
        print(f"{bin_edge:6.1f} | {bar} ({count})")

if __name__ == "__main__":
    analyze_distribution()
