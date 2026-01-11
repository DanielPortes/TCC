#!/usr/bin/env python3
"""
ABLATION STUDY - Análise do Passo 1: Encontrar Melhor Base
Busca os melhores hiperparâmetros de (imputação, feature_set) no MLflow
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from typing import Dict, List, Tuple

# Configuração
PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_DIR / "results" / "ablation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "TCC_Ablation_Step1_Optimized"

# Métrica principal para ranking
PRIMARY_METRIC = "test/overall_mae"


def fetch_runs_from_mlflow() -> pd.DataFrame:
    """Busca todos os runs do experimento no MLflow."""
    print(f"🔍 Buscando runs do experimento: {EXPERIMENT_NAME}")
    mlflow.set_tracking_uri(MLFLOW_URI)

    try:
        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            print(f"❌ Experimento '{EXPERIMENT_NAME}' não encontrado!")
            print("Certifique-se de que o Passo 1 foi executado.")
            sys.exit(1)

        experiment_id = experiment.experiment_id
        print(f"✅ Experimento encontrado (ID: {experiment_id})")

        # Buscar todos os runs e filtrar no pandas
        runs_df = mlflow.search_runs(
            experiment_ids=[experiment_id],
            order_by=[f"metrics.`{PRIMARY_METRIC}` ASC"]
        )

        # Filtrar apenas parent runs (parentRunId é NaN ou None ou string vazia)
        if 'tags.mlflow.parentRunId' in runs_df.columns:
            runs_df = runs_df[runs_df['tags.mlflow.parentRunId'].isna() | (runs_df['tags.mlflow.parentRunId'] == '')]
        
        # Filtrar apenas runs finalizados
        runs_df = runs_df[runs_df['status'] == 'FINISHED']

        print(f"✅ {len(runs_df)} runs encontrados (filtro: pais + finished)")
        return runs_df

    except Exception as e:
        print(f"❌ Erro ao buscar runs: {e}")
        sys.exit(1)


def extract_config_from_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Extrai configurações e métricas relevantes."""
    print("\n📊 Extraindo configurações...")

    results = []
    for _, run in runs_df.iterrows():
        config = {
            'run_id': run['run_id'],
            'run_name': run.get('tags.mlflow.runName', 'N/A'),
            'imputation': run.get('params.imputation.name', 'N/A'),
            'feature_set': run.get('params.feature_set.name', 'N/A'),
            'model': run.get('params.model.name', 'N/A'),
            'mae': run.get(f'metrics.{PRIMARY_METRIC}', np.nan),
            'rmse': run.get('metrics.test/overall_rmse', np.nan),
            'r2': run.get('metrics.test/overall_r2', np.nan),
            'mbe': run.get('metrics.test/overall_mbe', np.nan),
        }
        results.append(config)

    df = pd.DataFrame(results)
    print(f"✅ {len(df)} configurações extraídas")
    return df


def find_best_base(df: pd.DataFrame) -> Tuple[str, str, Dict]:
    """Encontra a melhor combinação de (imputação, feature_set)."""
    print(f"\n🏆 Identificando melhor base (menor {PRIMARY_METRIC})...")

    # Agrupar por (imputation, feature_set) e calcular média das métricas
    # (pois temos 3 modelos para cada combinação)
    grouped = df.groupby(['imputation', 'feature_set']).agg({
        'mae': 'mean',
        'rmse': 'mean',
        'r2': 'mean',
        'mbe': 'mean'
    }).reset_index()

    # Ordenar por MAE
    grouped_sorted = grouped.sort_values('mae')

    best_row = grouped_sorted.iloc[0]
    best_imputation = best_row['imputation']
    best_feature_set = best_row['feature_set']
    best_metrics = {
        'mae': best_row['mae'],
        'rmse': best_row['rmse'],
        'r2': best_row['r2'],
        'mbe': best_row['mbe']
    }

    print(f"\n✅ MELHOR BASE ENCONTRADA:")
    print(f"  Imputação: {best_imputation}")
    print(f"  Feature Set: {best_feature_set}")
    print(f"  MAE: {best_metrics['mae']:.4f}")
    print(f"  RMSE: {best_metrics['rmse']:.4f}")
    print(f"  R²: {best_metrics['r2']:.4f}")
    print(f"  MBE: {best_metrics['mbe']:.4f}")

    return best_imputation, best_feature_set, best_metrics


def generate_heatmap(df: pd.DataFrame, output_path: Path):
    """Gera heatmap de MAE por (imputation, feature_set)."""
    print("\n📈 Gerando heatmap...")

    # Pivotar para heatmap
    pivot = df.groupby(['imputation', 'feature_set'])['mae'].mean().unstack()

    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt='.4f', cmap='YlOrRd', cbar_kws={'label': 'MAE (μg/m³)'})
    plt.title('Ablation Step 1: MAE por (Imputação, Feature Set)\nMédia de 3 modelos')
    plt.xlabel('Feature Set')
    plt.ylabel('Método de Imputação')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Heatmap salvo em: {output_path}")


def generate_comparison_table(df: pd.DataFrame, output_path: Path):
    """Gera tabela comparativa completa."""
    print("\n📋 Gerando tabela comparativa...")

    # Agrupar e ordenar
    grouped = df.groupby(['imputation', 'feature_set']).agg({
        'mae': ['mean', 'std'],
        'rmse': ['mean', 'std'],
        'r2': ['mean', 'std']
    }).reset_index()

    grouped.columns = ['_'.join(col).strip('_') for col in grouped.columns.values]
    grouped = grouped.sort_values('mae_mean')

    # Salvar CSV
    grouped.to_csv(output_path, index=False)
    print(f"✅ Tabela salva em: {output_path}")

    # Mostrar top 5
    print("\n📊 TOP 5 Configurações:")
    print(grouped[['imputation', 'feature_set', 'mae_mean', 'rmse_mean', 'r2_mean']].head())


def save_best_config(best_imputation: str, best_feature_set: str, best_metrics: Dict):
    """Salva a melhor configuração em arquivo YAML."""
    output_path = RESULTS_DIR / "step1_best_config.yaml"

    yaml_content = f"""# MELHOR CONFIGURAÇÃO DO PASSO 1 (Gerado automaticamente)
# Use esses valores em configs/ablation/step2_vary_architectures.yaml

best_imputation: {best_imputation}
best_feature_set: {best_feature_set}

# Métricas da melhor base (média de 3 modelos):
metrics:
  mae: {best_metrics['mae']:.4f}
  rmse: {best_metrics['rmse']:.4f}
  r2: {best_metrics['r2']:.4f}
  mbe: {best_metrics['mbe']:.4f}

# PRÓXIMO PASSO:
# 1. Edite configs/ablation/step2_vary_architectures.yaml
# 2. Substitua os placeholders:
#    imputation: [{best_imputation}]
#    feature_set: [{best_feature_set}]
# 3. Execute: bash scripts/ablation/run_step2_vary_architectures.sh
"""

    with open(output_path, 'w') as f:
        f.write(yaml_content)

    print(f"\n✅ Configuração salva em: {output_path}")
    print("\n📝 AÇÃO NECESSÁRIA:")
    print(f"   Edite configs/ablation/step2_vary_architectures.yaml e substitua:")
    print(f"     imputation: [{best_imputation}]")
    print(f"     feature_set: [{best_feature_set}]")


def main():
    print("=" * 60)
    print("ABLATION STUDY - ANÁLISE DO PASSO 1")
    print("=" * 60)

    # 1. Buscar runs
    runs_df = fetch_runs_from_mlflow()

    if runs_df.empty:
        print("❌ Nenhum run encontrado! Execute o Passo 1 primeiro.")
        sys.exit(1)

    # 2. Extrair configurações
    df = extract_config_from_runs(runs_df)

    # 3. Encontrar melhor base
    best_imputation, best_feature_set, best_metrics = find_best_base(df)

    # 4. Gerar visualizações
    heatmap_path = RESULTS_DIR / "step1_heatmap_mae.png"
    generate_heatmap(df, heatmap_path)

    table_path = RESULTS_DIR / "step1_comparison_table.csv"
    generate_comparison_table(df, table_path)

    # 5. Salvar melhor configuração
    save_best_config(best_imputation, best_feature_set, best_metrics)

    print("\n" + "=" * 60)
    print("✅ ANÁLISE CONCLUÍDA!")
    print("=" * 60)
    print(f"\nResultados salvos em: {RESULTS_DIR}/")
    print(f"  - step1_best_config.yaml")
    print(f"  - step1_heatmap_mae.png")
    print(f"  - step1_comparison_table.csv")
    print("\nPróximo passo: Atualize configs/ablation/step2_vary_architectures.yaml")


if __name__ == "__main__":
    main()
