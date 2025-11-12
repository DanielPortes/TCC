#!/usr/bin/env python3
"""
ABLATION STUDY - Análise do Passo 2: Variar Arquiteturas
Compara os 7 modelos e identifica o melhor
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from typing import Dict, List

# Configuração
PROJECT_DIR = Path("/home/portes/TCC-wsl")
RESULTS_DIR = PROJECT_DIR / "results" / "ablation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "TCC_PM25_Ablation_Step2_VaryArchitectures"
PRIMARY_METRIC = "test/overall_mae"


def fetch_runs() -> pd.DataFrame:
    """Busca runs do MLflow."""
    print(f"🔍 Buscando runs: {EXPERIMENT_NAME}")
    mlflow.set_tracking_uri(MLFLOW_URI)

    try:
        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            print(f"❌ Experimento não encontrado!")
            sys.exit(1)

        runs_df = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.`mlflow.parentRunId` = ''",
            order_by=[f"metrics.`{PRIMARY_METRIC}` ASC"]
        )

        print(f"✅ {len(runs_df)} runs encontrados")
        return runs_df

    except Exception as e:
        print(f"❌ Erro: {e}")
        sys.exit(1)


def extract_and_analyze(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Extrai métricas por modelo."""
    print("\n📊 Extraindo métricas por modelo...")

    results = []
    for _, run in runs_df.iterrows():
        config = {
            'run_id': run['run_id'],
            'model': run.get('params.model.name', 'N/A'),
            'mae': run.get(f'metrics.{PRIMARY_METRIC}', np.nan),
            'rmse': run.get('metrics.test/overall_rmse', np.nan),
            'r2': run.get('metrics.test/overall_r2', np.nan),
            'mbe': run.get('metrics.test/overall_mbe', np.nan),
        }

        # Extrair métricas por horizonte (se disponível)
        for h in [1, 6, 12, 24]:
            mae_h = run.get(f'metrics.test/horizon_{h}_mae', np.nan)
            config[f'mae_h{h}'] = mae_h

        results.append(config)

    df = pd.DataFrame(results)
    df_sorted = df.sort_values('mae')

    print("\n🏆 RANKING DE MODELOS (por MAE):")
    for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
        print(f"  {i}. {row['model']:<35} MAE: {row['mae']:.4f}  RMSE: {row['rmse']:.4f}  R²: {row['r2']:.4f}")

    return df_sorted


def find_best_model(df: pd.DataFrame) -> tuple:
    """Identifica o melhor modelo."""
    best_row = df.iloc[0]
    best_model = best_row['model']
    best_metrics = {
        'mae': best_row['mae'],
        'rmse': best_row['rmse'],
        'r2': best_row['r2'],
        'mbe': best_row['mbe']
    }

    print(f"\n✅ MELHOR MODELO: {best_model}")
    print(f"  MAE: {best_metrics['mae']:.4f}")
    print(f"  RMSE: {best_metrics['rmse']:.4f}")
    print(f"  R²: {best_metrics['r2']:.4f}")

    return best_model, best_metrics


def generate_bar_chart(df: pd.DataFrame, output_path: Path):
    """Gera gráfico de barras comparativo."""
    print("\n📊 Gerando gráfico comparativo...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # MAE
    axes[0].barh(df['model'], df['mae'], color='#e74c3c')
    axes[0].set_xlabel('MAE (μg/m³)')
    axes[0].set_title('Mean Absolute Error')
    axes[0].invert_yaxis()

    # RMSE
    axes[1].barh(df['model'], df['rmse'], color='#3498db')
    axes[1].set_xlabel('RMSE (μg/m³)')
    axes[1].set_title('Root Mean Squared Error')
    axes[1].invert_yaxis()

    # R²
    axes[2].barh(df['model'], df['r2'], color='#2ecc71')
    axes[2].set_xlabel('R²')
    axes[2].set_title('R² Score')
    axes[2].invert_yaxis()

    plt.suptitle('Ablation Step 2: Comparação de Arquiteturas', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Gráfico salvo em: {output_path}")


def generate_degradation_plot(df: pd.DataFrame, output_path: Path):
    """Gera gráfico de degradação por horizonte."""
    print("\n📉 Gerando gráfico de degradação temporal...")

    # Verificar se há métricas por horizonte
    horizon_cols = [col for col in df.columns if col.startswith('mae_h')]
    if not horizon_cols:
        print("⚠️  Métricas por horizonte não encontradas. Pulando...")
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    horizons = [1, 6, 12, 24]
    for _, row in df.iterrows():
        model = row['model']
        mae_values = [row.get(f'mae_h{h}', np.nan) for h in horizons]

        if not all(np.isnan(mae_values)):
            ax.plot(horizons, mae_values, marker='o', label=model, linewidth=2)

    ax.set_xlabel('Horizonte de Previsão (horas)', fontsize=12)
    ax.set_ylabel('MAE (μg/m³)', fontsize=12)
    ax.set_title('Degradação Temporal da Performance por Modelo', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Gráfico de degradação salvo em: {output_path}")


def save_best_config(best_model: str, best_metrics: Dict):
    """Salva configuração para o próximo passo."""
    output_path = RESULTS_DIR / "step2_best_config.yaml"

    yaml_content = f"""# MELHOR MODELO DO PASSO 2 (Gerado automaticamente)

best_model: {best_model}

metrics:
  mae: {best_metrics['mae']:.4f}
  rmse: {best_metrics['rmse']:.4f}
  r2: {best_metrics['r2']:.4f}
  mbe: {best_metrics['mbe']:.4f}

# PRÓXIMO PASSO:
# 1. Edite configs/ablation/step3_vary_windows.yaml
# 2. Substitua: model: [{best_model}]
# 3. Execute: bash scripts/ablation/run_step3_vary_windows.sh
"""

    with open(output_path, 'w') as f:
        f.write(yaml_content)

    print(f"\n✅ Configuração salva em: {output_path}")


def main():
    print("=" * 60)
    print("ABLATION STUDY - ANÁLISE DO PASSO 2")
    print("=" * 60)

    runs_df = fetch_runs()
    if runs_df.empty:
        print("❌ Nenhum run encontrado!")
        sys.exit(1)

    df = extract_and_analyze(runs_df)
    best_model, best_metrics = find_best_model(df)

    # Gerar visualizações
    bar_chart_path = RESULTS_DIR / "step2_model_comparison.png"
    generate_bar_chart(df, bar_chart_path)

    degradation_path = RESULTS_DIR / "step2_temporal_degradation.png"
    generate_degradation_plot(df, degradation_path)

    # Salvar tabela CSV
    csv_path = RESULTS_DIR / "step2_models_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Tabela salva em: {csv_path}")

    save_best_config(best_model, best_metrics)

    print("\n" + "=" * 60)
    print("✅ ANÁLISE CONCLUÍDA!")
    print("=" * 60)
    print(f"\nResultados em: {RESULTS_DIR}/")
    print("\nPróximo passo: Atualize configs/ablation/step3_vary_windows.yaml")


if __name__ == "__main__":
    main()
