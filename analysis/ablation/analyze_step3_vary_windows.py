#!/usr/bin/env python3
"""
ABLATION STUDY - Análise do Passo 3: Variar Janelas Temporais
Compara 4 janelas e identifica a melhor
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from typing import Dict

PROJECT_DIR = Path("/home/portes/TCC-wsl")
RESULTS_DIR = PROJECT_DIR / "results" / "ablation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "TCC_PM25_Ablation_Step3_VaryWindows"
PRIMARY_METRIC = "test/overall_mae"


def fetch_runs() -> pd.DataFrame:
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
    print("\n📊 Extraindo métricas por janela temporal...")

    results = []
    for _, run in runs_df.iterrows():
        window_name = run.get('params.experiment.name', 'N/A')

        # Extrair configuração da janela
        in_seq = run.get('params.experiment.in_seq_len', 'N/A')
        out_seq = run.get('params.experiment.out_seq_len', 'N/A')

        config = {
            'run_id': run['run_id'],
            'window': window_name,
            'in_seq_len': in_seq,
            'out_seq_len': out_seq,
            'mae': run.get(f'metrics.{PRIMARY_METRIC}', np.nan),
            'rmse': run.get('metrics.test/overall_rmse', np.nan),
            'r2': run.get('metrics.test/overall_r2', np.nan),
            'mbe': run.get('metrics.test/overall_mbe', np.nan),
        }
        results.append(config)

    df = pd.DataFrame(results)
    df_sorted = df.sort_values('mae')

    print("\n🏆 RANKING DE JANELAS TEMPORAIS:")
    for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
        print(f"  {i}. {row['window']:<20} ({row['in_seq_len']}→{row['out_seq_len']}h)  "
              f"MAE: {row['mae']:.4f}  RMSE: {row['rmse']:.4f}  R²: {row['r2']:.4f}")

    return df_sorted


def find_best_window(df: pd.DataFrame) -> tuple:
    best_row = df.iloc[0]
    best_window = best_row['window']
    best_metrics = {
        'mae': best_row['mae'],
        'rmse': best_row['rmse'],
        'r2': best_row['r2'],
        'mbe': best_row['mbe']
    }

    print(f"\n✅ MELHOR JANELA: {best_window}")
    print(f"  {best_row['in_seq_len']}h entrada → {best_row['out_seq_len']}h previsão")
    print(f"  MAE: {best_metrics['mae']:.4f}")
    print(f"  RMSE: {best_metrics['rmse']:.4f}")
    print(f"  R²: {best_metrics['r2']:.4f}")

    return best_window, best_metrics


def generate_comparison_plot(df: pd.DataFrame, output_path: Path):
    print("\n📊 Gerando gráfico comparativo...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Criar labels com in→out
    labels = [f"{row['in_seq_len']}→{row['out_seq_len']}h" for _, row in df.iterrows()]

    # MAE
    axes[0].barh(labels, df['mae'], color='#e74c3c')
    axes[0].set_xlabel('MAE (μg/m³)')
    axes[0].set_title('Mean Absolute Error')
    axes[0].invert_yaxis()

    # RMSE
    axes[1].barh(labels, df['rmse'], color='#3498db')
    axes[1].set_xlabel('RMSE (μg/m³)')
    axes[1].set_title('Root Mean Squared Error')
    axes[1].invert_yaxis()

    # R²
    axes[2].barh(labels, df['r2'], color='#2ecc71')
    axes[2].set_xlabel('R²')
    axes[2].set_title('R² Score')
    axes[2].invert_yaxis()

    plt.suptitle('Ablation Step 3: Comparação de Janelas Temporais', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Gráfico salvo em: {output_path}")


def save_best_config(best_window: str, best_metrics: Dict):
    output_path = RESULTS_DIR / "step3_best_config.yaml"

    yaml_content = f"""# MELHOR JANELA DO PASSO 3 (Gerado automaticamente)

best_window: {best_window}

metrics:
  mae: {best_metrics['mae']:.4f}
  rmse: {best_metrics['rmse']:.4f}
  r2: {best_metrics['r2']:.4f}
  mbe: {best_metrics['mbe']:.4f}

# PRÓXIMO PASSO:
# 1. Edite configs/ablation/step4_vary_periods.yaml
# 2. Substitua: experiment: [{best_window}]
# 3. Execute: bash scripts/ablation/run_step4_vary_periods.sh
"""

    with open(output_path, 'w') as f:
        f.write(yaml_content)

    print(f"\n✅ Configuração salva em: {output_path}")


def main():
    print("=" * 60)
    print("ABLATION STUDY - ANÁLISE DO PASSO 3")
    print("=" * 60)

    runs_df = fetch_runs()
    if runs_df.empty:
        print("❌ Nenhum run encontrado!")
        sys.exit(1)

    df = extract_and_analyze(runs_df)
    best_window, best_metrics = find_best_window(df)

    plot_path = RESULTS_DIR / "step3_window_comparison.png"
    generate_comparison_plot(df, plot_path)

    csv_path = RESULTS_DIR / "step3_windows_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Tabela salva em: {csv_path}")

    save_best_config(best_window, best_metrics)

    print("\n" + "=" * 60)
    print("✅ ANÁLISE CONCLUÍDA!")
    print("=" * 60)
    print(f"\nResultados em: {RESULTS_DIR}/")
    print("\nPróximo passo: Atualize configs/ablation/step4_vary_periods.yaml")


if __name__ == "__main__":
    main()
