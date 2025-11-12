#!/usr/bin/env python3
"""
ABLATION STUDY - Análise do Passo 4: Variar Períodos (COVID Ablation)
Compara 3 períodos e identifica o melhor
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
EXPERIMENT_NAME = "TCC_PM25_Ablation_Step4_VaryPeriods"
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
    print("\n📊 Extraindo métricas por período...")

    results = []
    for _, run in runs_df.iterrows():
        period_name = run.get('params.period.name', 'N/A')
        start_date = run.get('params.period.data_source.start_date', 'N/A')
        end_date = run.get('params.period.data_source.end_date', 'N/A')
        exclude_covid = run.get('params.period.data_source.exclude_covid_period', False)

        config = {
            'run_id': run['run_id'],
            'period': period_name,
            'start_date': start_date,
            'end_date': end_date,
            'exclude_covid': exclude_covid,
            'mae': run.get(f'metrics.{PRIMARY_METRIC}', np.nan),
            'rmse': run.get('metrics.test/overall_rmse', np.nan),
            'r2': run.get('metrics.test/overall_r2', np.nan),
            'mbe': run.get('metrics.test/overall_mbe', np.nan),
        }
        results.append(config)

    df = pd.DataFrame(results)
    df_sorted = df.sort_values('mae')

    print("\n🏆 RANKING DE PERÍODOS:")
    for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
        exclude_str = "(exclui COVID)" if row['exclude_covid'] else "(inclui COVID)"
        print(f"  {i}. {row['period']:<30} {exclude_str:<20}  "
              f"MAE: {row['mae']:.4f}  RMSE: {row['rmse']:.4f}  R²: {row['r2']:.4f}")

    return df_sorted


def find_best_period(df: pd.DataFrame) -> tuple:
    best_row = df.iloc[0]
    best_period = best_row['period']
    best_metrics = {
        'mae': best_row['mae'],
        'rmse': best_row['rmse'],
        'r2': best_row['r2'],
        'mbe': best_row['mbe']
    }

    print(f"\n✅ MELHOR PERÍODO: {best_period}")
    print(f"  Exclui COVID: {best_row['exclude_covid']}")
    print(f"  MAE: {best_metrics['mae']:.4f}")
    print(f"  RMSE: {best_metrics['rmse']:.4f}")
    print(f"  R²: {best_metrics['r2']:.4f}")
    print(f"  MBE: {best_metrics['mbe']:.4f}")

    return best_period, best_metrics


def generate_comparison_plot(df: pd.DataFrame, output_path: Path):
    print("\n📊 Gerando gráfico comparativo...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Labels simplificados
    labels = []
    for _, row in df.iterrows():
        if 'with_covid' in row['period']:
            labels.append('Com COVID')
        elif 'no_covid' in row['period']:
            labels.append('Sem COVID')
        elif 'pre_covid' in row['period']:
            labels.append('Pré-COVID')
        else:
            labels.append(row['period'])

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

    plt.suptitle('Ablation Step 4: Comparação de Períodos (COVID Ablation)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Gráfico salvo em: {output_path}")


def analyze_mbe_bias(df: pd.DataFrame):
    """Analisa viés (MBE) para entender sub/superestimação."""
    print("\n📊 Análise de Viés (MBE):")
    print("-" * 50)

    for _, row in df.iterrows():
        mbe = row['mbe']
        period = row['period']

        if mbe > 0.5:
            bias_type = "SUPERESTIMA"
            emoji = "📈"
        elif mbe < -0.5:
            bias_type = "SUBESTIMA"
            emoji = "📉"
        else:
            bias_type = "NEUTRO"
            emoji = "⚖️"

        print(f"{emoji} {period:<30} MBE: {mbe:>7.4f}  ({bias_type})")


def save_final_config(best_period: str, best_metrics: Dict):
    output_path = RESULTS_DIR / "step4_best_config.yaml"

    yaml_content = f"""# MELHOR PERÍODO DO PASSO 4 (Gerado automaticamente)

best_period: {best_period}

metrics:
  mae: {best_metrics['mae']:.4f}
  rmse: {best_metrics['rmse']:.4f}
  r2: {best_metrics['r2']:.4f}
  mbe: {best_metrics['mbe']:.4f}

# ABLATION STUDY COMPLETO!
# Próximo passo: python analysis/ablation/generate_final_report.py
"""

    with open(output_path, 'w') as f:
        f.write(yaml_content)

    print(f"\n✅ Configuração salva em: {output_path}")


def main():
    print("=" * 60)
    print("ABLATION STUDY - ANÁLISE DO PASSO 4 (FINAL)")
    print("=" * 60)

    runs_df = fetch_runs()
    if runs_df.empty:
        print("❌ Nenhum run encontrado!")
        sys.exit(1)

    df = extract_and_analyze(runs_df)
    best_period, best_metrics = find_best_period(df)

    plot_path = RESULTS_DIR / "step4_period_comparison.png"
    generate_comparison_plot(df, plot_path)

    analyze_mbe_bias(df)

    csv_path = RESULTS_DIR / "step4_periods_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Tabela salva em: {csv_path}")

    save_final_config(best_period, best_metrics)

    print("\n" + "=" * 60)
    print("✅ ANÁLISE CONCLUÍDA!")
    print("=" * 60)
    print(f"\nResultados em: {RESULTS_DIR}/")
    print("\n🎉 ABLATION STUDY COMPLETO!")
    print("\nPróximo passo: python analysis/ablation/generate_final_report.py")


if __name__ == "__main__":
    main()
