#!/usr/bin/env python3
"""
Gera gráficos consolidados para defesa do TCC.

Este script busca resultados do MLflow e gera visualizações de alta qualidade
para uso em slides e no documento final do TCC.

Uso:
    python analysis/generate_defense_figures.py [--experiment EXPERIMENT_NAME]

Gráficos gerados:
    1. Ranking de modelos (comparação MAE/RMSE/R²)
    2. Degradação temporal por horizonte
    3. Comparação com baseline de persistência
    4. Série temporal previsão vs real
    5. Análise de resíduos
    6. Heatmap de atenção (se disponível)
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import mlflow
from mlflow.tracking import MlflowClient

# Configuração do projeto
PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "results" / "defense_figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_URI = "http://127.0.0.1:5000"

# Estilo de gráficos para publicação
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
})


def connect_mlflow() -> MlflowClient:
    """Conecta ao servidor MLflow."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    return MlflowClient()


def get_best_runs_per_model(experiment_name: str) -> pd.DataFrame:
    """Busca o melhor run de cada modelo em um experimento."""
    client = connect_mlflow()

    try:
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            print(f"Experimento '{experiment_name}' não encontrado!")
            return pd.DataFrame()
    except Exception as e:
        print(f"Erro ao buscar experimento: {e}")
        return pd.DataFrame()

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
    )

    if runs.empty:
        print(f"Nenhum run finalizado no experimento '{experiment_name}'")
        return pd.DataFrame()

    # Filtrar apenas parent runs (não HPO trials)
    if 'tags.mlflow.parentRunId' in runs.columns:
        runs = runs[runs['tags.mlflow.parentRunId'].isna() | (runs['tags.mlflow.parentRunId'] == '')]

    return runs


def extract_model_metrics(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Extrai métricas principais de cada modelo."""
    metrics = []

    for _, run in runs_df.iterrows():
        model_name = run.get('params.model.name', 'unknown')

        # Mapear nomes de modelo para rótulos legíveis
        label_map = {
            'lstm_direct': 'LSTM Direct',
            'lstm_recursive': 'LSTM Recursive',
            'seq2seq_basic': 'Seq2Seq Basic',
            'seq2seq_attention': 'Seq2Seq Attention',
            'seq2seq_attention_bilstm': 'Seq2Seq Attn BiLSTM',
            'seq2seq_attention_residual': 'Seq2Seq Attn Residual',
            'seq2seq_attention_no_ss': 'Seq2Seq Attn (no SS)',
        }

        metrics.append({
            'run_id': run['run_id'],
            'model': model_name,
            'model_label': label_map.get(model_name, model_name),
            'mae': run.get('metrics.test/overall_mae', np.nan),
            'rmse': run.get('metrics.test/overall_rmse', np.nan),
            'r2': run.get('metrics.test/overall_r2', np.nan),
            'mbe': run.get('metrics.test/overall_mbe', np.nan),
            'persistence_mae': run.get('metrics.test/baseline_persistence_mae', np.nan),
            'skill_score': run.get('metrics.test/skill_score_mae', np.nan),
            'horizon_1_mae': run.get('metrics.test/horizon_1_mae', np.nan),
            'horizon_6_mae': run.get('metrics.test/horizon_6_mae', np.nan),
            'horizon_12_mae': run.get('metrics.test/horizon_12_mae', np.nan),
            'horizon_24_mae': run.get('metrics.test/horizon_24_mae', np.nan),
        })

    df = pd.DataFrame(metrics)
    return df.sort_values('mae').reset_index(drop=True)


def plot_model_ranking(df: pd.DataFrame, output_path: Path):
    """Gera gráfico de ranking de modelos."""
    if df.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    # Cores por categoria de modelo
    colors = []
    for model in df['model']:
        if 'attention' in model:
            colors.append('#2ecc71')  # Verde para attention
        elif 'seq2seq' in model:
            colors.append('#3498db')  # Azul para seq2seq
        else:
            colors.append('#e74c3c')  # Vermelho para LSTM

    # MAE
    bars1 = axes[0].barh(df['model_label'], df['mae'], color=colors)
    axes[0].set_xlabel('MAE (μg/m³)')
    axes[0].set_title('Mean Absolute Error')
    axes[0].invert_yaxis()
    # Adicionar valores nas barras
    for bar, val in zip(bars1, df['mae']):
        axes[0].text(val + 0.05, bar.get_y() + bar.get_height()/2,
                     f'{val:.2f}', va='center', fontsize=9)

    # RMSE
    bars2 = axes[1].barh(df['model_label'], df['rmse'], color=colors)
    axes[1].set_xlabel('RMSE (μg/m³)')
    axes[1].set_title('Root Mean Squared Error')
    axes[1].invert_yaxis()
    for bar, val in zip(bars2, df['rmse']):
        axes[1].text(val + 0.05, bar.get_y() + bar.get_height()/2,
                     f'{val:.2f}', va='center', fontsize=9)

    # R²
    bars3 = axes[2].barh(df['model_label'], df['r2'], color=colors)
    axes[2].set_xlabel('R²')
    axes[2].set_title('Coeficiente de Determinação')
    axes[2].invert_yaxis()
    for bar, val in zip(bars3, df['r2']):
        axes[2].text(val + 0.01, bar.get_y() + bar.get_height()/2,
                     f'{val:.3f}', va='center', fontsize=9)

    # Legenda
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', label='LSTM'),
        Patch(facecolor='#3498db', label='Seq2Seq'),
        Patch(facecolor='#2ecc71', label='Seq2Seq + Attention'),
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))

    plt.suptitle('Comparação de Arquiteturas de Modelo', fontsize=16, fontweight='bold', y=1.08)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Salvo: {output_path}")


def plot_horizon_degradation(df: pd.DataFrame, output_path: Path):
    """Gera gráfico de degradação por horizonte."""
    if df.empty:
        return

    # Verificar se temos métricas por horizonte
    horizon_cols = ['horizon_1_mae', 'horizon_6_mae', 'horizon_12_mae', 'horizon_24_mae']
    has_horizons = any(not df[col].isna().all() for col in horizon_cols if col in df.columns)

    if not has_horizons:
        print("Métricas por horizonte não disponíveis. Pulando gráfico de degradação.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    horizons = [1, 6, 12, 24]

    for _, row in df.head(5).iterrows():  # Top 5 modelos
        mae_values = [
            row.get('horizon_1_mae', np.nan),
            row.get('horizon_6_mae', np.nan),
            row.get('horizon_12_mae', np.nan),
            row.get('horizon_24_mae', np.nan),
        ]

        if not all(np.isnan(mae_values)):
            ax.plot(horizons, mae_values, 'o-', label=row['model_label'], linewidth=2, markersize=8)

    ax.set_xlabel('Horizonte de Previsão (horas)', fontsize=12)
    ax.set_ylabel('MAE (μg/m³)', fontsize=12)
    ax.set_title('Degradação do Erro por Horizonte de Previsão', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(horizons)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Salvo: {output_path}")


def plot_skill_comparison(df: pd.DataFrame, output_path: Path):
    """Gera gráfico comparando modelos com baseline de persistência."""
    if df.empty or df['persistence_mae'].isna().all():
        print("Baseline de persistência não disponível. Pulando gráfico de skill.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Subplot 1: MAE comparativo
    x = np.arange(len(df))
    width = 0.35

    bars1 = axes[0].bar(x - width/2, df['mae'], width, label='Modelo', color='#3498db')
    bars2 = axes[0].bar(x + width/2, df['persistence_mae'], width, label='Persistência', color='#e74c3c', alpha=0.7)

    axes[0].set_xlabel('Modelo')
    axes[0].set_ylabel('MAE (μg/m³)')
    axes[0].set_title('Comparação com Baseline de Persistência')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df['model_label'], rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    # Subplot 2: Skill Score
    colors = ['#2ecc71' if s > 0 else '#e74c3c' for s in df['skill_score']]
    bars3 = axes[1].bar(x, df['skill_score'] * 100, color=colors)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)

    axes[1].set_xlabel('Modelo')
    axes[1].set_ylabel('Skill Score (%)')
    axes[1].set_title('Melhoria sobre Persistência\n(Skill Score = 1 - MAE_modelo/MAE_persist)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df['model_label'], rotation=45, ha='right')
    axes[1].grid(True, alpha=0.3, axis='y')

    # Adicionar valores nas barras
    for bar, val in zip(bars3, df['skill_score'] * 100):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height + 1,
                     f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

    plt.suptitle('Análise de Skill vs Baseline', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Salvo: {output_path}")


def plot_summary_table(df: pd.DataFrame, output_path: Path):
    """Gera tabela resumo como imagem."""
    if df.empty:
        return

    # Preparar dados para tabela
    table_data = df[['model_label', 'mae', 'rmse', 'r2', 'mbe']].copy()
    table_data.columns = ['Modelo', 'MAE', 'RMSE', 'R²', 'MBE']
    table_data['MAE'] = table_data['MAE'].apply(lambda x: f'{x:.3f}')
    table_data['RMSE'] = table_data['RMSE'].apply(lambda x: f'{x:.3f}')
    table_data['R²'] = table_data['R²'].apply(lambda x: f'{x:.4f}')
    table_data['MBE'] = table_data['MBE'].apply(lambda x: f'{x:+.3f}')

    fig, ax = plt.subplots(figsize=(12, len(df) * 0.5 + 2))
    ax.axis('off')

    table = ax.table(
        cellText=table_data.values,
        colLabels=table_data.columns,
        cellLoc='center',
        loc='center',
        colColours=['#3498db'] * len(table_data.columns),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Destacar melhor modelo
    for i in range(len(table_data.columns)):
        table[(1, i)].set_facecolor('#d5f5e3')  # Verde claro para melhor modelo

    # Estilizar header
    for i in range(len(table_data.columns)):
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    plt.title('Resumo de Métricas por Modelo\n(ordenado por MAE)', fontsize=14, fontweight='bold', pad=20)
    plt.savefig(output_path)
    plt.close()
    print(f"Salvo: {output_path}")


def download_artifacts_from_best_run(df: pd.DataFrame, output_dir: Path):
    """Baixa artefatos (gráficos) do melhor run."""
    if df.empty:
        return

    client = connect_mlflow()
    best_run_id = df.iloc[0]['run_id']

    try:
        artifacts = client.list_artifacts(best_run_id, "plots")
        for artifact in artifacts:
            local_path = client.download_artifacts(best_run_id, artifact.path, output_dir)
            print(f"Baixado: {artifact.path}")
    except Exception as e:
        print(f"Erro ao baixar artefatos: {e}")


def generate_all_figures(experiment_name: str):
    """Gera todos os gráficos para defesa."""
    print("=" * 60)
    print("GERAÇÃO DE GRÁFICOS PARA DEFESA DO TCC")
    print("=" * 60)
    print(f"Experimento: {experiment_name}")
    print(f"Diretório de saída: {OUTPUT_DIR}")
    print("-" * 60)

    # Buscar runs
    print("\n1. Buscando runs no MLflow...")
    runs_df = get_best_runs_per_model(experiment_name)

    if runs_df.empty:
        print("Nenhum run encontrado. Verifique se o MLflow está rodando.")
        return

    # Extrair métricas
    print("\n2. Extraindo métricas...")
    metrics_df = extract_model_metrics(runs_df)
    print(f"   {len(metrics_df)} modelos encontrados")

    # Salvar CSV
    csv_path = OUTPUT_DIR / "model_metrics_summary.csv"
    metrics_df.to_csv(csv_path, index=False)
    print(f"   Tabela salva: {csv_path}")

    # Gerar gráficos
    print("\n3. Gerando gráficos...")

    plot_model_ranking(metrics_df, OUTPUT_DIR / "01_model_ranking.png")
    plot_horizon_degradation(metrics_df, OUTPUT_DIR / "02_horizon_degradation.png")
    plot_skill_comparison(metrics_df, OUTPUT_DIR / "03_skill_vs_persistence.png")
    plot_summary_table(metrics_df, OUTPUT_DIR / "04_summary_table.png")

    # Baixar artefatos do melhor modelo
    print("\n4. Baixando artefatos do melhor modelo...")
    download_artifacts_from_best_run(metrics_df, OUTPUT_DIR / "best_model_artifacts")

    print("\n" + "=" * 60)
    print("GRÁFICOS GERADOS COM SUCESSO!")
    print("=" * 60)
    print(f"\nArquivos em: {OUTPUT_DIR}/")
    print("\nUse estes gráficos para:")
    print("  - Slides da defesa")
    print("  - Seção de Resultados do TCC")
    print("  - Comparação com literatura")


def main():
    parser = argparse.ArgumentParser(description='Gera gráficos para defesa do TCC')
    parser.add_argument(
        '--experiment', '-e',
        default='TCC_PM25_Ablation_Step2_VaryArchitectures',
        help='Nome do experimento MLflow (default: Step2)'
    )
    parser.add_argument(
        '--all-experiments', '-a',
        action='store_true',
        help='Processa todos os experimentos de ablation'
    )

    args = parser.parse_args()

    if args.all_experiments:
        experiments = [
            'TCC_PM25_Ablation_Step1_FindBase',
            'TCC_PM25_Ablation_Step2_VaryArchitectures',
            'TCC_PM25_Ablation_Step3_VaryHorizons',
            'TCC_PM25_Ablation_Step4_VaryPeriods',
        ]
        for exp in experiments:
            print(f"\n{'#' * 60}")
            generate_all_figures(exp)
    else:
        generate_all_figures(args.experiment)


if __name__ == "__main__":
    main()
