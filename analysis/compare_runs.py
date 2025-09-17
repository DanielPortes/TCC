# File: analysis/compare_runs.py

import mlflow
import pandas as pd
import plotly.express as px
import os

# --- CONFIGURAÇÕES ---
MLFLOW_EXPERIMENT_NAME = "TCC_PM25_Systematic_Experiment"
PRIMARY_METRIC = "metrics.test/overall_mae"
OUTPUT_DIR = "analysis/outputs"


def fetch_all_parent_runs(experiment_id: str) -> pd.DataFrame:
    """Busca todos os runs pais (não aninhados) de um experimento no MLflow."""
    print(f"Buscando runs para o experimento ID: {experiment_id}")
    # ANOTAÇÃO: A query `tags.mlflow.parentRunId IS NULL` é crucial para pegar apenas os runs pais.
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.mlflow.parentRunId IS NULL"
    )
    print(f"Encontrados {len(runs)} runs pais.")
    return runs


def create_comparison_plots(df: pd.DataFrame):
    """Gera e salva múltiplos gráficos comparativos usando Plotly."""
    print("Gerando gráficos de comparação...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Gráfico 1: Ranking Geral de Modelos (melhor performance de cada combinação)
    best_runs = df.loc[df.groupby("params.model.name")[PRIMARY_METRIC].idxmin()]
    best_runs = best_runs.sort_values(PRIMARY_METRIC, ascending=True)

    fig1 = px.bar(
        best_runs,
        x="params.model.name",
        y=PRIMARY_METRIC,
        color="params.imputation.name",
        hover_data=["params.feature_set.name", "params.experiment.name"],
        title="<b>Melhor Performance por Arquitetura de Modelo</b>",
        labels={"params.model.name": "Modelo", PRIMARY_METRIC: "Mean Absolute Error (Teste)"}
    )
    fig1.update_layout(template="plotly_white")
    fig1.write_html(os.path.join(OUTPUT_DIR, "1_geral_model_ranking.html"))
    print(" -> Gráfico 1 (Ranking Geral) salvo.")

    # Gráfico 2: Impacto da Imputação e Feature Set por Modelo
    df_sorted = df.sort_values(PRIMARY_METRIC, ascending=False)
    fig2 = px.bar(
        df_sorted,
        x=PRIMARY_METRIC,
        y="runName",
        color="params.model.name",
        facet_col="params.imputation.name",
        facet_col_wrap=1,
        hover_data=["params.feature_set.name"],
        title="<b>Impacto da Imputação e Feature Set</b>",
        labels={"runName": "Configuração do Experimento", PRIMARY_METRIC: "Mean Absolute Error (Teste)"},
        height=800
    )
    fig2.update_yaxes(matches=None, showticklabels=True)
    fig2.update_layout(template="plotly_white")
    fig2.write_html(os.path.join(OUTPUT_DIR, "2_impacto_imputacao_features.html"))
    print(" -> Gráfico 2 (Impacto Imputação/Features) salvo.")

    # Gráfico 3: Análise detalhada para o melhor modelo (ex: seq2seq_attention)
    best_model_name = best_runs.iloc[0]["params.model.name"]
    df_best_model = df[df["params.model.name"] == best_model_name].copy()

    fig3 = px.bar(
        df_best_model,
        x="params.feature_set.name",
        y=PRIMARY_METRIC,
        color="params.imputation.name",
        barmode="group",
        facet_col="params.experiment.name",
        title=f"<b>Análise Detalhada para o Melhor Modelo: {best_model_name}</b>",
        labels={
            "params.feature_set.name": "Conjunto de Features",
            PRIMARY_METRIC: "Mean Absolute Error (Teste)",
            "params.imputation.name": "Imputação"
        }
    )
    fig3.update_layout(template="plotly_white")
    fig3.write_html(os.path.join(OUTPUT_DIR, f"3_detalhes_{best_model_name}.html"))
    print(f" -> Gráfico 3 (Análise Detalhada {best_model_name}) salvo.")


def main():
    print("--- Iniciando Análise Comparativa da Campanha de Experimentos ---")
    try:
        experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
        if experiment is None:
            print(f"ERRO: Experimento '{MLFLOW_EXPERIMENT_NAME}' não encontrado.")
            return

        runs_df = fetch_all_parent_runs(experiment.experiment_id)
        if runs_df.empty:
            print("Nenhum run válido encontrado para análise.")
            return

        # Limpeza e preparação do DataFrame
        runs_df["runName"] = runs_df["tags.mlflow.runName"]
        runs_df = runs_df[runs_df[PRIMARY_METRIC].notna()]

        # Salva o DataFrame consolidado para análise manual, se necessário
        csv_path = os.path.join(OUTPUT_DIR, "consolidated_experiment_results.csv")
        runs_df.to_csv(csv_path, index=False)
        print(f"\nResultados consolidados salvos em: {csv_path}")

        # Gera os gráficos
        create_comparison_plots(runs_df)

        print("\n--- Análise Concluída ---")
        print(f"Relatórios e gráficos salvos em: '{OUTPUT_DIR}'")

    except Exception as e:
        print(f"Ocorreu um erro: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()