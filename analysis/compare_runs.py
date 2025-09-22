import os
import mlflow
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tempfile
from pathlib import Path

# --- Configurações da Análise ---
MLFLOW_EXPERIMENT_NAME = "TCC_PM25_Systematic_Experiment"
PRIMARY_METRIC = "metrics.test/overall_mae"
OUTPUT_DIR = "analysis/outputs"
# ---

def fetch_all_parent_runs(experiment_id: str) -> pd.DataFrame:
    """Busca todas as 'parent runs' do experimento no MLflow."""
    print(f"Buscando runs para o experimento ID: {experiment_id}")
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.mlflow.parentRunId IS NULL"
    )
    if runs.empty:
        print("Nenhum run encontrado. Verifique o nome do experimento.")
        return pd.DataFrame()

    print(f"Encontrados {len(runs)} runs pais.")
    runs["runName"] = runs["tags.mlflow.runName"]
    runs = runs[runs[PRIMARY_METRIC].notna()] # Garante que apenas runs finalizados sejam analisados
    return runs

def create_main_ranking_plot(df: pd.DataFrame, output_dir: str):
    """Cria um gráfico de barras com o melhor resultado para cada arquitetura de modelo."""
    print("1. Gerando gráfico de ranking geral por arquitetura...")
    best_runs = df.loc[df.groupby("params.model.name")[PRIMARY_METRIC].idxmin()]
    best_runs = best_runs.sort_values(PRIMARY_METRIC, ascending=True)

    fig = px.bar(
        best_runs,
        x="params.model.name",
        y=PRIMARY_METRIC,
        color="params.imputation.name",
        hover_data=["params.feature_set.name", "params.experiment.name", "runName"],
        text_auto='.4f',
        title="<b>Melhor Performance por Arquitetura de Modelo</b><br><sub>Menor MAE de Teste para cada arquitetura</sub>",
        labels={
            "params.model.name": "Arquitetura do Modelo",
            PRIMARY_METRIC: "Mean Absolute Error (Teste)",
            "params.imputation.name": "Imputação"
        }
    )
    fig.update_layout(template="plotly_white", xaxis={'categoryorder':'total descending'})
    fig.write_html(os.path.join(output_dir, "1_geral_model_ranking.html"))
    print(" -> Gráfico 1 (Ranking Geral) salvo.")
    return best_runs.iloc[0]["params.model.name"]


# --- INÍCIO DA NOVA FUNÇÃO ---
def create_horizon_analysis_plot(df: pd.DataFrame, output_dir: str):
    print("5. Gerando gráfico de análise de erro por horizonte de previsão...")

    # Seleciona o melhor run para cada arquitetura de modelo
    best_runs = df.loc[df.groupby("params.model.name")["metrics.test/overall_mae"].idxmin()].copy()

    all_horizon_data = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for _, run in best_runs.iterrows():
            run_id = run["run_id"]
            model_name = run["params.model.name"]

            try:
                # Baixa o artefato com as métricas por horizonte
                artifact_path = "test_outputs/per_horizon_metrics.csv"
                local_path = mlflow.artifacts.download_artifacts(
                    run_id=run_id, artifact_path=artifact_path, dst_path=tmpdir
                )

                horizon_df = pd.read_csv(local_path)
                horizon_df["model_name"] = model_name
                all_horizon_data.append(horizon_df)

            except Exception as e:
                print(
                    f" -> AVISO: Não foi possível baixar/processar o artefato de horizonte para o run {run_id} ({model_name}). Erro: {e}")

    if not all_horizon_data:
        print(" -> Nenhum dado de horizonte encontrado. Gráfico não será gerado.")
        return

    consolidated_df = pd.concat(all_horizon_data, ignore_index=True)

    fig = px.line(
        consolidated_df,
        x="horizon_step",
        y="mae",
        color="model_name",
        markers=True,
        title="<b>Análise de Erro por Horizonte de Previsão</b><br><sub>Comparação do MAE para cada passo futuro (melhor run de cada arquitetura)</sub>",
        labels={
            "horizon_step": "Passo de Previsão Futuro (Horizonte)",
            "mae": "Mean Absolute Error (MAE)",
            "model_name": "Arquitetura do Modelo"
        }
    )
    fig.update_layout(template="plotly_white")
    fig.write_html(Path(output_dir) / "5_horizon_error_analysis.html")
    print(" -> Gráfico 5 (Análise de Horizonte) salvo.")


# --- FIM DA NOVA FUNÇÃO ---

def create_impact_analysis_plot(df: pd.DataFrame, output_dir: str):
    """Cria gráficos para analisar o impacto da imputação e do conjunto de features."""
    print("2. Gerando gráficos de análise de impacto...")
    df_sorted = df.sort_values(PRIMARY_METRIC, ascending=False)

    fig = px.bar(
        df_sorted,
        x=PRIMARY_METRIC,
        y="runName",
        color="params.model.name",
        facet_col="params.imputation.name",
        facet_col_wrap=1,
        hover_data=["params.feature_set.name", "params.experiment.name"],
        title="<b>Impacto da Imputação e Feature Set na Performance</b>",
        labels={
            "runName": "Configuração do Experimento",
            PRIMARY_METRIC: "Mean Absolute Error (Teste)",
            "params.model.name": "Modelo"
        },
        height=200 + 30 * len(df_sorted) # Altura dinâmica
    )
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_layout(template="plotly_white")
    fig.write_html(os.path.join(output_dir, "2_impacto_imputacao_features.html"))
    print(" -> Gráfico 2 (Impacto Imputação/Features) salvo.")

def create_detailed_analysis_for_best_model(df: pd.DataFrame, best_model_name: str, output_dir: str):
    """Cria uma análise detalhada para a melhor arquitetura de modelo encontrada."""
    print(f"3. Gerando análise detalhada para o melhor modelo: {best_model_name}...")
    df_best_model = df[df["params.model.name"] == best_model_name].copy()

    fig = px.bar(
        df_best_model,
        x="params.feature_set.name",
        y=PRIMARY_METRIC,
        color="params.imputation.name",
        barmode="group",
        facet_col="params.experiment.name", # Separa por tamanho da janela (seq_len)
        text_auto='.4f',
        title=f"<b>Análise Detalhada para o Melhor Modelo: {best_model_name}</b>",
        labels={
            "params.feature_set.name": "Conjunto de Features",
            PRIMARY_METRIC: "Mean Absolute Error (Teste)",
            "params.imputation.name": "Imputação",
            "params.experiment.name": "Config. Janela"
        }
    )
    fig.update_layout(template="plotly_white")
    fig.write_html(os.path.join(output_dir, f"3_detalhes_{best_model_name}.html"))
    print(f" -> Gráfico 3 (Análise Detalhada {best_model_name}) salvo.")

def create_sensitivity_box_plots(df: pd.DataFrame, output_dir: str):
    """Cria box plots para analisar a sensibilidade a cada dimensão do experimento."""
    print("4. Gerando box plots de sensibilidade...")
    dimensions = {
        "imputation": "params.imputation.name",
        "feature_set": "params.feature_set.name",
        "seq_len": "params.experiment.name",
        "model": "params.model.name",
    }

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Impacto da Imputação", "Impacto do Feature Set", "Impacto do Seq. Length", "Performance por Modelo")
    )

    traces = {
        (1, 1): px.box(df, x=dimensions["imputation"], y=PRIMARY_METRIC).data,
        (1, 2): px.box(df, x=dimensions["feature_set"], y=PRIMARY_METRIC).data,
        (2, 1): px.box(df, x=dimensions["seq_len"], y=PRIMARY_METRIC).data,
        (2, 2): px.box(df, x=dimensions["model"], y=PRIMARY_METRIC).data,
    }

    for pos, trace_data in traces.items():
        for trace in trace_data:
            fig.add_trace(trace, row=pos[0], col=pos[1])

    fig.update_layout(
        title_text="<b>Análise de Sensibilidade dos Hiperparâmetros do Experimento</b>",
        height=800,
        template="plotly_white",
        showlegend=False
    )
    fig.write_html(os.path.join(output_dir, "4_sensibilidade_boxplots.html"))
    print(" -> Gráfico 4 (Box Plots de Sensibilidade) salvo.")


def main():
    """Função principal para orquestrar a análise."""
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

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        csv_path = os.path.join(OUTPUT_DIR, "consolidated_experiment_results.csv")
        runs_df.to_csv(csv_path, index=False)
        print(f"\nResultados consolidados salvos em: {csv_path}")

        print("\n--- Gerando Visualizações ---")
        best_model_name = create_main_ranking_plot(runs_df, OUTPUT_DIR)
        create_impact_analysis_plot(runs_df, OUTPUT_DIR)
        create_detailed_analysis_for_best_model(runs_df, best_model_name, OUTPUT_DIR)
        create_sensitivity_box_plots(runs_df, OUTPUT_DIR)
        create_horizon_analysis_plot(runs_df, OUTPUT_DIR)

        print("\n--- Análise Concluída ---")
        print(f"Relatórios e gráficos salvos em: '{OUTPUT_DIR}'")

    except Exception as e:
        print(f"\nOcorreu um erro inesperado: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()