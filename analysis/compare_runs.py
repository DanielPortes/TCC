import os
import mlflow
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tempfile
from pathlib import Path

MLFLOW_EXPERIMENT_NAME = "TCC_PM25_Systematic_Experiment"
PRIMARY_METRIC = "metrics.test/overall_mae"
OUTPUT_DIR = "analysis/outputs"


def fetch_all_parent_runs(experiment_id: str) -> pd.DataFrame:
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
    runs = runs[runs[PRIMARY_METRIC].notna()]
    return runs


def create_main_ranking_plot(df: pd.DataFrame, output_dir: str):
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
    fig.update_layout(template="plotly_white", xaxis={'categoryorder': 'total descending'})
    fig.write_html(os.path.join(output_dir, "1_geral_model_ranking.html"))
    print(" -> Gráfico 1 (Ranking Geral) salvo.")
    return best_runs.iloc[0]["params.model.name"]


def create_horizon_analysis_plot(df: pd.DataFrame, output_dir: str):
    print("5. Gerando gráfico de análise de erro por horizonte de previsão...")
    best_runs = df.loc[df.groupby("params.model.name")["metrics.test/overall_mae"].idxmin()].copy()
    all_horizon_data = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for _, run in best_runs.iterrows():
            run_id = run["run_id"]
            model_name = run["params.model.name"]
            try:
                artifact_path = "test_outputs/per_horizon_metrics.csv"
                local_path = mlflow.artifacts.download_artifacts(
                    run_id=run_id, artifact_path=artifact_path, dst_path=tmpdir
                )
                horizon_df = pd.read_csv(local_path)
                # Adiciona uma verificação para garantir que as novas colunas existam
                if 'mape' not in horizon_df.columns or 'rmse' not in horizon_df.columns:
                    print(
                        f" -> AVISO: O arquivo de métricas do run {run_id} ({model_name}) está desatualizado. Pulando.")
                    continue
                horizon_df["model_name"] = model_name
                all_horizon_data.append(horizon_df)
            except Exception as e:
                print(
                    f" -> AVISO: Não foi possível baixar/processar o artefato de horizonte para o run {run_id} ({model_name}). Erro: {e}")

    if not all_horizon_data:
        print(" -> Nenhum dado de horizonte encontrado. Gráfico não será gerado.")
        return

    consolidated_df = pd.concat(all_horizon_data, ignore_index=True)

    # Cria uma figura com 2 subplots empilhados verticalmente e eixos X compartilhados
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.15,
        subplot_titles=("Métricas de Erro Absoluto (MAE e RMSE)", "Erro Percentual Absoluto Médio (MAPE %)")
    )

    # Cores distintas para MAE e RMSE para clareza
    metric_styles = {
        'mae': {'color': '#1f77b4', 'line': {'dash': 'solid'}},  # Azul
        'rmse': {'color': '#ff7f0e', 'line': {'dash': 'dash'}},  # Laranja
        'mape': {'color': '#2ca02c', 'line': {'dash': 'solid'}}  # Verde
    }

    models = consolidated_df['model_name'].unique()
    for model_name in models:
        model_df = consolidated_df[consolidated_df['model_name'] == model_name]

        # Adiciona MAE ao primeiro subplot
        fig.add_trace(go.Scatter(
            x=model_df["horizon_step"], y=model_df['mae'], name=f"MAE ({model_name})",
            mode='lines+markers', legendgroup=model_name,
            line=dict(color=metric_styles['mae']['color']),
            showlegend=True
        ), row=1, col=1)

        # Adiciona RMSE ao primeiro subplot
        fig.add_trace(go.Scatter(
            x=model_df["horizon_step"], y=model_df['rmse'], name=f"RMSE ({model_name})",
            mode='lines+markers', legendgroup=model_name,
            line=dict(color=metric_styles['rmse']['color'], dash=metric_styles['rmse']['line']['dash']),
            showlegend=True
        ), row=1, col=1)

        # Adiciona MAPE ao segundo subplot
        fig.add_trace(go.Scatter(
            x=model_df["horizon_step"], y=model_df['mape'], name=f"MAPE ({model_name})",
            mode='lines+markers', legendgroup=model_name,
            line=dict(color=metric_styles['mape']['color']),
            showlegend=False  # A legenda já identifica o modelo
        ), row=2, col=1)

    # Atualiza os títulos dos eixos
    fig.update_yaxes(title_text="Valor do Erro (PM2.5)", row=1, col=1)
    fig.update_yaxes(title_text="Erro Percentual (%)", row=2, col=1)
    fig.update_xaxes(title_text="Passo de Previsão Futuro (Horizonte)", row=2, col=1)

    fig.update_layout(
        height=800,
        title_text="<b>Análise de Métricas de Erro por Horizonte de Previsão</b><br><sub>Comparação para o melhor run de cada arquitetura</sub>",
        template="plotly_white",
        legend_title_text='Métrica (Modelo)'
    )

    # Salva o arquivo HTML final
    output_path = Path(output_dir) / "5_horizon_metrics_analysis.html"
    fig.write_html(output_path)
    print(f" -> Gráfico 5 (Análise de Métricas por Horizonte) salvo em: {output_path}")


def create_impact_analysis_plot(df: pd.DataFrame, output_dir: str):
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
        height=200 + 30 * len(df_sorted)
    )
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_layout(template="plotly_white")
    fig.write_html(os.path.join(output_dir, "2_impacto_imputacao_features.html"))
    print(" -> Gráfico 2 (Impacto Imputação/Features) salvo.")


def create_detailed_analysis_for_best_model(df: pd.DataFrame, best_model_name: str, output_dir: str):
    print(f"3. Gerando análise detalhada para o melhor modelo: {best_model_name}...")
    df_best_model = df[df["params.model.name"] == best_model_name].copy()
    fig = px.bar(
        df_best_model,
        x="params.feature_set.name",
        y=PRIMARY_METRIC,
        color="params.imputation.name",
        barmode="group",
        facet_col="params.experiment.name",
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
    print("4. Gerando box plots de sensibilidade...")
    dimensions = {
        "imputation": "params.imputation.name",
        "feature_set": "params.feature_set.name",
        "seq_len": "params.experiment.name",
        "model": "params.model.name",
    }

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Impacto da Imputação", "Impacto do Feature Set", "Impacto do Seq. Length",
                        "Performance por Modelo")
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