import os
import mlflow
import pandas as pd
import plotly.express as px
import tempfile

PRIMARY_METRIC = "metrics.test/overall_mae"


def fetch_all_child_runs(experiment_id: str, parent_run_id: str) -> pd.DataFrame:
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.'mlflow.parentRunId' = '{parent_run_id}'"
    )
    if runs.empty: return pd.DataFrame()
    runs["runName"] = runs["tags.mlflow.runName"]
    runs = runs[runs[PRIMARY_METRIC].notna()]
    return runs


def create_main_ranking_plot(df: pd.DataFrame, output_dir: str):
    if df.empty or PRIMARY_METRIC not in df.columns:
        return
    df = df[df[PRIMARY_METRIC].notna()].copy()
    if df.empty or "params.model.name" not in df.columns:
        return
    best_runs = df.loc[df.groupby("params.model.name")[PRIMARY_METRIC].idxmin()]
    best_runs = best_runs.sort_values(PRIMARY_METRIC, ascending=True)
    fig = px.bar(best_runs, x="params.model.name", y=PRIMARY_METRIC, color="params.feature_set.name",
                 title="<b>Melhor Performance por Arquitetura de Modelo</b>", text_auto='.4f')
    fig.write_html(os.path.join(output_dir, "1_geral_model_ranking.html"))


def create_horizon_analysis_plot(df: pd.DataFrame, output_dir: str):
    if df.empty or PRIMARY_METRIC not in df.columns:
        return
    df = df[df[PRIMARY_METRIC].notna()].copy()
    if df.empty or "params.model.name" not in df.columns:
        return
    best_runs = df.loc[df.groupby("params.model.name")[PRIMARY_METRIC].idxmin()].copy()
    all_horizon_data = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for _, run in best_runs.iterrows():
            try:
                local_path = mlflow.artifacts.download_artifacts(
                    run_id=run["run_id"], artifact_path="test_outputs/per_horizon_metrics.csv", dst_path=tmpdir
                )
                horizon_df = pd.read_csv(local_path)
                horizon_df["model_name"] = run["params.model.name"]
                all_horizon_data.append(horizon_df)
            except Exception:
                continue
    if not all_horizon_data: return
    consolidated_df = pd.concat(all_horizon_data, ignore_index=True)
    fig = px.line(consolidated_df, x="horizon_step", y="mae", color="model_name", markers=True,
                  title="<b>Análise de MAE por Horizonte de Previsão</b>")
    fig.write_html(os.path.join(output_dir, "2_horizon_mae_analysis.html"))


def create_impact_analysis_plot(df: pd.DataFrame, output_dir: str):
    if df.empty or PRIMARY_METRIC not in df.columns:
        return
    df = df[df[PRIMARY_METRIC].notna()].copy()
    if df.empty:
        return
    fig = px.box(df, x="params.feature_set.name", y=PRIMARY_METRIC, color="params.model.name",
                 title="<b>Impacto do Feature Set na Performance por Modelo</b>")
    fig.write_html(os.path.join(output_dir, "3_impacto_features.html"))


def generate_markdown_summary(df: pd.DataFrame) -> str:
    if df.empty or PRIMARY_METRIC not in df.columns:
        return "# Relatório de Ablação TCC\n\nNenhum resultado válido encontrado."
    df = df[df[PRIMARY_METRIC].notna()].copy()
    if df.empty:
        return "# Relatório de Ablação TCC\n\nNenhum resultado válido encontrado."
    df_sorted = df.sort_values(PRIMARY_METRIC, ascending=True)
    required_cols = ["runName", "params.model.name", "params.feature_set.name", "params.normalization.strategy",
                     PRIMARY_METRIC]
    for col in required_cols:
        if col not in df_sorted.columns:
            df_sorted[col] = pd.NA
    best_run = df_sorted.iloc[0]
    run_name = best_run.get("runName") or best_run.get("tags.mlflow.runName") or best_run.get("run_id")
    best_mae = best_run.get(PRIMARY_METRIC)
    best_mae_display = f"{best_mae:.4f}" if pd.notna(best_mae) else "N/A"
    md = f"# Relatório de Ablação TCC\n\n"
    md += f"## 🏆 **Melhor Configuração**\n"
    md += f"- **Run Name:** `{run_name}`\n"
    md += f"- **MAE de Teste:** **{best_mae_display}**\n\n"
    md += "## Análise de Impacto dos Fatores\n\n"
    # Impacto do Feature Set
    fs_col = "params.feature_set.name"
    md += "### 1. Impacto do Conjunto de Features (MAE Médio)\n"
    if fs_col in df.columns and df[fs_col].notna().any():
        fs_impact = df.groupby(fs_col)[PRIMARY_METRIC].mean().sort_values()
        md += fs_impact.to_markdown() + "\n\n"
    else:
        md += "_Sem dados de feature set para análise._\n\n"
    # Impacto do Modelo
    model_col = "params.model.name"
    md += "### 2. Impacto da Arquitetura do Modelo (MAE Médio)\n"
    if model_col in df.columns and df[model_col].notna().any():
        model_impact = df.groupby(model_col)[PRIMARY_METRIC].mean().sort_values()
        md += model_impact.to_markdown() + "\n\n"
    else:
        md += "_Sem dados de modelo para análise._\n\n"
    # Tabela de Ranking Geral
    cols_to_show = ["runName", "params.model.name", "params.feature_set.name", "params.normalization.strategy",
                    PRIMARY_METRIC]
    report_table = df_sorted[cols_to_show].copy()
    report_table[PRIMARY_METRIC] = (
        pd.to_numeric(report_table[PRIMARY_METRIC], errors="coerce")
        .apply(lambda x: f"{x:.4f}" if pd.notna(x) else "-")
    )
    report_table.fillna("-", inplace=True)
    report_table = report_table.rename(columns={
        "runName": "Configuração", "params.model.name": "Modelo", "params.feature_set.name": "Features",
        "params.normalization.strategy": "Normalização", PRIMARY_METRIC: "MAE Teste"
    })
    md += "## 🏆 Ranking Geral de Configurações\n"
    md += report_table.to_markdown(index=False)
    return md
