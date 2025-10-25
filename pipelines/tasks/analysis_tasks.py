import mlflow
import pandas as pd
from prefect import task, get_run_logger
from mlflow.tracking import MlflowClient
from analysis.compare_runs import (
    create_main_ranking_plot,
    create_horizon_analysis_plot,
    create_impact_analysis_plot,
    generate_markdown_summary
)
import os
@task(name="Generate TCC Report Artifact")
def generate_tcc_report_task(experiment_name: str, parent_run_id: str):
    logger = get_run_logger()
    logger.info(f"Gerando relatório para o experimento '{experiment_name}' e run pai '{parent_run_id}'.")
    client = MlflowClient()
    try:
        experiment = client.get_experiment_by_name(experiment_name)
        if not experiment:
            logger.error(f"Experimento '{experiment_name}' não encontrado.")
            return
        all_runs_df = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"tags.'mlflow.parentRunId' = '{parent_run_id}'"
        )
        if all_runs_df.empty:
            logger.warning("Nenhuma execução filha encontrada para o run pai. O relatório não pode ser gerado.")
            return
        output_dir = "analysis/outputs"
        os.makedirs(output_dir, exist_ok=True)
        create_main_ranking_plot(all_runs_df, output_dir)
        create_horizon_analysis_plot(all_runs_df, output_dir)
        create_impact_analysis_plot(all_runs_df, output_dir)
        markdown_report = generate_markdown_summary(all_runs_df)
        report_path = os.path.join(output_dir, "TCC_report.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(markdown_report)
        logger.info("Logando artefatos de análise no MLflow...")
        client.log_artifacts(parent_run_id, output_dir, artifact_path="analysis_report")
        logger.info("Relatório e gráficos da suíte de TCC gerados e logados com sucesso.")
    except Exception as e:
        logger.error(f"Falha ao gerar o relatório da suíte de TCC: {e}", exc_info=True)