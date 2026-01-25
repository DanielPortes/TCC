import mlflow
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_delta():
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("TCC_Ablation_New_Step1_Delta")
    if not experiment:
        print("Experimento não encontrado no MLflow.")
        return

    runs = client.search_runs(experiment.experiment_id)
    
    results = []
    for run in runs:
        res_learning = run.data.params.get("model.residual_learning", "unknown")
        # Buscar metricas de MAE por horizonte (H1, H6, H12, H24)
        metrics = run.data.metrics
        for h in [1, 6, 12, 24]:
            m_name = f"test/horizon_{h}_mae"
            if m_name in metrics:
                results.append({
                    "Residual (Delta)": res_learning,
                    "Horizon": h,
                    "MAE": metrics[m_name]
                })

    df = pd.DataFrame(results)
    if df.empty:
        print("Nenhum resultado encontrado.")
        return

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="Horizon", y="MAE", hue="Residual (Delta)", marker="o")
    plt.title("Impacto da Predição Residual (Delta) vs Absoluta")
    plt.grid(True, linestyle="--", alpha=0.7)
    
    output_path = "results/ablation/step1_delta_impact.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    print(f"Gráfico salvo em {output_path}")

if __name__ == "__main__":
    analyze_delta()
