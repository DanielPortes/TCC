import torch
import torch.nn as nn
import torch.optim as optim
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from abc import ABC, abstractmethod
from lightning.pytorch.loggers import MLFlowLogger
class BaseLightningModule(pl.LightningModule, ABC):
    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.gaussian_nll = nn.GaussianNLLLoss(full=True, reduction='mean')
        self._test_outputs = []
    @abstractmethod
    def predict_step(self, batch):
        pass
    def _calculate_losses_and_metrics(self, batch, step_name="train"):
        y_norm = batch["target_normalized"]
        mean_target = batch["mean_target"]
        std_target = batch["std_target"]
        means_norm, stds_norm = self.predict_step(batch)
        var_norm = stds_norm.pow(2) + 1e-6
        l1 = self.l1_loss(means_norm, y_norm)
        g_nll = self.gaussian_nll(means_norm, y_norm, var_norm)
        loss = l1 + g_nll
        means_denorm = means_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
        y_denorm = y_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
        with torch.no_grad():
            mae = torch.mean(torch.abs(means_denorm - y_denorm))
            rmse = torch.sqrt(torch.mean((means_denorm - y_denorm) ** 2))
        batch_size = y_norm.size(0)
        self.log(f"{step_name}/loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True,
                 batch_size=batch_size)
        self.log(f"{step_name}/mae", mae, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True,
                 batch_size=batch_size)
        self.log(f"{step_name}/rmse", rmse, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True,
                 batch_size=batch_size)
        return loss
    def training_step(self, batch, batch_idx):
        return self._calculate_losses_and_metrics(batch, "train")
    def validation_step(self, batch, batch_idx):
        return self._calculate_losses_and_metrics(batch, "val")
    def test_step(self, batch, batch_idx):
        y_norm = batch["target_normalized"]
        mean_target = batch["mean_target"]
        std_target = batch["std_target"]
        batch_dates = batch.get("dates", [])
        batch_estacoes = batch.get("estacao", [])
        means_norm, stds_norm = self.predict_step(batch)
        means_denorm = means_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
        stds_denorm = stds_norm * std_target.unsqueeze(1)
        y_denorm = y_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
        for i in range(y_norm.size(0)):
            item_dates = batch_dates[i] if i < len(batch_dates) else np.array([])
            self._test_outputs.append({
                "estacao": batch_estacoes[i],
                "dates": item_dates,
                "y_pred_mean": means_denorm[i].detach().cpu().numpy(),
                "y_pred_std": stds_denorm[i].detach().cpu().numpy(),
                "y_true": y_denorm[i].detach().cpu().numpy()
            })
    def on_test_start(self):
        self._test_outputs = []
    def on_test_epoch_end(self):
        if not self._test_outputs:
            print("\nAVISO: Nenhuma saída de teste foi coletada para agregação final.")
            return
        all_preds_df = pd.DataFrame()
        for item in self._test_outputs:
            temp_df = pd.DataFrame({
                'Data e Hora': item['dates'],
                'Estacao': item['estacao'],
                'y_pred': item['y_pred_mean'],
                'y_true': item['y_true']
            })
            all_preds_df = pd.concat([all_preds_df, temp_df])
        final_results_df = all_preds_df.groupby(['Data e Hora', 'Estacao']).mean().reset_index()
        y_true_overall = final_results_df['y_true'].values
        y_pred_overall = final_results_df['y_pred'].values
        mae = mean_absolute_error(y_true_overall, y_pred_overall)
        rmse = np.sqrt(mean_squared_error(y_true_overall, y_pred_overall))
        r2 = r2_score(y_true_overall, y_pred_overall)
        print("\n" + "=" * 50)
        print("         MÉTRICAS FINAIS NO CONJUNTO DE TESTE")
        print("=" * 50)
        print(f"GERAL (todas as estações):\n  - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
        print("-" * 50)
        self.log('test/overall_mae', mae, sync_dist=True)
        self.log('test/overall_rmse', rmse, sync_dist=True)
        self.log('test/overall_r2', r2, sync_dist=True)
        if self.logger and isinstance(self.logger, MLFlowLogger):
            run_id = self.logger.run_id
            try:
                predictions_path = "test_predictions.csv"
                final_results_df.to_csv(predictions_path, index=False)
                self.logger.experiment.log_artifact(run_id, predictions_path, "test_outputs")
                print(f"-> Arquivo de previsões '{predictions_path}' logado no MLflow.")
            except Exception as e:
                print(f"AVISO: Falha ao logar o artefato de previsões. Erro: {e}")
            try:
                station_to_plot = final_results_df['Estacao'].unique()[0]
                df_plot = final_results_df[final_results_df['Estacao'] == station_to_plot].sort_values(
                    'Data e Hora').head(150)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_plot['Data e Hora'],
                    y=df_plot['y_true'],
                    mode='lines+markers',
                    name='Valores Reais',
                    marker=dict(symbol='circle', size=5)
                ))
                fig.add_trace(go.Scatter(
                    x=df_plot['Data e Hora'],
                    y=df_plot['y_pred'],
                    mode='lines+markers',
                    name='Previsões',
                    marker=dict(symbol='x', size=5),
                    line=dict(dash='dash')
                ))
                fig.update_layout(
                    title=f"Previsões vs Reais no Teste - Estação {station_to_plot} (Amostra Interativa)",
                    xaxis_title="Data e Hora",
                    yaxis_title=self.hparams.get("target_col", "PM2.5"),
                    legend_title="Legenda",
                    template="plotly_white"
                )
                self.logger.experiment.log_figure(run_id, fig, "test_predictions_interactive.html")
                print("-> Gráfico interativo das previsões logado no MLflow.")
            except Exception as e:
                print(f"AVISO: Falha ao gerar/logar o gráfico interativo. Erro: {e}")
    def configure_optimizers(self):
        return optim.AdamW(self.parameters(), lr=self.hparams.lr)