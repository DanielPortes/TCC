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
import matplotlib.pyplot as plt
import os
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
                'y_pred_std': item['y_pred_std'],
                'y_true': item['y_true']
            })
            all_preds_df = pd.concat([all_preds_df, temp_df])
        final_results_df = all_preds_df.groupby(['Data e Hora', 'Estacao']).mean().reset_index()
        if self.logger and isinstance(self.logger, MLFlowLogger) and not final_results_df.empty:
            run_id = self.logger.run_id
            try:
                predictions_path = "test_predictions.csv"
                final_results_df.to_csv(predictions_path, index=False)
                self.logger.experiment.log_artifact(run_id, predictions_path, "test_outputs")
                os.remove(predictions_path)
            except Exception as e:
                print(f"AVISO: Falha ao logar o artefato de previsões. Erro: {e}")
        y_true_overall = final_results_df['y_true'].values
        y_pred_overall = final_results_df['y_pred'].values.clip(min=0)
        mae_overall = mean_absolute_error(y_true_overall, y_pred_overall)
        rmse_overall = np.sqrt(mean_squared_error(y_true_overall, y_pred_overall))
        r2_overall = r2_score(y_true_overall, y_pred_overall)
        mbe_overall = np.mean(y_pred_overall - y_true_overall)  # Mean Bias Error

        self.log('test/overall_mae', mae_overall, sync_dist=True)
        self.log('test/overall_rmse', rmse_overall, sync_dist=True)
        self.log('test/overall_r2', r2_overall, sync_dist=True)
        self.log('test/overall_mbe', mbe_overall, sync_dist=True)  # Detecta viés (super/subestimação)

        # Métricas por estação (Piratininga vs Cascata)
        for station in final_results_df['Estacao'].unique():
            station_data = final_results_df[final_results_df['Estacao'] == station]
            y_true_station = station_data['y_true'].values
            y_pred_station = station_data['y_pred'].values.clip(min=0)

            mae_station = mean_absolute_error(y_true_station, y_pred_station)
            rmse_station = np.sqrt(mean_squared_error(y_true_station, y_pred_station))
            r2_station = r2_score(y_true_station, y_pred_station)
            mbe_station = np.mean(y_pred_station - y_true_station)

            self.log(f'test/{station}_mae', mae_station, sync_dist=True)
            self.log(f'test/{station}_rmse', rmse_station, sync_dist=True)
            self.log(f'test/{station}_r2', r2_station, sync_dist=True)
            self.log(f'test/{station}_mbe', mbe_station, sync_dist=True)
        all_y_true = np.array([item['y_true'] for item in self._test_outputs])
        all_y_pred = np.array([item['y_pred_mean'] for item in self._test_outputs])
        if all_y_true.ndim == 2 and all_y_true.shape[0] > 0:
            epsilon = 1e-8
            absolute_errors = np.abs(all_y_true - all_y_pred)
            squared_errors = np.square(all_y_true - all_y_pred)
            mae_per_horizon = np.mean(absolute_errors, axis=0)
            rmse_per_horizon = np.sqrt(np.mean(squared_errors, axis=0))
            mape_per_horizon = np.mean(absolute_errors / (np.abs(all_y_true) + epsilon), axis=0) * 100
            horizon_df = pd.DataFrame({
                'horizon_step': np.arange(1, len(mae_per_horizon) + 1),
                'mae': mae_per_horizon, 'mape': mape_per_horizon, 'rmse': rmse_per_horizon,
            })
            if self.logger and isinstance(self.logger, MLFlowLogger):
                try:
                    path = "per_horizon_metrics.csv"
                    horizon_df.to_csv(path, index=False)
                    self.logger.experiment.log_artifact(run_id, path, "test_outputs")
                    os.remove(path)
                except Exception as e:
                    print(f"AVISO: Falha ao logar o artefato de métricas por horizonte. Erro: {e}")
        if hasattr(self, 'test_attention_weights') and self.test_attention_weights:
            try:
                num_samples = len(self._test_outputs)
                if len(self.test_attention_weights) == num_samples:
                    all_attentions = torch.stack(self.test_attention_weights)
                    errors = [np.mean(np.abs(item['y_true'] - item['y_pred_mean'])) for item in self._test_outputs]
                    best_case_idx = np.argmin(errors)
                    worst_case_idx = np.argmax(errors)
                    self._plot_attention_heatmap(all_attentions[best_case_idx].numpy(), "Melhor Caso", "attention_heatmap_best_case.png")
                    self._plot_attention_heatmap(all_attentions[worst_case_idx].numpy(), "Pior Caso", "attention_heatmap_worst_case.png")
            except Exception as e:
                print(f"AVISO: Falha ao gerar gráficos de atenção. Erro: {e}")
    def _plot_attention_heatmap(self, attention_matrix, title, filename):
        if self.logger and isinstance(self.logger, MLFlowLogger):
            fig, ax = plt.subplots(figsize=(10, 6))
            cax = ax.matshow(attention_matrix, cmap='viridis', aspect='auto')
            fig.colorbar(cax)
            ax.set_xlabel("Passos de Tempo da Entrada (Encoder)")
            ax.set_ylabel("Passos de Tempo da Saída (Decoder)")
            ax.set_title(f"Pesos de Atenção - {title}")
            plt.tight_layout()
            run_id = self.logger.run_id
            self.logger.experiment.log_figure(run_id, fig, filename)
            plt.close(fig)
    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.get("weight_decay", 0.0))
        scheduler_cfg = self.hparams.get("scheduler", {"enabled": False})
        if not scheduler_cfg.get("enabled", False) or self.trainer.max_epochs is None:
            return optimizer
        warmup_epochs = scheduler_cfg.get("warmup_epochs", 5)
        max_epochs = self.trainer.max_epochs
        if warmup_epochs >= max_epochs: return optimizer
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-5, end_factor=1.0, total_iters=warmup_epochs)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs - warmup_epochs, eta_min=self.hparams.lr * 0.01)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1}}