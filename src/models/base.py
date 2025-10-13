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
        print("\n" + "=" * 50)
        print("         MÉTRICAS FINAIS NO CONJUNTO DE TESTE (POR ESTAÇÃO)")
        print("=" * 50)
        run_id = self.logger.run_id if self.logger else None
        for estacao in sorted(final_results_df['Estacao'].unique()):
            df_estacao = final_results_df[final_results_df['Estacao'] == estacao]
            y_true_station = df_estacao['y_true'].values
            # CORREÇÃO AQUI: usar min=0 para array NumPy
            y_pred_station = df_estacao['y_pred'].values.clip(min=0)
            mae_station = mean_absolute_error(y_true_station, y_pred_station)
            rmse_station = np.sqrt(mean_squared_error(y_true_station, y_pred_station))
            r2_station = r2_score(y_true_station, y_pred_station)
            print(f"ESTAÇÃO '{estacao}':\n  - MAE: {mae_station:.4f}, RMSE: {rmse_station:.4f}, R²: {r2_station:.4f}")
            self.log(f'test/{estacao}_mae', mae_station, sync_dist=True)
            self.log(f'test/{estacao}_rmse', rmse_station, sync_dist=True)
            self.log(f'test/{estacao}_r2', r2_station, sync_dist=True)
            if self.logger and isinstance(self.logger, MLFlowLogger):
                try:
                    predictions_path = f"test_predictions_{estacao}.csv"
                    df_estacao.to_csv(predictions_path, index=False)
                    artifact_subdir = f"test_outputs/{estacao}"
                    self.logger.experiment.log_artifact(run_id, predictions_path, artifact_subdir)
                    print(f"-> Arquivo de previsões '{predictions_path}' logado no MLflow em '{artifact_subdir}'.")
                    os.remove(predictions_path)
                except Exception as e:
                    print(f"AVISO: Falha ao logar o artefato de previsões para {estacao}. Erro: {e}")
                try:
                    df_plot = df_estacao.sort_values(by='Data e Hora').head(150)
                    if not df_plot.empty:
                        fig = go.Figure()
                        y_upper = df_plot['y_pred'] + 2 * df_plot['y_pred_std']
                        # NÃO ALTERAR AQUI: .clip() está em uma Série Pandas, 'lower' está correto
                        y_lower = (df_plot['y_pred'] - 2 * df_plot['y_pred_std']).clip(lower=0)
                        fig.add_trace(go.Scatter(
                            x=pd.concat([df_plot['Data e Hora'], df_plot['Data e Hora'][::-1]]),
                            y=pd.concat([y_upper, y_lower[::-1]]),
                            fill='toself', fillcolor='rgba(255,165,0,0.2)',
                            line=dict(color='rgba(255,255,255,0)'),
                            hoverinfo="skip", name='Intervalo de Confiança'
                        ))
                        fig.add_trace(go.Scatter(
                            x=df_plot['Data e Hora'], y=df_plot['y_true'], mode='lines',
                            name='Valores Reais', line=dict(color='royalblue')
                        ))
                        fig.add_trace(go.Scatter(
                            x=df_plot['Data e Hora'], y=df_plot['y_pred'], mode='lines',
                            name='Previsões (Média)', line=dict(color='darkorange', dash='dash')
                        ))
                        fig.update_layout(
                            title=f"Previsões vs Reais no Teste - Estação {estacao} (Amostra)",
                            xaxis_title="Data e Hora", yaxis_title=self.hparams.get("target_col", "PM2.5"),
                            legend_title="Legenda", template="plotly_white"
                        )
                        figure_name = f"test_predictions_interactive_{estacao}.html"
                        self.logger.experiment.log_figure(run_id, fig, figure_name)
                        print(f"-> Gráfico interativo das previsões para '{estacao}' logado no MLflow.")
                except Exception as e:
                    print(f"AVISO: Falha ao gerar/logar o gráfico interativo para {estacao}. Erro: {e}")
        print("=" * 50)
        if not final_results_df.empty:
            print("         MÉTRICAS FINAIS NO CONJUNTO DE TESTE (AGREGADO)")
            print("=" * 50)
            y_true_overall = final_results_df['y_true'].values
            # CORREÇÃO AQUI: usar min=0 para array NumPy
            y_pred_overall = final_results_df['y_pred'].values.clip(min=0)
            mae_overall = mean_absolute_error(y_true_overall, y_pred_overall)
            rmse_overall = np.sqrt(mean_squared_error(y_true_overall, y_pred_overall))
            r2_overall = r2_score(y_true_overall, y_pred_overall)
            print(
                f"GERAL (TODAS ESTAÇÕES):\n  - MAE: {mae_overall:.4f}, RMSE: {rmse_overall:.4f}, R²: {r2_overall:.4f}")
            self.log('test/overall_mae', mae_overall, sync_dist=True)
            self.log('test/overall_rmse', rmse_overall, sync_dist=True)
            self.log('test/overall_r2', r2_overall, sync_dist=True)
            print("=" * 50)
            if not final_results_df.empty:
                print("         ANÁLISE DE ERRO POR HORIZONTE DE PREVISÃO")
                print("=" * 50)
                all_y_true = np.array([item['y_true'] for item in self._test_outputs])
                all_y_pred = np.array([item['y_pred_mean'] for item in self._test_outputs])
                if all_y_true.ndim == 2 and all_y_true.shape[0] > 0:
                    epsilon = 1e-8
                    absolute_errors = np.abs(all_y_true - all_y_pred)
                    squared_errors = np.square(all_y_true - all_y_pred)
                    mae_per_horizon = np.mean(absolute_errors, axis=0)
                    rmse_per_horizon = np.sqrt(np.mean(squared_errors, axis=0))
                    mape_per_horizon = np.mean(absolute_errors / (np.abs(all_y_true) + epsilon), axis=0) * 100
                    r2_per_horizon = [r2_score(all_y_true[:, i], all_y_pred[:, i]) for i in range(all_y_true.shape[1])]
                    horizon_metrics = {}
                    print("  - Horizon -> MAE / MAPE / RMSE / R²")
                    for i in range(len(mae_per_horizon)):
                        step = i + 1
                        mae = mae_per_horizon[i]
                        mape = mape_per_horizon[i]
                        rmse = rmse_per_horizon[i]
                        r2 = r2_per_horizon[i]
                        print(f"  - t+{step} -> {mae:.4f} / {mape:.2f}% / {rmse:.4f} / {r2:.4f}")
                        horizon_metrics[f'test/mae_horizon_{step}'] = mae
                        horizon_metrics[f'test/mape_horizon_{step}'] = mape
                        horizon_metrics[f'test/rmse_horizon_{step}'] = rmse
                        horizon_metrics[f'test/r2_horizon_{step}'] = r2
                    self.log_dict(horizon_metrics, sync_dist=True)
                    if self.logger and isinstance(self.logger, MLFlowLogger):
                        horizon_df = pd.DataFrame({
                            'horizon_step': np.arange(1, len(mae_per_horizon) + 1),
                            'mae': mae_per_horizon,
                            'mape': mape_per_horizon,
                            'rmse': rmse_per_horizon,
                            'r2': r2_per_horizon
                        })
                        try:
                            horizon_metrics_path = "per_horizon_metrics.csv"
                            horizon_df.to_csv(horizon_metrics_path, index=False)
                            self.logger.experiment.log_artifact(run_id, horizon_metrics_path, "test_outputs")
                            print(f"-> Métricas por horizonte salvas em '{horizon_metrics_path}' e logadas no MLflow.")
                            os.remove(horizon_metrics_path)
                        except Exception as e:
                            print(f"AVISO: Falha ao logar o artefato de métricas por horizonte. Erro: {e}")
                print("=" * 50)
        if hasattr(self, 'test_attention_weights') and self.test_attention_weights:
            print("-> Gerando gráficos de análise de atenção...")
            try:
                num_samples = len(self._test_outputs)
                if len(self.test_attention_weights) == num_samples:
                    all_attentions = torch.stack(self.test_attention_weights)
                    errors = [np.mean(np.abs(item['y_true'] - item['y_pred_mean'])) for item in self._test_outputs]
                    best_case_idx = np.argmin(errors)
                    worst_case_idx = np.argmax(errors)
                    self._plot_attention_heatmap(all_attentions[best_case_idx].numpy(), "Melhor Caso de Previsão",
                                                 "attention_heatmap_best_case.png")
                    self._plot_attention_heatmap(all_attentions[worst_case_idx].numpy(), "Pior Caso de Previsão",
                                                 "attention_heatmap_worst_case.png")
                else:
                    print(
                        f"AVISO: Incompatibilidade no número de pesos de atenção. Esperado: {num_samples}, Encontrado: {len(self.test_attention_weights)}. Gráficos de atenção não serão gerados.")
            except Exception as e:
                print(f"AVISO: Falha ao gerar gráficos de atenção. Erro: {e}")
    def _plot_attention_heatmap(self, attention_matrix, title, filename):
        if self.logger:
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
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.get("weight_decay", 0.0)
        )
        if not self.hparams.get("enabled", False):
            return optimizer
        if self.trainer.max_epochs is None:
            return optimizer
        warmup_epochs = self.hparams.get("warmup_epochs", 5)
        max_epochs = self.trainer.max_epochs
        if warmup_epochs >= max_epochs:
            return optimizer
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1e-5,
            end_factor=1.0,
            total_iters=warmup_epochs
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs - warmup_epochs,
            eta_min=self.hparams.lr * 0.01
        )
        sequential_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs]
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": sequential_scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }