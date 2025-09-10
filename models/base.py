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
    """
    Classe base abstrata para todos os LightningModules do projeto.
    Encapsula a lógica compartilhada de cálculo de perdas, métricas,
    passos de treino/validação/teste e otimizador.

    As classes filhas DEVEM implementar:
    1. __init__(): Chamando super().__init__() e definindo seu `self.model`.
    2. predict_step(batch): Um método que recebe um batch e retorna as
       previsões normalizadas (means_norm, stds_norm).
    """

    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.gaussian_nll = nn.GaussianNLLLoss(full=True, reduction='mean')
        self._test_outputs = []

    @abstractmethod
    def predict_step(self, batch):
        """
        Método abstrato que as classes filhas devem implementar.
        Recebe um batch e deve retornar as previsões normalizadas.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: (means_norm, stds_norm)
        """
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

        # Denormaliza para métricas interpretáveis
        means_denorm = means_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
        y_denorm = y_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)

        with torch.no_grad():
            mae = torch.mean(torch.abs(means_denorm - y_denorm))
            rmse = torch.sqrt(torch.mean((means_denorm - y_denorm) ** 2))

        self.log(f"{step_name}/loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True,
                 batch_size=y_norm.size(0))
        self.log(f"{step_name}/mae", mae, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True,
                 batch_size=y_norm.size(0))
        self.log(f"{step_name}/rmse", rmse, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True,
                 batch_size=y_norm.size(0))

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

        # 1. Agrega todas as previsões em um único DataFrame
        all_preds_df = pd.DataFrame()
        for item in self._test_outputs:
            temp_df = pd.DataFrame({
                'Data e Hora': item['dates'],
                'Estacao': item['estacao'],
                'y_pred': item['y_pred_mean'],
                'y_true': item['y_true']
            })
            all_preds_df = pd.concat([all_preds_df, temp_df])

        # Agrupa para o caso de haver previsões sobrepostas para a mesma data/estação
        final_results_df = all_preds_df.groupby(['Data e Hora', 'Estacao']).mean().reset_index()

        # 2. Calcula as métricas gerais
        y_true_overall = final_results_df['y_true'].values
        y_pred_overall = final_results_df['y_pred'].values
        mae = mean_absolute_error(y_true_overall, y_pred_overall)
        rmse = np.sqrt(mean_squared_error(y_true_overall, y_pred_overall))
        r2 = r2_score(y_true_overall, y_pred_overall)

        # 3. Imprime as métricas no console
        print("\n" + "=" * 50)
        print("         MÉTRICAS FINAIS NO CONJUNTO DE TESTE")
        print("=" * 50)
        print(f"GERAL (todas as estações):\n  - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
        print("-" * 50)

        # 4. Loga as métricas no MLflow (usando self.log, a forma padrão do Lightning)
        self.log('test/overall_mae', mae, sync_dist=True)
        self.log('test/overall_rmse', rmse, sync_dist=True)
        self.log('test/overall_r2', r2, sync_dist=True)

        # 5. Verifica se o logger é o MLFlowLogger para logar artefatos
        if self.logger and isinstance(self.logger, MLFlowLogger):
            run_id = self.logger.run_id

            # 5.1. Salva e loga o CSV de previsões (sem alterações)
            try:
                predictions_path = "test_predictions.csv"
                final_results_df.to_csv(predictions_path, index=False)
                self.logger.experiment.log_artifact(run_id, predictions_path, "test_outputs")
                print(f"-> Arquivo de previsões '{predictions_path}' logado no MLflow.")
            except Exception as e:
                print(f"AVISO: Falha ao logar o artefato de previsões. Erro: {e}")

            # 5.2. Gera e loga um GRÁFICO INTERATIVO com Plotly
            try:
                station_to_plot = final_results_df['Estacao'].unique()[0]
                df_plot = final_results_df[final_results_df['Estacao'] == station_to_plot].sort_values(
                    'Data e Hora').head(150)

                # Cria a figura interativa
                fig = go.Figure()

                # Adiciona a linha de valores reais
                fig.add_trace(go.Scatter(
                    x=df_plot['Data e Hora'],
                    y=df_plot['y_true'],
                    mode='lines+markers',
                    name='Valores Reais',
                    marker=dict(symbol='circle', size=5)
                ))

                # Adiciona a linha de previsões
                fig.add_trace(go.Scatter(
                    x=df_plot['Data e Hora'],
                    y=df_plot['y_pred'],
                    mode='lines+markers',
                    name='Previsões',
                    marker=dict(symbol='x', size=5),
                    line=dict(dash='dash')
                ))

                # Customiza o layout
                fig.update_layout(
                    title=f"Previsões vs Reais no Teste - Estação {station_to_plot} (Amostra Interativa)",
                    xaxis_title="Data e Hora",
                    yaxis_title=self.hparams.get("target_col", "PM2.5"),
                    legend_title="Legenda",
                    template="plotly_white"  # Um tema limpo
                )

                # Loga a figura do Plotly no MLflow
                self.logger.experiment.log_figure(run_id, fig, "test_predictions_interactive.html")
                print("-> Gráfico interativo das previsões logado no MLflow.")

            except Exception as e:
                print(f"AVISO: Falha ao gerar/logar o gráfico interativo. Erro: {e}")


    def configure_optimizers(self):
        return optim.AdamW(self.parameters(), lr=self.hparams.lr)