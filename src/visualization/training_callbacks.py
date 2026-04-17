# src/visualization/training_callbacks.py
"""
Callbacks do Lightning para geração de gráficos durante treinamento.

Este módulo contém callbacks que coletam métricas durante o treino
e geram visualizações no final, sem impactar a performance do treino.
"""

from typing import Dict, List, Optional
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import MLFlowLogger

from src.visualization.kaleido_runtime import ensure_kaleido_runtime


class LearningCurveCallback(Callback):
    """
    Callback que coleta métricas por época e gera curvas de aprendizado no final.

    As métricas são coletadas em memória (overhead mínimo: ~100 bytes/época)
    e o gráfico é gerado apenas uma vez no final do treinamento.

    Gráficos gerados:
    - Loss (treino vs validação)
    - MAE (treino vs validação)
    - Learning rate schedule (se aplicável)
    """

    COLORS = {
        "train": "#3498db",
        "val": "#e74c3c",
        "lr": "#2ecc71",
    }

    def __init__(self):
        super().__init__()
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.train_maes: List[float] = []
        self.val_maes: List[float] = []
        self.learning_rates: List[float] = []
        self.epochs: List[int] = []

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Coleta métricas de treino no final de cada época."""
        metrics = trainer.callback_metrics

        epoch = trainer.current_epoch
        self.epochs.append(epoch)

        # Loss
        train_loss = metrics.get("train/loss")
        if train_loss is not None:
            self.train_losses.append(float(train_loss))

        # MAE
        train_mae = metrics.get("train/mae")
        if train_mae is not None:
            self.train_maes.append(float(train_mae))

        # Learning rate
        if trainer.optimizers:
            lr = trainer.optimizers[0].param_groups[0]["lr"]
            self.learning_rates.append(lr)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Coleta métricas de validação no final de cada época."""
        metrics = trainer.callback_metrics

        # Loss
        val_loss = metrics.get("val/loss")
        if val_loss is not None:
            self.val_losses.append(float(val_loss))

        # MAE
        val_mae = metrics.get("val/mae")
        if val_mae is not None:
            self.val_maes.append(float(val_mae))

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Gera curvas de aprendizado no final do treinamento."""
        if not self.epochs:
            return

        # Verificar se temos logger MLflow
        logger = trainer.logger
        if not isinstance(logger, MLFlowLogger):
            print("AVISO: LearningCurveCallback requer MLFlowLogger para salvar gráficos.")
            return

        try:
            self._generate_learning_curves(logger)
        except Exception as e:
            print(f"AVISO: Falha ao gerar curvas de aprendizado: {e}")

    def _generate_learning_curves(self, logger: MLFlowLogger) -> None:
        """Gera e salva os gráficos de curvas de aprendizado."""
        import os

        # Determinar número de subplots
        has_mae = len(self.train_maes) > 0 or len(self.val_maes) > 0
        has_lr = len(self.learning_rates) > 0

        n_cols = 1 + int(has_mae) + int(has_lr)
        subplot_titles = ["Loss"]
        if has_mae:
            subplot_titles.append("MAE")
        if has_lr:
            subplot_titles.append("Learning Rate")

        fig = make_subplots(
            rows=1, cols=n_cols,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.1,
        )

        col_idx = 1

        # 1. Loss
        if self.train_losses:
            fig.add_trace(
                go.Scatter(
                    x=self.epochs[:len(self.train_losses)],
                    y=self.train_losses,
                    mode="lines",
                    name="Treino",
                    line={"color": self.COLORS["train"], "width": 2},
                    legendgroup="loss",
                ),
                row=1, col=col_idx,
            )
        if self.val_losses:
            fig.add_trace(
                go.Scatter(
                    x=self.epochs[:len(self.val_losses)],
                    y=self.val_losses,
                    mode="lines",
                    name="Validação",
                    line={"color": self.COLORS["val"], "width": 2},
                    legendgroup="loss",
                ),
                row=1, col=col_idx,
            )
        fig.update_xaxes(title_text="Época", row=1, col=col_idx)
        fig.update_yaxes(title_text="Loss", row=1, col=col_idx)
        col_idx += 1

        # 2. MAE
        if has_mae:
            if self.train_maes:
                fig.add_trace(
                    go.Scatter(
                        x=self.epochs[:len(self.train_maes)],
                        y=self.train_maes,
                        mode="lines",
                        name="Treino",
                        line={"color": self.COLORS["train"], "width": 2},
                        legendgroup="mae",
                        showlegend=False,
                    ),
                    row=1, col=col_idx,
                )
            if self.val_maes:
                fig.add_trace(
                    go.Scatter(
                        x=self.epochs[:len(self.val_maes)],
                        y=self.val_maes,
                        mode="lines",
                        name="Validação",
                        line={"color": self.COLORS["val"], "width": 2},
                        legendgroup="mae",
                        showlegend=False,
                    ),
                    row=1, col=col_idx,
                )
            fig.update_xaxes(title_text="Época", row=1, col=col_idx)
            fig.update_yaxes(title_text="MAE (μg/m³)", row=1, col=col_idx)
            col_idx += 1

        # 3. Learning Rate
        if has_lr:
            fig.add_trace(
                go.Scatter(
                    x=self.epochs[:len(self.learning_rates)],
                    y=self.learning_rates,
                    mode="lines",
                    name="LR",
                    line={"color": self.COLORS["lr"], "width": 2},
                    showlegend=False,
                ),
                row=1, col=col_idx,
            )
            fig.update_xaxes(title_text="Época", row=1, col=col_idx)
            fig.update_yaxes(title_text="Learning Rate", type="log", row=1, col=col_idx)

        fig.update_layout(
            title="Curvas de Aprendizado",
            template="plotly_white",
            font={"family": "Arial, sans-serif", "size": 12},
            height=400,
            width=350 * n_cols,
            legend={"yanchor": "top", "y": 0.99, "xanchor": "left", "x": 0.01},
        )

        # Salvar
        run_id = logger.run_id

        html_path = "learning_curves.html"
        fig.write_html(html_path)
        logger.experiment.log_artifact(run_id, html_path, "plots")
        os.remove(html_path)

        png_path = "learning_curves.png"
        ensure_kaleido_runtime()
        fig.write_image(png_path, scale=2)
        logger.experiment.log_artifact(run_id, png_path, "plots")
        os.remove(png_path)

        print(f"✓ Curvas de aprendizado salvas ({len(self.epochs)} épocas)")
