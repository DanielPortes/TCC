# File: models/lstm_recursive.py

import torch
import torch.nn as nn
from .base import BaseLightningModule


class RecursiveLSTM(nn.Module):
    """
    A arquitetura LSTM principal.
    Recebe uma sequência e produz a previsão para o próximo passo,
    junto com os estados ocultos para a próxima iteração.
    """

    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        # A camada de saída produz 2 valores: a média e a log-variância da previsão
        self.output_layer = nn.Linear(hidden_dim, 2)

    def forward(self, x, hidden_cell=None):
        """
        Executa um passo do LSTM.

        Args:
            x (torch.Tensor): Tensor de entrada com shape [batch_size, seq_len, input_dim].
            hidden_cell (tuple, optional): Tupla (hidden_state, cell_state) do passo anterior.

        Returns:
            tuple: (mean, logvar, (hidden, cell)) para o próximo passo.
        """
        x_norm = self.layernorm(x)
        lstm_out, (hidden, cell) = self.lstm(x_norm, hidden_cell)

        # Usamos apenas a saída do último passo da sequência para prever o próximo
        last_time_step_out = lstm_out[:, -1, :]

        output = self.output_layer(last_time_step_out)
        mean = output[:, 0]
        logvar = output[:, 1]

        return mean, logvar, (hidden, cell)


class RecursiveLSTMLightningModule(BaseLightningModule):
    """
    Módulo Lightning para o modelo LSTM Recursivo.
    Herda a lógica de treino, validação e teste da BaseLightningModule
    e implementa apenas a lógica de previsão específica deste modelo.
    """

    def __init__(self, input_dim, hidden_dim, num_layers, dropout, lr, out_seq_len, target_idx_in_numeric, **kwargs):
        # Chama o __init__ da classe base (que define as funções de perda, etc.)
        super().__init__()
        # Salva todos os hiperparâmetros (input_dim, hidden_dim, etc.) em self.hparams
        self.save_hyperparameters()

        # Instancia o modelo nn.Module
        self.model = RecursiveLSTM(
            input_dim=self.hparams.input_dim,
            hidden_dim=self.hparams.hidden_dim,
            num_layers=self.hparams.num_layers,
            dropout=self.hparams.dropout
        )

    def predict_step(self, batch):
        """
        Implementa a lógica de previsão recursiva, conforme exigido pela classe base.
        """
        x_initial_input = batch["input"]

        # Inicializa a janela de entrada e os estados ocultos
        current_input_window = x_initial_input.clone()
        hidden, cell = None, None  # LSTM lida com estado inicial nulo

        predictions_norm = []
        logvars_norm = []

        # Loop recursivo para gerar a sequência de saída
        for t in range(self.hparams.out_seq_len):
            # 1. Prever o próximo passo
            mean_norm_t, logvar_norm_t, (hidden, cell) = self.model(
                current_input_window, (hidden, cell)
            )

            predictions_norm.append(mean_norm_t)
            logvars_norm.append(logvar_norm_t)

            # 2. Preparar a entrada para o próximo passo (se não for o último)
            if t < self.hparams.out_seq_len - 1:
                # Remove o passo mais antigo da janela
                next_input_features = current_input_window[:, 1:, :]

                # Cria um novo último passo baseado no anterior
                new_last_step = current_input_window[:, -1:, :].clone()

                # Atualiza a feature alvo no novo último passo com a previsão que acabamos de fazer.
                # .detach() é crucial para evitar que o gradiente flua por este caminho.
                new_last_step[:, 0, self.hparams.target_idx_in_numeric] = mean_norm_t.detach()

                # Concatena para formar a nova janela de entrada
                current_input_window = torch.cat([next_input_features, new_last_step], dim=1)

        # Empilha as previsões de cada passo em um único tensor
        means_norm = torch.stack(predictions_norm, dim=1)
        stds_norm = torch.sqrt(torch.exp(torch.stack(logvars_norm, dim=1)))

        return means_norm, stds_norm