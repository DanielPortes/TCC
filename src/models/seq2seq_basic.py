"""
Modelo 2: Encoder-Decoder Básico Probabilístico (Sem Atenção, Sem Scheduled Sampling)

Este módulo define uma arquitetura Seq2Seq padrão com um encoder e um decoder
baseados em LSTM. O encoder resume a sequência de entrada em um vetor de contexto
(estados ocultos e de célula), que é usado para inicializar o decoder.
O decoder então gera a sequência de saída passo a passo.

A classe LightningModule herda de BaseLightningModule, reutilizando a lógica
de treinamento, validação, teste e cálculo de métricas.
"""

import torch
import torch.nn as nn
from .base import BaseLightningModule
import torch.nn.functional as F

# ----------------------------------------
# Componentes do Modelo (nn.Module)
# ----------------------------------------

class Encoder(nn.Module):
    """
    Encoder LSTM que processa a sequência de entrada e retorna seus estados finais.
    """

    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Tensor de entrada com shape [batch_size, seq_len, input_dim].
        Returns:
            tuple[torch.Tensor, torch.Tensor]: Estados (hidden, cell) finais do LSTM.
        """
        x_norm = self.layernorm(x)
        # Não precisamos das saídas de cada timestep, apenas dos estados finais
        _, (hidden, cell) = self.lstm(x_norm)
        return hidden, cell


class Decoder(nn.Module):
    """
    Decoder LSTM que gera a previsão para um único passo de tempo.
    """

    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        # A saída é 2 para prever a média (mean) e a variância logarítmica (logvar)
        self.fc_out = nn.Linear(hidden_dim, 2)

    def forward(self, x_step, hidden, cell):
        """
        Args:
            x_step (torch.Tensor): Tensor de entrada para o passo atual, com shape [batch_size, 1, input_dim].
            hidden (torch.Tensor): Estado oculto anterior do decoder.
            cell (torch.Tensor): Estado de célula anterior do decoder.

        Returns:
            tuple: (mean, logvar, novo_hidden, novo_cell).
        """
        x_step_norm = self.layernorm(x_step)
        output, (hidden, cell) = self.lstm(x_step_norm, (hidden, cell))

        # Remove a dimensão de sequência (que é 1) antes da camada linear
        params = self.fc_out(output.squeeze(1))

        mean = F.softplus(params[:, 0])
        logvar = params[:, 1]

        return mean, logvar, hidden, cell


# ----------------------------------------
# Módulo PyTorch Lightning
# ----------------------------------------

class Seq2SeqLightningModule(BaseLightningModule):
    """
    LightningModule para o modelo Encoder-Decoder básico.
    Herda toda a lógica de treino, validação e teste da BaseLightningModule.
    """

    def __init__(self, encoder_input_dim, decoder_input_dim, hidden_dim, num_layers, dropout, lr, **kwargs):
        super().__init__()
        # Salva todos os hiperparâmetros (exceto os ignorados) em self.hparams
        self.save_hyperparameters()

        self.encoder = Encoder(
            input_dim=encoder_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
        self.decoder = Decoder(
            input_dim=decoder_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )

    def predict_step(self, batch):
        """
        Implementa a lógica de previsão específica para este modelo, conforme
        exigido pela BaseLightningModule.
        """
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]  # Usado para features exógenas e <SOS>

        # Usa o target real para teacher forcing apenas durante o treinamento
        target_normalized = batch["target_normalized"] if self.training else None

        # 1. Encoder passa a sequência de entrada e obtém o vetor de contexto
        hidden, cell = self.encoder(encoder_input)

        # 2. Loop do Decoder para gerar a sequência de saída
        means_norm = []
        logvars_norm = []

        # O primeiro input para o decoder é o <SOS> token (último valor conhecido)
        # mais as features exógenas do primeiro passo de tempo da saída.
        current_step_input = decoder_input[:, 0, :].unsqueeze(1)

        for t in range(self.hparams.out_seq_len):
            # Gera a previsão para o passo de tempo atual
            mean_t, logvar_t, hidden, cell = self.decoder(current_step_input, hidden, cell)

            means_norm.append(mean_t)
            logvars_norm.append(logvar_t)

            # Prepara o input para o próximo passo de tempo
            if t < self.hparams.out_seq_len - 1:
                # Durante o treino, usa o valor real (teacher forcing)
                if self.training and target_normalized is not None:
                    next_target = target_normalized[:, t].unsqueeze(1)
                # Durante validação/teste, usa a própria previsão (modo autorregressivo)
                else:
                    next_target = mean_t.detach().unsqueeze(1)

                # Pega as features exógenas para o próximo passo de tempo
                next_exog = decoder_input[:, t + 1, 1:]

                # Combina o target (real ou previsto) com as features exógenas
                current_step_input = torch.cat([next_target, next_exog], dim=1).unsqueeze(1)

        # 3. Empilha as previsões para formar a sequência de saída completa
        means_norm = torch.stack(means_norm, dim=1)
        stds_norm = torch.sqrt(torch.exp(torch.stack(logvars_norm, dim=1)))

        return means_norm, stds_norm