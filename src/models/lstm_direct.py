# File: models/lstm_direct.py

import torch
import torch.nn as nn
from .base import BaseLightningModule

class DirectLSTM(nn.Module):
    """
    Arquitetura LSTM que mapeia o estado final da sequência de entrada
    DIRETAMENTE para toda a sequência de saída (mean, logvar para cada passo).
    """
    def __init__(self, input_dim, hidden_dim, output_seq_len, num_layers=1, dropout=0.1):
        super().__init__()
        self.output_seq_len = output_seq_len

        self.layernorm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        # Camada de saída mapeia o estado oculto final para (output_seq_len * 2)
        # para gerar todas as médias e logvars de uma só vez.
        self.output_layer = nn.Linear(hidden_dim, output_seq_len * 2)

    def forward(self, x):
        """
        Processa a sequência de entrada e retorna a previsão DIRETA.
        
        Args:
            x (torch.Tensor): Tensor de entrada com shape [B, L_in, D_in].
        
        Returns:
            tuple[torch.Tensor, torch.Tensor]: (means, logvars) com shape [B, L_out].
        """
        x_norm = self.layernorm(x)
        lstm_out, _ = self.lstm(x_norm)

        # Usa apenas a saída do último timestep do LSTM
        last_time_step_out = lstm_out[:, -1, :] # Shape: [B, H]

        # Passa pela camada de saída para obter todas as previsões concatenadas
        output = self.output_layer(last_time_step_out) # Shape: [B, L_out * 2]

        # Remodela a saída para separar médias e logvars
        output = output.view(-1, self.output_seq_len, 2) # Shape: [B, L_out, 2]

        means = output[:, :, 0]   # Shape: [B, L_out]
        logvars = output[:, :, 1] # Shape: [B, L_out]

        return means, logvars


class DirectLSTMLightningModule(BaseLightningModule):
    """
    Módulo Lightning para treinar e avaliar o DirectLSTM.
    Herda toda a lógica de treino, validação e teste da BaseLightningModule.
    """
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, lr, out_seq_len, **kwargs):
        super().__init__()
        # Salva todos os hiperparâmetros (input_dim, hidden_dim, etc.) em self.hparams
        self.save_hyperparameters()
        
        # Instancia o modelo nn.Module específico
        self.model = DirectLSTM(
            input_dim=self.hparams.input_dim,
            hidden_dim=self.hparams.hidden_dim,
            output_seq_len=self.hparams.out_seq_len,
            num_layers=self.hparams.num_layers,
            dropout=self.hparams.dropout
        )

    def predict_step(self, batch):
        """
        Implementação do método abstrato da classe base.
        Define como este modelo específico gera previsões a partir de um batch.
        """
        x = batch["input"]
        
        # O forward do nosso nn.Module já retorna as previsões diretas
        means_norm, logvars_norm = self.model(x)
        
        # A classe base espera (means, stds), então convertemos logvar para std
        stds_norm = torch.sqrt(torch.exp(logvars_norm))
        
        return means_norm, stds_norm