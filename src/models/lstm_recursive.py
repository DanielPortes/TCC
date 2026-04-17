import torch
import torch.nn as nn
from .base import BaseLightningModule
from .station_embedding import StationEmbeddingAdapter


class RecursiveLSTM(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_layers=1,
        dropout=0.1,
        num_station_features: int = 0,
        station_embedding_dim: int = 0,
        station_embedding_mode: str = "replace",
    ):
        super().__init__()
        self.station_adapter = StationEmbeddingAdapter(
            input_dim=input_dim,
            num_station_features=num_station_features,
            embedding_dim=station_embedding_dim,
            mode=station_embedding_mode,
        )
        effective_input_dim = self.station_adapter.output_dim
        self.layernorm = nn.LayerNorm(effective_input_dim)
        self.lstm = nn.LSTM(
            input_size=effective_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.output_layer = nn.Linear(hidden_dim, 2)

    def forward(self, x, hidden_cell=None):
        if x.dtype == torch.float64:
            x = x.float()  # Garantir float32 para LayerNorm
        x = self.station_adapter(x)
        x_norm = self.layernorm(x)
        lstm_out, (hidden, cell) = self.lstm(x_norm, hidden_cell)
        last_time_step_out = lstm_out[:, -1, :]
        output = self.output_layer(last_time_step_out)
        mean = output[:, 0]
        logvar = output[:, 1]
        return mean, logvar, (hidden, cell)


class RecursiveLSTMLightningModule(BaseLightningModule):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, lr, out_seq_len, target_idx_in_numeric,
                 compile_model: bool = False, compile_mode: str = "reduce-overhead", **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.model = RecursiveLSTM(
            input_dim=self.hparams.input_dim,
            hidden_dim=self.hparams.hidden_dim,
            num_layers=self.hparams.num_layers,
            dropout=self.hparams.dropout,
            num_station_features=int(self.hparams.get("num_station_features", 0) or 0),
            station_embedding_dim=int(self.hparams.get("station_embedding_dim", 0) or 0),
            station_embedding_mode=str(self.hparams.get("station_embedding_mode", "replace")),
        )
        if compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, mode=compile_mode)


    def forward(self, x):
        self.eval()
        with torch.no_grad():
            means_norm, _ = self.predict_step({"input": x})
        return means_norm

    def predict_step(self, batch):
        x_initial_input = batch["input"]
        batch_size = x_initial_input.size(0)
        device = x_initial_input.device
        dtype = x_initial_input.dtype
        
        # 1. Processar a janela inicial (Encoding)
        # Queremos o estado oculto (hidden, cell) após ver toda a sequência de entrada.
        # A saída deste passo é a previsão para o primeiro passo do futuro (t=0).
        mean_norm_t, logvar_norm_t, hidden_cell_state = self.model(x_initial_input)
        
        predictions_norm = torch.empty(batch_size, self.hparams.out_seq_len, device=device, dtype=dtype)
        logvars_norm = torch.empty(batch_size, self.hparams.out_seq_len, device=device, dtype=dtype)
        
        # Guardar a primeira previsão (t=0)
        predictions_norm[:, 0] = mean_norm_t
        logvars_norm[:, 0] = logvar_norm_t
        
        # Preparar input para o passo seguinte (t=1 em diante)
        # O modelo Recursive assume que as features futuras são "repetidas" ou conhecidas?
        # Na implementação original:
        # next_input_features = current_input_window[:, 1:, :]
        # new_last_step = current_input_window[:, -1:, :]
        # new_last_step[:, 0, target_idx] = mean
        # current_input_window = concat(...)
        
        # O que importa para o LSTM stateful é apenas o INPUT do passo atual.
        # O input do passo t (para prever t+1) é composto pelas features do tempo t.
        # No caso recursivo, usamos a previsão de t-1 como o valor do target em t.
        # E as outras features? A implementação original pegava o último passo da janela e replicava.
        # Vamos replicar essa lógica de forma eficiente.
        
        # Pegamos o último vetor de entrada da janela inicial para servir de base para os inputs futuros
        # current_input_vector mantém o estado das features para o passo atual
        current_input_vector = x_initial_input[:, -1, :].clone() # [Batch, Input_Dim]
        
        for t in range(1, self.hparams.out_seq_len):
            # IMPORTANTE: Clonar para evitar erro de in-place operation no autograd
            # Criamos um novo tensor para o input deste passo
            step_input_vector = current_input_vector.clone()
            
            # Atualizar o valor do target no vetor de entrada com a previsão anterior (t-1)
            step_input_vector[:, self.hparams.target_idx_in_numeric] = mean_norm_t.detach()
            
            # Input para o LSTM deve ter shape [Batch, Seq_Len=1, Input_Dim]
            lstm_input_step = step_input_vector.unsqueeze(1)
            
            # Forward stateful: Passamos apenas o step atual e o hidden state anterior
            mean_norm_t, logvar_norm_t, hidden_cell_state = self.model(
                lstm_input_step, hidden_cell_state
            )
            
            predictions_norm[:, t] = mean_norm_t
            logvars_norm[:, t] = logvar_norm_t
            
            # Atualizar o vetor base para o próximo passo
            current_input_vector = step_input_vector

        means_norm = predictions_norm
        stds_norm = torch.sqrt(torch.exp(logvars_norm))
        return means_norm, stds_norm
