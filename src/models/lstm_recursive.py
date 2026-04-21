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
        future_inputs = batch.get("future_inputs")
        future_known_mask = batch.get("future_known_mask")
        batch_size = x_initial_input.size(0)
        device = x_initial_input.device
        dtype = x_initial_input.dtype
        if future_known_mask is not None:
            if future_known_mask.dim() > 1:
                future_known_mask = future_known_mask[0]
            future_known_mask = future_known_mask.to(device=device, dtype=torch.bool)
        
        # 1. Processar a janela inicial (Encoding)
        # Queremos o estado oculto (hidden, cell) após ver toda a sequência de entrada.
        # A saída deste passo é a previsão para o primeiro passo do futuro (t=0).
        mean_norm_t, logvar_norm_t, hidden_cell_state = self.model(x_initial_input)
        
        predictions_norm = torch.empty(batch_size, self.hparams.out_seq_len, device=device, dtype=dtype)
        logvars_norm = torch.empty(batch_size, self.hparams.out_seq_len, device=device, dtype=dtype)
        
        # Guardar a primeira previsão (t=0)
        predictions_norm[:, 0] = mean_norm_t
        logvars_norm[:, 0] = logvar_norm_t
        
        # Quando o dataset fornece future_inputs, usamos as covariáveis conhecidas de cada
        # horizonte e substituímos apenas o target pela previsão autoregressiva anterior.
        # Isso alinha o contrato do modelo recursivo ao dos demais modelos multi-step.
        current_input_vector = x_initial_input[:, -1, :].clone()

        for t in range(1, self.hparams.out_seq_len):
            if future_inputs is not None:
                if future_known_mask is None:
                    step_input_vector = future_inputs[:, t, :].clone()
                else:
                    step_input_vector = current_input_vector.clone()
                    if future_known_mask.any():
                        step_input_vector[:, future_known_mask] = future_inputs[:, t, future_known_mask]
            else:
                step_input_vector = current_input_vector.clone()

            step_input_vector[:, self.hparams.target_idx_in_numeric] = mean_norm_t.detach()
            lstm_input_step = step_input_vector.unsqueeze(1)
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
