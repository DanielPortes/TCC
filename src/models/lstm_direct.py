import torch
import torch.nn as nn
from .base import BaseLightningModule
from .residual import lag_ensemble_baseline
from .station_embedding import StationEmbeddingAdapter

class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out):
        e = self.score(lstm_out).squeeze(-1)
        alpha = torch.softmax(e, dim=1).unsqueeze(-1)
        ctx = (lstm_out * alpha).sum(dim=1)
        return ctx, alpha

class DirectLSTM(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_seq_len,
        num_layers=1,
        dropout=0.1,
        pooling: str = "last",
        num_station_features: int = 0,
        station_embedding_dim: int = 0,
        station_embedding_mode: str = "replace",
        use_known_future_inputs: bool = False,
        residual_learning: bool = False,
        residual_baseline_lags=(24, 48),
        target_idx_in_numeric: int = 0,
    ):
        super().__init__()
        assert pooling in {"last", "mean", "attention"}
        self.output_seq_len = output_seq_len
        self.residual_learning = bool(residual_learning)
        self.residual_baseline_lags = tuple(int(lag) for lag in residual_baseline_lags)
        self.target_idx_in_numeric = int(target_idx_in_numeric)
        self.pooling = pooling
        self.use_known_future_inputs = bool(use_known_future_inputs)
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
        if pooling == "attention":
            self.attn = AttentionPool(hidden_dim)
        if self.use_known_future_inputs:
            self.future_layernorm = nn.LayerNorm(effective_input_dim)
            self.future_projection = nn.Sequential(
                nn.Linear(effective_input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.output_layer = nn.Linear(hidden_dim * 2, 2)
        else:
            self.output_layer = nn.Linear(hidden_dim, output_seq_len * 2)

    def forward(self, x, future_inputs=None):
        if x.dtype == torch.float64:
            x = x.float()  # Garantir float32 para LayerNorm
        raw_x = x
        if self.use_known_future_inputs and future_inputs is None:
            raise ValueError(
                "future_inputs must be provided when use_known_future_inputs=True"
            )
        x = self.station_adapter(x)
        x_norm = self.layernorm(x)
        lstm_out, _ = self.lstm(x_norm)
        if self.pooling == "last":
            pooled_output = lstm_out[:, -1, :]
        elif self.pooling == "mean":
            pooled_output = lstm_out.mean(dim=1)
        else:
            pooled_output, _ = self.attn(lstm_out)
        if self.use_known_future_inputs and future_inputs is not None:
            if future_inputs.dtype == torch.float64:
                future_inputs = future_inputs.float()
            future_inputs = self.station_adapter(future_inputs)
            future_norm = self.future_layernorm(future_inputs)
            future_hidden = self.future_projection(future_norm)
            pooled_expanded = pooled_output.unsqueeze(1).expand(-1, self.output_seq_len, -1)
            output = self.output_layer(torch.cat([pooled_expanded, future_hidden], dim=-1))
        else:
            output = self.output_layer(pooled_output)
            output = output.view(-1, self.output_seq_len, 2)
        means = output[:, :, 0]
        if self.residual_learning:
            # Aprendizado residual: a rede corrige a media de persistencia + sazonais (24 h, 48 h).
            means = means + lag_ensemble_baseline(
                raw_x, self.target_idx_in_numeric, self.output_seq_len, self.residual_baseline_lags
            ).to(means.dtype)
        stds = torch.sqrt(torch.exp(output[:, :, 1]))
        return means, stds

class DirectLSTMLightningModule(BaseLightningModule):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, lr, out_seq_len, pooling="last",
                 compile_model: bool = False, compile_mode: str = "reduce-overhead", **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.model = DirectLSTM(
            input_dim=self.hparams.input_dim,
            hidden_dim=self.hparams.hidden_dim,
            output_seq_len=self.hparams.out_seq_len,
            num_layers=self.hparams.num_layers,
            dropout=self.hparams.dropout,
            pooling=self.hparams.pooling,
            num_station_features=int(self.hparams.get("num_station_features", 0) or 0),
            station_embedding_dim=int(self.hparams.get("station_embedding_dim", 0) or 0),
            station_embedding_mode=str(self.hparams.get("station_embedding_mode", "replace")),
            use_known_future_inputs=bool(self.hparams.get("use_known_future_inputs", False)),
            residual_learning=bool(self.hparams.get("residual_learning", False)),
            residual_baseline_lags=tuple(self.hparams.get("residual_baseline_lags", (24, 48)) or (24, 48)),
            target_idx_in_numeric=int(self.hparams.get("target_idx_in_numeric", 0) or 0),
        )
        
        if compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, mode=compile_mode)

    def forward(self, x, future_inputs=None):
        self.eval()
        with torch.no_grad():
            means_norm, _ = self.model(x, future_inputs=future_inputs)
        return means_norm

    def predict_step(self, batch):
        x = batch["input"]
        future_inputs = batch.get("future_inputs")
        means_norm, stds_norm = self.model(x, future_inputs=future_inputs)
        return means_norm, stds_norm
