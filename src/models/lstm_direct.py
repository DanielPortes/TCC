import torch
import torch.nn as nn
from .base import BaseLightningModule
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
    ):
        super().__init__()
        assert pooling in {"last", "mean", "attention"}
        self.output_seq_len = output_seq_len
        self.pooling = pooling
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
        self.output_layer = nn.Linear(hidden_dim, output_seq_len * 2)

    def forward(self, x):
        if x.dtype == torch.float64:
            x = x.float()  # Garantir float32 para LayerNorm
        x = self.station_adapter(x)
        x_norm = self.layernorm(x)
        lstm_out, _ = self.lstm(x_norm)
        if self.pooling == "last":
            pooled_output = lstm_out[:, -1, :]
        elif self.pooling == "mean":
            pooled_output = lstm_out.mean(dim=1)
        else:
            pooled_output, _ = self.attn(lstm_out)
        output = self.output_layer(pooled_output)
        output = output.view(-1, self.output_seq_len, 2)
        means = output[:, :, 0]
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
        )
        
        if compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, mode=compile_mode)

    def forward(self, x):
        self.eval()
        with torch.no_grad():
            means_norm, _ = self.model(x)
        return means_norm

    def predict_step(self, batch):
        x = batch["input"]
        means_norm, stds_norm = self.model(x)
        return means_norm, stds_norm
