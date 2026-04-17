from __future__ import annotations

import torch
import torch.nn as nn


class StationEmbeddingAdapter(nn.Module):
    """
    Replace or augment trailing station one-hot features with a learned embedding.

    The dataset already appends station one-hot vectors at the end of each timestep.
    This adapter keeps the data contract unchanged while letting models consume a
    compact trainable representation of the station identity.
    """

    def __init__(
        self,
        input_dim: int,
        num_station_features: int = 0,
        embedding_dim: int = 0,
        mode: str = "replace",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_station_features = max(0, int(num_station_features or 0))
        self.embedding_dim = max(0, int(embedding_dim or 0))
        self.mode = str(mode).lower().strip()
        if self.mode not in {"replace", "append"}:
            raise ValueError(f"station embedding mode must be 'replace' or 'append', got {mode!r}")

        self.enabled = self.num_station_features > 0 and self.embedding_dim > 0
        if self.enabled:
            self.dynamic_dim = self.input_dim - self.num_station_features
            if self.dynamic_dim <= 0:
                raise ValueError(
                    "station embedding requires at least one non-station input feature, "
                    f"got input_dim={self.input_dim}, num_station_features={self.num_station_features}"
                )
            self.embedding = nn.Embedding(self.num_station_features, self.embedding_dim)
            if self.mode == "replace":
                self.output_dim = self.dynamic_dim + self.embedding_dim
            else:
                self.output_dim = self.dynamic_dim + self.num_station_features + self.embedding_dim
        else:
            self.dynamic_dim = self.input_dim
            self.output_dim = self.input_dim
            self.embedding = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if x.dim() != 3:
            raise ValueError(f"station embedding adapter expects [batch, time, feat], got {tuple(x.shape)}")

        dynamic = x[..., : self.dynamic_dim]
        station_onehot = x[..., self.dynamic_dim :]
        station_ids = station_onehot[:, 0, :].argmax(dim=-1)
        station_emb = self.embedding(station_ids).unsqueeze(1).expand(-1, x.size(1), -1)
        if self.mode == "replace":
            return torch.cat([dynamic, station_emb], dim=-1)
        return torch.cat([dynamic, station_onehot, station_emb], dim=-1)
