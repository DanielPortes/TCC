from __future__ import annotations

from pathlib import Path
import sys
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLightningModule

_PSLSTM_COMPONENTS = None


def _load_pslstm_components():
    global _PSLSTM_COMPONENTS
    if _PSLSTM_COMPONENTS is not None:
        return _PSLSTM_COMPONENTS

    root = Path(__file__).resolve().parents[2] / "P-sLSTM"
    if not root.exists():
        raise FileNotFoundError(
            f"P-sLSTM repo not found at {root}. Clone it into the project root."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    try:
        from einops import rearrange
        from models.xlstm.xlstm_block_stack import (
            xLSTMBlockStack,
            xLSTMBlockStackConfig,
        )
        from models.xlstm.blocks.slstm.block import sLSTMBlockConfig
        from models.xlstm.blocks.slstm.layer import sLSTMLayerConfig
        from models.xlstm.components.feedforward import FeedForwardConfig
    except Exception as exc:  # pragma: no cover - import guard
        raise ImportError(
            "Failed to import P-sLSTM components. Ensure dependencies (einops) are installed."
        ) from exc

    _PSLSTM_COMPONENTS = (
        rearrange,
        xLSTMBlockStack,
        xLSTMBlockStackConfig,
        sLSTMBlockConfig,
        sLSTMLayerConfig,
        FeedForwardConfig,
    )
    return _PSLSTM_COMPONENTS


class PsLSTMBackbone(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channel: int,
        embedding_dim: int,
        patch_size: int,
        stride: int,
        num_blocks: int,
        num_heads: int,
        conv1d_kernel_size: int,
        dropout: float,
        group_norm_weight: bool,
        slstm_backend: str,
    ):
        super().__init__()
        (
            rearrange,
            xLSTMBlockStack,
            xLSTMBlockStackConfig,
            sLSTMBlockConfig,
            sLSTMLayerConfig,
            FeedForwardConfig,
        ) = _load_pslstm_components()

        if patch_size > seq_len:
            raise ValueError(f"patch_size ({patch_size}) must be <= seq_len ({seq_len}).")
        if stride <= 0:
            raise ValueError("stride must be a positive integer.")
        patch_num = (seq_len - patch_size) // stride + 1
        if patch_num <= 0:
            raise ValueError(
                f"Invalid patch setup: seq_len={seq_len}, patch_size={patch_size}, stride={stride}."
            )

        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channel = int(channel)
        self.embedding_dim = int(embedding_dim)
        self.patch_size = int(patch_size)
        self.stride = int(stride)
        self.patch_num = int(patch_num)
        self._rearrange = rearrange

        cfg = xLSTMBlockStackConfig(
            slstm_block=sLSTMBlockConfig(
                slstm=sLSTMLayerConfig(
                    num_heads=num_heads,
                    conv1d_kernel_size=conv1d_kernel_size,
                    bias_init="powerlaw_blockdependent",
                    group_norm_weight=group_norm_weight,
                    dropout=dropout,
                    backend=slstm_backend,
                ),
                feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu"),
            ),
            context_length=self.seq_len,
            num_blocks=num_blocks,
            embedding_dim=self.embedding_dim,
            slstm_at="all",
            dropout=dropout,
        )

        self.embedding = nn.Linear(self.patch_size, self.embedding_dim)
        self.xlstm_stack = xLSTMBlockStack(cfg)
        self.projection = nn.Linear(self.embedding_dim * self.patch_num, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float64:
            x = x.float()
        bsz, seq_len, channels = x.shape
        if seq_len != self.seq_len or channels != self.channel:
            raise ValueError(
                f"Input shape mismatch: expected (B, {self.seq_len}, {self.channel}), "
                f"got (B, {seq_len}, {channels})."
            )

        x = self._rearrange(x, "b l c -> b c l")
        x = self._rearrange(x, "b c l -> (b c) l")
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)

        x = self.embedding(x)
        x = self.xlstm_stack(x)
        x = x.flatten(1)
        x = self.projection(x)

        x = self._rearrange(x, "(b c) l -> b c l", b=bsz, c=channels)
        x = self._rearrange(x, "b c l -> b l c")
        return x


class PsLSTMForecastLightningModule(BaseLightningModule):
    def __init__(
        self,
        input_dim: int,
        out_seq_len: int,
        target_idx_in_numeric: int,
        seq_len: int | None = None,
        in_seq_len: int | None = None,
        channel: int | None = None,
        embedding_dim: int = 64,
        patch_size: int = 8,
        stride: int | None = None,
        num_blocks: int = 2,
        num_heads: int = 2,
        conv1d_kernel_size: int = 4,
        dropout: float = 0.1,
        group_norm_weight: bool = True,
        slstm_backend: str = "vanilla",
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        compile_model: bool = False,
        compile_mode: str = "reduce-overhead",
        **kwargs,
    ):
        if seq_len is None:
            seq_len = in_seq_len
        if seq_len is None:
            raise ValueError("PsLSTM requires seq_len (or in_seq_len) to be set.")
        if in_seq_len is None:
            in_seq_len = seq_len
        if stride is None:
            stride = patch_size
        if channel is None:
            channel = input_dim
        if channel != input_dim:
            raise ValueError(
                f"channel ({channel}) must match input_dim ({input_dim}) for P-sLSTM."
            )

        super().__init__()
        self.save_hyperparameters()

        self.backbone = PsLSTMBackbone(
            seq_len=seq_len,
            pred_len=out_seq_len,
            channel=channel,
            embedding_dim=embedding_dim,
            patch_size=patch_size,
            stride=stride,
            num_blocks=num_blocks,
            num_heads=num_heads,
            conv1d_kernel_size=conv1d_kernel_size,
            dropout=dropout,
            group_norm_weight=group_norm_weight,
            slstm_backend=slstm_backend,
        )

        if compile_model and hasattr(torch, "compile"):
            self.backbone = torch.compile(self.backbone, mode=compile_mode)

        self._log_std = nn.Parameter(torch.zeros(out_seq_len))
        self._target_idx = int(target_idx_in_numeric)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            means_norm, _ = self.predict_step({"input": x})
        return means_norm

    def predict_step(self, batch):
        x = batch["input"]
        preds = self.backbone(x)
        means_norm = preds[..., self._target_idx]
        stds = F.softplus(self._log_std).clamp_min(1e-4)
        stds = stds.unsqueeze(0).expand_as(means_norm)
        return means_norm, stds
