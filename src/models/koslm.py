from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLightningModule

_KOSLM_COMPONENTS = None


def _load_koslm_components():
    global _KOSLM_COMPONENTS
    if _KOSLM_COMPONENTS is not None:
        return _KOSLM_COMPONENTS

    root = Path(__file__).resolve().parents[2] / "KOSLM"
    if not root.exists():
        raise FileNotFoundError(
            f"KOSLM repo not found at {root}. Clone it into the project root."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    try:
        from koslm.koslm_RNN import KOSLM, KOSLMConfig
    except Exception as exc:  # pragma: no cover - import guard
        raise ImportError(
            "Failed to import KOSLM components from KOSLM/koslm_RNN.py."
        ) from exc

    _KOSLM_COMPONENTS = (KOSLM, KOSLMConfig)
    return _KOSLM_COMPONENTS


class KOSLMBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_layers: int,
        d_inner: int,
        d_state: int,
        d_conv: int,
        bias: bool,
        conv_bias: bool,
        segment_len: int,
        use_ckpt: bool,
    ):
        super().__init__()
        KOSLM, KOSLMConfig = _load_koslm_components()

        cfg = KOSLMConfig(
            d_model=input_dim,
            n_layers=n_layers,
            d_inner=d_inner,
            d_state=d_state,
            d_conv=d_conv,
            bias=bias,
            conv_bias=conv_bias,
        )
        self.model = KOSLM(cfg)
        if segment_len is not None:
            for layer in self.model.layers:
                layer.segment_len = int(segment_len)
                layer.use_ckpt = bool(use_ckpt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float64:
            x = x.float()
        return self.model(x)


class KOSLMForecastLightningModule(BaseLightningModule):
    def __init__(
        self,
        input_dim: int,
        out_seq_len: int,
        target_idx_in_numeric: int,
        n_layers: int = 2,
        d_inner: int = 128,
        d_state: int = 2,
        d_conv: int = 2,
        bias: bool = False,
        conv_bias: bool = True,
        segment_len: int = 16,
        use_ckpt: bool = False,
        pooling: str = "last",
        dropout: float = 0.0,
        loss_reduction: str = "mean",
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        compile_model: bool = False,
        compile_mode: str = "reduce-overhead",
        residual_learning: bool = False,
        **kwargs,
    ):
        if pooling not in {"last", "mean"}:
            raise ValueError("pooling must be 'last' or 'mean'.")

        super().__init__()
        self.save_hyperparameters()

        self.backbone = KOSLMBackbone(
            input_dim=input_dim,
            n_layers=n_layers,
            d_inner=d_inner,
            d_state=d_state,
            d_conv=d_conv,
            bias=bias,
            conv_bias=conv_bias,
            segment_len=segment_len,
            use_ckpt=use_ckpt,
        )
        if compile_model and hasattr(torch, "compile"):
            self.backbone = torch.compile(self.backbone, mode=compile_mode)

        self.pooling = pooling
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.head = nn.Linear(input_dim, out_seq_len * input_dim)
        self.loss_reduction = loss_reduction
        self._target_idx = int(target_idx_in_numeric)
        self.residual_learning = residual_learning

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            means_norm, _ = self.predict_step({"input": x})
        return means_norm

    def _predict_full(self, batch: dict) -> torch.Tensor:
        x = batch["input"]
        seq_out = self.backbone(x)
        if self.pooling == "last":
            pooled = seq_out[:, -1, :]
        else:
            pooled = seq_out.mean(dim=1)
        pooled = self.dropout(pooled)
        preds = self.head(pooled)
        bsz = preds.shape[0]
        preds = preds.view(bsz, self.hparams.out_seq_len, self.hparams.input_dim)
        
        if self.residual_learning:
            # Integrate deltas to get absolute values
            # x shape: [Batch, In_Seq, Features]
            last_input = x[:, -1, :].unsqueeze(1) # [B, 1, F]
            preds = torch.cumsum(preds, dim=1) + last_input
            
        return preds

    def predict_step(self, batch):
        # BaseLightningModule expects (means, stds) for the target channel only.
        preds = batch.get("__koslm_preds_full")
        if preds is None:
            preds = self._predict_full(batch)
        
        # preds is already absolute (integrated) if residual_learning=True because _predict_full handles it
        
        means_norm = preds[..., self._target_idx]
        stds = torch.zeros_like(means_norm)
        return means_norm, stds

    def _compute_loss(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(preds, target, reduction=self.loss_reduction)

    def training_step(self, batch, batch_idx):
        # _predict_full returns INTEGRATED (absolute) predictions if residual_learning=True
        # To compute loss on DELTAS, we need raw output from head.
        # So we bypass _predict_full or refactor it.
        # Refactoring to keep _predict_full returning Absolute is safer for Validation/Test integration.
        # So here we manually get raw output.
        
        x = batch["input"]
        seq_out = self.backbone(x)
        if self.pooling == "last":
            pooled = seq_out[:, -1, :]
        else:
            pooled = seq_out.mean(dim=1)
        pooled = self.dropout(pooled)
        head_out = self.head(pooled)
        bsz = head_out.shape[0]
        raw_preds = head_out.view(bsz, self.hparams.out_seq_len, self.hparams.input_dim)
        
        target = batch.get("target_full")
        if target is None:
             # Fallback: create target_full from target_normalized (only for target column?)
             # But KOSLM predicts all columns. If dataset doesn't return full target, we can't train multivariate efficiently.
             # Assuming we only care about target column if target_full is missing is risky for KOSLM structure.
             # But let's try to use target_normalized for the specific channel.
             raise ValueError("KOSLM requires return_full_target=True in dataset to train multivariate.")

        if self.residual_learning:
            # Calculate target deltas
            # target shape: [B, Out_Seq, F]
            # input shape: [B, In_Seq, F]
            last_input = x[:, -1, :].unsqueeze(1) # [B, 1, F]
            
            # Concatenate last input with target to compute diffs easily
            # cat([last_input, target]) -> [B, Out+1, F]
            # diff -> [B, Out, F]
            combined = torch.cat([last_input, target], dim=1)
            target_delta = combined[:, 1:] - combined[:, :-1]
            
            # Loss on deltas
            loss = self._compute_loss(raw_preds, target_delta)
        else:
            # Loss on absolute
            loss = self._compute_loss(raw_preds, target)
            
        if self._is_trainer_attached():
            self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=target.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        preds = self._predict_full(batch)
        target = batch["target_full"]
        loss = self._compute_loss(preds, target)
        mae, rmse = self._compute_metrics(preds, target, batch)
        if self._is_trainer_attached():
            self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=target.size(0))
            self.log("val/full_mae", mae, on_step=False, on_epoch=True, prog_bar=True, batch_size=target.size(0))
            self.log("val/full_rmse", rmse, on_step=False, on_epoch=True, prog_bar=False, batch_size=target.size(0))
        return loss

    def test_step(self, batch, batch_idx):
        preds = self._predict_full(batch)
        target = batch["target_full"]
        mse = self._compute_loss(preds, target)
        mae, rmse = self._compute_metrics(preds, target, batch)
        if self._is_trainer_attached():
            self.log("test/full_mse", mse, on_step=False, on_epoch=True, prog_bar=True, batch_size=target.size(0))
            self.log("test/full_mae", mae, on_step=False, on_epoch=True, prog_bar=True, batch_size=target.size(0))
            self.log("test/full_rmse", rmse, on_step=False, on_epoch=True, prog_bar=False, batch_size=target.size(0))
        # Reuse BaseLightningModule test aggregation for PM2.5 artifacts/metrics.
        batch_with_cache = dict(batch)
        batch_with_cache["__koslm_preds_full"] = preds
        super().test_step(batch_with_cache, batch_idx)
        return mse

    def _compute_metrics(self, preds: torch.Tensor, target: torch.Tensor, batch) -> tuple[torch.Tensor, torch.Tensor]:
        mean_features = batch.get("mean_features", None)
        std_features = batch.get("std_features", None)
        if mean_features is not None and std_features is not None and mean_features.numel() > 0:
            mean = mean_features.unsqueeze(1)
            std = std_features.unsqueeze(1)
            preds = preds * std + mean
            target = target * std + mean
        mae = torch.mean(torch.abs(preds - target))
        rmse = torch.sqrt(torch.mean((preds - target) ** 2))
        return mae, rmse
