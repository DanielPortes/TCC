"""
Módulo base para modelos Lightning de previsão de PM2.5.

Este módulo contém a classe base abstrata que todos os modelos
de previsão herdam, com lógica comum de treinamento e avaliação.
"""

import math
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import lightning.pytorch as pl
from lightning.pytorch.loggers import MLFlowLogger
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.evaluation import metrics as eval_metrics


MAX_PM25_LOG1P = 8.0
MIN_PM25_LOG1P = -20.0
MAX_PM25_REAL = float(math.expm1(MAX_PM25_LOG1P))


def invert_log1p_pm25_safe(values: torch.Tensor) -> torch.Tensor:
    """
    Reverte log1p de forma numericamente estável para PM2.5.

    As previsões em log-space podem sair muito da faixa física no começo do treino.
    Limitamos a entrada do expm1 para evitar overflow e clipamos o resultado final
    para valores não-negativos.
    """
    values = torch.clamp(values, min=MIN_PM25_LOG1P, max=MAX_PM25_LOG1P)
    restored = torch.expm1(values)
    restored = torch.nan_to_num(restored, nan=0.0, posinf=MAX_PM25_REAL, neginf=0.0)
    return torch.clamp(restored, min=0.0)


class AsymmetricLoss(nn.Module):
    """
    Loss assimétrica que penaliza mais a subestimação (quando y_pred < y_true).

    Isso é útil para séries de poluição onde prever picos corretamente é mais
    importante do que subestimá-los (filtro passa-baixa conservador).

    Args:
        underestimate_weight: Peso para penalizar subestimação (y_pred < y_true).
                              Valores > 1.0 penalizam mais a subestimação.
        overestimate_weight: Peso para penalizar superestimação (y_pred > y_true).
                             Normalmente 1.0.
        use_huber: Se True, usa Huber Loss ao invés de MSE como base (mais robusto).
        huber_delta: Delta para Huber Loss (só usado se use_huber=True).
    """

    def __init__(
        self,
        underestimate_weight: float = 2.0,
        overestimate_weight: float = 1.0,
        use_huber: bool = True,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.underestimate_weight = underestimate_weight
        self.overestimate_weight = overestimate_weight
        self.use_huber = use_huber
        self.huber_delta = huber_delta

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Calcula a loss assimétrica.

        Args:
            y_pred: Previsões do modelo [batch, seq_len] ou [batch]
            y_true: Valores reais [batch, seq_len] ou [batch]

        Returns:
            Scalar tensor com a loss média.
        """
        diff = y_pred - y_true  # Positivo = superestimação, Negativo = subestimação

        if self.use_huber:
            # Huber Loss: suave perto de 0, linear para erros grandes
            abs_diff = torch.abs(diff)
            quadratic = torch.clamp(abs_diff, max=self.huber_delta)
            linear = abs_diff - quadratic
            base_loss = 0.5 * quadratic.pow(2) + self.huber_delta * linear
        else:
            # MSE padrão
            base_loss = diff.pow(2)

        # Aplica pesos assimétricos
        weights = torch.where(
            diff < 0,  # Subestimação
            torch.full_like(diff, self.underestimate_weight),
            torch.full_like(diff, self.overestimate_weight),
        )

        weighted_loss = weights * base_loss
        return weighted_loss.mean()


class AdaptiveAsymmetricFocalLoss(nn.Module):
    """
    Combina:
    1. Assimetria: Penaliza subestimação mais que superestimação.
    2. Focal: Penaliza exemplos onde o erro é grande (hard mining).
    3. Weighted: Aplica peso maior se o valor alvo (y_true) for alto (picos de poluição).
    """
    def __init__(
        self,
        underestimate_weight: float = 4.0,
        overestimate_weight: float = 1.0,
        gamma: float = 2.0,  # Fator de focalização (igual focal loss)
        high_pollution_threshold: float = 35.0, # Limite OMS/EPA
        high_pollution_weight: float = 2.0, # Peso extra para picos
        use_huber: bool = True,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.underestimate_weight = underestimate_weight
        self.overestimate_weight = overestimate_weight
        self.gamma = gamma
        self.high_pollution_threshold = high_pollution_threshold
        self.high_pollution_weight = high_pollution_weight
        self.use_huber = use_huber
        self.huber_delta = huber_delta

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, mean_target: torch.Tensor = None, std_target: torch.Tensor = None, y_true_real: torch.Tensor = None) -> torch.Tensor:
        """
        Espera y_pred e y_true NORMALIZADOS. 
        Se y_true_real for passado, usa para identificar picos.
        Caso contrário, tenta denormalizar usando mean_target/std_target (assumindo linear).
        """
        diff = y_pred - y_true
        abs_diff = torch.abs(diff)

        # 1. Base Loss (Huber ou MSE)
        if self.use_huber:
            quadratic = torch.clamp(abs_diff, max=self.huber_delta)
            linear = abs_diff - quadratic
            base_loss = 0.5 * quadratic.pow(2) + self.huber_delta * linear
        else:
            base_loss = diff.pow(2)

        # 2. Asymmetric Weights (Direção do erro)
        dir_weights = torch.where(
            diff < 0,
            torch.full_like(diff, self.underestimate_weight),
            torch.full_like(diff, self.overestimate_weight),
        )

        # 3. Focal Component (Magnitude do erro)
        focal_weight = (1 + abs_diff) ** self.gamma

        # 4. Value-Based Weighting (Picos de Poluição)
        y_check = None
        if y_true_real is not None:
            y_check = y_true_real
        elif mean_target is not None and std_target is not None:
            if mean_target.dim() == 1:
                mean_target = mean_target.unsqueeze(1)
                std_target = std_target.unsqueeze(1)
            y_check = y_true * std_target + mean_target

        if y_check is not None:
            value_weights = torch.where(
                y_check > self.high_pollution_threshold,
                torch.full_like(diff, self.high_pollution_weight),
                torch.ones_like(diff)
            )
        else:
            value_weights = torch.ones_like(diff)

        # Combinação Final
        loss = base_loss * dir_weights * focal_weight * value_weights
        return loss.mean()


class RegimeAsymmetricHuberLoss(nn.Module):
    """
    Huber loss com pesos por regime de PM2.5 e penalização extra para
    subestimação em picos.

    A ideia é aproximar o critério de seleção do projeto: manter erro global
    controlado, mas aumentar a pressão sobre faixas moderadas/altas e sobre
    underforecast nos eventos mais críticos.
    """

    def __init__(
        self,
        moderate_pollution_threshold: float = 15.0,
        high_pollution_threshold: float = 35.0,
        moderate_weight: float = 1.5,
        high_weight: float = 3.0,
        high_underestimate_factor: float = 2.0,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.moderate_pollution_threshold = float(moderate_pollution_threshold)
        self.high_pollution_threshold = float(high_pollution_threshold)
        self.moderate_weight = float(moderate_weight)
        self.high_weight = float(high_weight)
        self.high_underestimate_factor = float(high_underestimate_factor)
        self.huber_delta = float(huber_delta)

    def _resolve_real_targets(
        self,
        y_true: torch.Tensor,
        mean_target: Optional[torch.Tensor] = None,
        std_target: Optional[torch.Tensor] = None,
        y_true_real: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if y_true_real is not None:
            return y_true_real
        if mean_target is None or std_target is None:
            return None
        if mean_target.dim() == 1:
            mean_target = mean_target.unsqueeze(1)
            std_target = std_target.unsqueeze(1)
        return y_true * std_target + mean_target

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mean_target: Optional[torch.Tensor] = None,
        std_target: Optional[torch.Tensor] = None,
        y_true_real: Optional[torch.Tensor] = None,
        extra_weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        diff = y_pred - y_true
        abs_diff = torch.abs(diff)
        quadratic = torch.clamp(abs_diff, max=self.huber_delta)
        linear = abs_diff - quadratic
        base_loss = 0.5 * quadratic.pow(2) + self.huber_delta * linear

        y_check = self._resolve_real_targets(
            y_true,
            mean_target=mean_target,
            std_target=std_target,
            y_true_real=y_true_real,
        )

        regime_weights = torch.ones_like(diff)
        if y_check is not None:
            regime_weights = torch.where(
                y_check >= self.moderate_pollution_threshold,
                torch.full_like(diff, self.moderate_weight),
                regime_weights,
            )
            regime_weights = torch.where(
                y_check >= self.high_pollution_threshold,
                torch.full_like(diff, self.high_weight),
                regime_weights,
            )

        underestimate_weights = torch.ones_like(diff)
        if y_check is not None:
            high_under_mask = (diff < 0) & (y_check >= self.high_pollution_threshold)
            underestimate_weights = torch.where(
                high_under_mask,
                torch.full_like(diff, self.high_underestimate_factor),
                underestimate_weights,
            )

        loss = base_loss * regime_weights * underestimate_weights
        if extra_weight is not None:
            loss = loss * extra_weight
        if reduction == "none":
            return loss
        return loss.mean()


class QuantileLoss(nn.Module):
    """
    Quantile Loss para previsão de percentis específicos.

    Usar quantile=0.9 força o modelo a prever o percentil 90,
    capturando melhor os picos de poluição.

    Args:
        quantile: O percentil a ser previsto (0.5 = mediana, 0.9 = P90).
    """

    def __init__(self, quantile: float = 0.5):
        super().__init__()
        if not 0.0 < quantile < 1.0:
            raise ValueError(f"Quantile deve estar entre 0 e 1, recebeu {quantile}")
        self.quantile = quantile

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Calcula a Quantile Loss (Pinball Loss).
        """
        diff = y_true - y_pred
        loss = torch.where(
            diff >= 0,
            self.quantile * diff,
            (self.quantile - 1) * diff,
        )
        return loss.mean()


def _coerce_config_mapping(raw_cfg: Any) -> Dict[str, Any]:
    if isinstance(raw_cfg, Mapping):
        return dict(raw_cfg)
    return {}


def _coerce_selection_metric_cfg(raw_cfg: Any) -> Dict[str, float]:
    cfg = _coerce_config_mapping(raw_cfg)
    overall_mae_weight = float(cfg.get("overall_mae_weight", cfg.get("loss_weight", 0.4)))
    return {
        "peak_threshold": float(cfg.get("peak_threshold", 35.0)),
        "overall_mae_weight": overall_mae_weight,
        "peak_mae_weight": float(cfg.get("peak_mae_weight", 0.4)),
        "peak_mbe_weight": float(cfg.get("peak_mbe_weight", 0.2)),
    }


def _compute_selection_score(
    overall_mae: float,
    peak_mae: float,
    peak_mbe: float,
    cfg: Dict[str, float],
) -> float:
    return float(
        cfg["overall_mae_weight"] * overall_mae
        + cfg["peak_mae_weight"] * peak_mae
        + cfg["peak_mbe_weight"] * abs(peak_mbe)
    )


def _compute_peak_subset_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    peak_threshold: float = 35.0,
) -> Dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    errors = y_pred_arr - y_true_arr
    abs_errors = np.abs(errors)

    overall_mae = float(abs_errors.mean()) if abs_errors.size else 0.0
    overall_mbe = float(errors.mean()) if errors.size else 0.0
    peak_mask = y_true_arr > float(peak_threshold)
    peak_count = int(peak_mask.sum())

    if peak_count > 0:
        peak_errors = errors[peak_mask]
        peak_abs_errors = abs_errors[peak_mask]
        peak_mae = float(peak_abs_errors.mean())
        peak_mbe = float(peak_errors.mean())
    else:
        peak_mae = overall_mae
        peak_mbe = overall_mbe

    return {
        "overall_mae": overall_mae,
        "overall_mbe": overall_mbe,
        "peak_mae": peak_mae,
        "peak_mbe": peak_mbe,
        "peak_count": peak_count,
    }


def _compute_mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    finite_mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    if not np.any(finite_mask):
        return float("nan")
    y_true_arr = y_true_arr[finite_mask]
    y_pred_arr = y_pred_arr[finite_mask]
    return float(np.mean(np.abs(y_true_arr - y_pred_arr) / (np.abs(y_true_arr) + epsilon)) * 100.0)


class BaseLightningModule(pl.LightningModule, ABC):
    """
    Classe base abstrata para modelos de previsão de séries temporais.

    Implementa:
    - Lógica comum de treinamento (loss, métricas)
    - Avaliação de teste com métricas detalhadas
    - Geração de artefatos visuais via módulo separado

    Loss Functions disponíveis (configurável via hparams):
    - "default": L1 + GaussianNLL (original)
    - "asymmetric": Asymmetric Loss (penaliza subestimação)
    - "adaptive_asymmetric": Adaptive Asymmetric Focal Loss (foca em picos e erros grandes)
    - "regime_asymmetric_huber": Huber ponderada por regime de PM2.5
    - "quantile": Quantile Loss (foca em percentil específico)
    - "combined": Asymmetric + L1 + GaussianNLL
    """

    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.gaussian_nll = nn.GaussianNLLLoss(full=True, reduction="mean")
        self._test_outputs: List[Dict] = []
        self._evaluation_metric_prefix = "test"
        self._evaluation_artifact_context = "test"

        # Novas losses (inicializadas sob demanda em _init_loss_functions)
        self._asymmetric_loss: Optional[AsymmetricLoss] = None
        self._adaptive_loss: Optional[AdaptiveAsymmetricFocalLoss] = None
        self._regime_loss: Optional[RegimeAsymmetricHuberLoss] = None
        self._quantile_loss: Optional[QuantileLoss] = None
        self.latest_aux_event_logits: Optional[torch.Tensor] = None
        self._loss_initialized = False
        self._reset_validation_selection_state()

    def set_evaluation_context(self, metric_prefix: str = "test", artifact_context: Optional[str] = None) -> None:
        """Define prefixos usados pelos artefatos gerados via trainer.test."""
        prefix = str(metric_prefix or "test").strip().lower()
        self._evaluation_metric_prefix = prefix
        if artifact_context is None:
            artifact_context = "validation" if prefix in {"val", "validation"} else prefix
        self._evaluation_artifact_context = str(artifact_context or prefix).strip().lower()

    def _get_evaluation_metric_prefix(self) -> str:
        return str(getattr(self, "_evaluation_metric_prefix", "test") or "test")

    def _get_evaluation_artifact_context(self) -> str:
        return str(getattr(self, "_evaluation_artifact_context", "test") or "test")

    def _reset_validation_selection_state(self) -> None:
        self._val_abs_error_sum = 0.0
        self._val_error_sum = 0.0
        self._val_count = 0
        self._val_peak_abs_error_sum = 0.0
        self._val_peak_error_sum = 0.0
        self._val_peak_count = 0
        self._val_station_state: Dict[str, Dict[str, float]] = {}

    def _get_selection_metric_cfg(self) -> Dict[str, float]:
        raw_cfg = self.hparams.get("selection_metric_cfg", self.hparams.get("selection_metric", {}))
        return _coerce_selection_metric_cfg(raw_cfg)

    def _update_validation_selection_state(
        self,
        means_denorm: torch.Tensor,
        y_denorm: torch.Tensor,
        batch_stations: Optional[Any] = None,
        metrics_mask: Optional[torch.Tensor] = None,
    ) -> None:
        errors = (means_denorm - y_denorm).detach()
        abs_errors = torch.abs(errors)
        peak_threshold = self._get_selection_metric_cfg()["peak_threshold"]
        peak_mask = (y_denorm > peak_threshold).detach()

        if metrics_mask is not None:
            if metrics_mask.shape != errors.shape:
                metrics_mask = None
            else:
                errors = errors[metrics_mask]
                abs_errors = abs_errors[metrics_mask]
                peak_mask = peak_mask[metrics_mask]

        self._val_abs_error_sum += float(abs_errors.sum().item())
        self._val_error_sum += float(errors.sum().item())
        self._val_count += int(errors.numel())

        peak_count = int(peak_mask.sum().item())
        if peak_count > 0:
            self._val_peak_abs_error_sum += float(abs_errors[peak_mask].sum().item())
            self._val_peak_error_sum += float(errors[peak_mask].sum().item())
            self._val_peak_count += peak_count

        if batch_stations is None or errors.numel() <= 0:
            return

        batch_size = int(means_denorm.size(0))
        horizon = int(means_denorm.size(1)) if means_denorm.dim() > 1 else 1
        stations_arr = self._extract_stations(batch_stations, batch_size)
        if stations_arr.size != batch_size:
            return

        station_grid = np.repeat(stations_arr, horizon)
        if metrics_mask is not None:
            station_mask = metrics_mask.detach().cpu().numpy().reshape(-1).astype(bool)
            if station_mask.shape[0] == station_grid.shape[0]:
                station_grid = station_grid[station_mask]
            else:
                return

        errors_np = errors.detach().cpu().numpy().reshape(-1)
        abs_errors_np = abs_errors.detach().cpu().numpy().reshape(-1)
        peak_mask_np = peak_mask.detach().cpu().numpy().reshape(-1).astype(bool)

        for station in np.unique(station_grid):
            station_selector = station_grid == station
            if not np.any(station_selector):
                continue
            state = self._val_station_state.setdefault(
                str(station),
                {
                    "abs_error_sum": 0.0,
                    "error_sum": 0.0,
                    "count": 0.0,
                    "peak_abs_error_sum": 0.0,
                    "peak_error_sum": 0.0,
                    "peak_count": 0.0,
                },
            )
            state["abs_error_sum"] += float(abs_errors_np[station_selector].sum())
            state["error_sum"] += float(errors_np[station_selector].sum())
            state["count"] += float(station_selector.sum())

            station_peak_selector = station_selector & peak_mask_np
            if np.any(station_peak_selector):
                state["peak_abs_error_sum"] += float(abs_errors_np[station_peak_selector].sum())
                state["peak_error_sum"] += float(errors_np[station_peak_selector].sum())
                state["peak_count"] += float(station_peak_selector.sum())

    def _init_loss_functions(self):
        """Inicializa funções de loss baseado em hparams."""
        if self._loss_initialized:
            return

        # Configuração de loss via hparams
        loss_cfg = _coerce_config_mapping(self.hparams.get("loss_config", {}))

        loss_type = loss_cfg.get("type", "default")

        if loss_type in ("asymmetric", "combined"):
            self._asymmetric_loss = AsymmetricLoss(
                underestimate_weight=loss_cfg.get("underestimate_weight", 2.0),
                overestimate_weight=loss_cfg.get("overestimate_weight", 1.0),
                use_huber=loss_cfg.get("use_huber", True),
                huber_delta=loss_cfg.get("huber_delta", 1.0),
            )
            
        if loss_type == "adaptive_asymmetric":
            self._adaptive_loss = AdaptiveAsymmetricFocalLoss(
                underestimate_weight=loss_cfg.get("underestimate_weight", 4.0),
                overestimate_weight=loss_cfg.get("overestimate_weight", 1.0),
                gamma=loss_cfg.get("gamma", 2.0),
                high_pollution_threshold=loss_cfg.get("high_pollution_threshold", 35.0),
                high_pollution_weight=loss_cfg.get("high_pollution_weight", 2.0),
                use_huber=loss_cfg.get("use_huber", True),
                huber_delta=loss_cfg.get("huber_delta", 1.0),
            )

        if loss_type == "regime_asymmetric_huber":
            self._regime_loss = RegimeAsymmetricHuberLoss(
                moderate_pollution_threshold=loss_cfg.get("moderate_pollution_threshold", 15.0),
                high_pollution_threshold=loss_cfg.get("high_pollution_threshold", 35.0),
                moderate_weight=loss_cfg.get("moderate_weight", 1.5),
                high_weight=loss_cfg.get("high_weight", 3.0),
                high_underestimate_factor=loss_cfg.get("high_underestimate_factor", 2.0),
                huber_delta=loss_cfg.get("huber_delta", 1.0),
            )

        if loss_type == "quantile":
            self._quantile_loss = QuantileLoss(
                quantile=loss_cfg.get("quantile", 0.5),
            )

        self._loss_initialized = True

    @abstractmethod
    def predict_step(self, batch: Dict[str, torch.Tensor]):
        """Executa predição para um batch. Deve retornar (means, stds)."""
        pass

    # =========================================================================
    # TRANSFERÊNCIA DE DADOS
    # =========================================================================

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        non_blocking = device.type == "cuda"
        return self._move_to_device(batch, device, non_blocking)

    def _move_to_device(self, data, device, non_blocking):
        if torch.is_tensor(data):
            return data if data.device == device else data.to(device, non_blocking=non_blocking)
        if isinstance(data, dict):
            return {k: self._move_to_device(v, device, non_blocking) for k, v in data.items()}
        if isinstance(data, (list, tuple)):
            return type(data)(self._move_to_device(v, device, non_blocking) for v in data)
        return data

    def _get_target_observed_mask(self, batch: Dict, y_ref: torch.Tensor, *, for_metrics: bool) -> Optional[torch.Tensor]:
        flag_key = "ignore_imputed_target_for_metrics" if for_metrics else "ignore_imputed_target_for_loss"
        if not self.hparams.get(flag_key, True):
            return None

        mask = batch.get("target_observed_mask")
        if mask is None:
            return None
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask, device=y_ref.device)
        if mask.device != y_ref.device:
            mask = mask.to(y_ref.device, non_blocking=True)
        if mask.shape != y_ref.shape:
            return None
        return mask > 0.5

    def _build_future_window_weight(
        self,
        y_true_real: torch.Tensor,
        observed_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        loss_cfg = _coerce_config_mapping(self.hparams.get("loss_config", {}))
        severity_boost = float(loss_cfg.get("future_severity_boost", 0.0) or 0.0)
        if severity_boost <= 0.0 or y_true_real.dim() != 2:
            return None

        severity_start = float(loss_cfg.get("future_severity_start", 25.0) or 25.0)
        severity_end = float(
            loss_cfg.get(
                "future_severity_end",
                loss_cfg.get("high_pollution_threshold", 35.0),
            )
            or loss_cfg.get("high_pollution_threshold", 35.0)
        )
        severity_power = float(loss_cfg.get("future_severity_power", 1.0) or 1.0)
        severity_power = max(0.1, severity_power)
        denom = max(1e-6, severity_end - severity_start)

        if observed_mask is not None:
            observed_real = torch.where(
                observed_mask,
                y_true_real,
                torch.full_like(y_true_real, float("-inf")),
            )
            future_max = observed_real.max(dim=1, keepdim=True).values
            fallback_max = y_true_real.max(dim=1, keepdim=True).values
            future_max = torch.where(torch.isfinite(future_max), future_max, fallback_max)
        else:
            future_max = y_true_real.max(dim=1, keepdim=True).values

        severity = torch.clamp((future_max - severity_start) / denom, min=0.0, max=1.0)
        return 1.0 + severity_boost * severity.pow(severity_power)

    def _compute_aux_event_loss(
        self,
        batch: Dict,
        y_true_real: torch.Tensor,
        observed_mask: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        aux_cfg = _coerce_config_mapping(self.hparams.get("aux_event", {}))
        aux_weight = float(aux_cfg.get("loss_weight", 0.0) or 0.0)
        logits = getattr(self, "latest_aux_event_logits", None)
        if aux_weight <= 0.0 or logits is None or logits.numel() == 0:
            return None, {}

        thresholds_raw = aux_cfg.get("thresholds", [25.0, 35.0]) or []
        thresholds = [float(v) for v in thresholds_raw]
        if not thresholds:
            return None, {}
        if logits.size(1) != len(thresholds):
            return None, {}

        if observed_mask is not None:
            observed_real = torch.where(
                observed_mask,
                y_true_real,
                torch.full_like(y_true_real, float("-inf")),
            )
            future_max = observed_real.max(dim=1).values
            fallback_max = y_true_real.max(dim=1).values
            future_max = torch.where(torch.isfinite(future_max), future_max, fallback_max)
        else:
            future_max = y_true_real.max(dim=1).values

        target = torch.stack([(future_max > th).float() for th in thresholds], dim=1)
        pos_weights_raw = aux_cfg.get("pos_weights")
        pos_weight = None
        if pos_weights_raw is not None:
            pos_values = torch.tensor(
                [float(v) for v in pos_weights_raw],
                device=logits.device,
                dtype=logits.dtype,
            )
            if pos_values.numel() == len(thresholds):
                pos_weight = pos_values

        aux_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=pos_weight,
        )
        metrics: Dict[str, torch.Tensor] = {"aux_event_loss": aux_loss.detach()}

        with torch.no_grad():
            probs = torch.sigmoid(logits)
            preds = probs > 0.5
            for idx, threshold in enumerate(thresholds):
                true_pos = ((preds[:, idx] == 1) & (target[:, idx] == 1)).sum()
                pred_pos = (preds[:, idx] == 1).sum()
                actual_pos = (target[:, idx] == 1).sum()
                precision = true_pos.float() / pred_pos.clamp_min(1).float()
                recall = true_pos.float() / actual_pos.clamp_min(1).float()
                suffix = int(round(threshold))
                metrics[f"event{suffix}_precision"] = precision
                metrics[f"event{suffix}_recall"] = recall

        return aux_weight * aux_loss, metrics

    def _compute_extra_loss_terms(
        self,
        batch: Dict,
        step_name: str,
        loss_mask: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        """Hook para losses auxiliares específicas de um modelo."""
        return None, {}

    # =========================================================================
    # TREINAMENTO E VALIDAÇÃO
    # =========================================================================

    def _compute_loss_and_metrics(self, batch: Dict, step_name: str = "train") -> torch.Tensor:
        """Calcula loss e métricas para um batch."""
        # Inicializa losses sob demanda (lazy init)
        self._init_loss_functions()

        y_norm = batch["target_normalized"]
        mean_target = batch["mean_target"]
        std_target = batch["std_target"]

        means_norm, stds_norm = self.predict_step(batch)
        var_norm = stds_norm.pow(2) + 1e-6
        loss_mask = self._get_target_observed_mask(batch, y_norm, for_metrics=False)
        if loss_mask is not None:
            if not torch.any(loss_mask):
                return means_norm.sum() * 0.0
            y_loss = y_norm[loss_mask]
            means_loss = means_norm[loss_mask]
            var_loss = var_norm[loss_mask]
        else:
            y_loss = y_norm
            means_loss = means_norm
            var_loss = var_norm
        effective_count = int(y_loss.numel())
        if effective_count <= 0:
            return means_norm.sum() * 0.0

        # Determina tipo de loss a usar
        loss_cfg = _coerce_config_mapping(self.hparams.get("loss_config", {}))
        loss_type = loss_cfg.get("type", "default")
        gaussian_nll_weight = float(loss_cfg.get("gaussian_nll_weight", 0.0) or 0.0)
        gnll_loss = None

        if gaussian_nll_weight > 0.0:
            gnll_loss = self.gaussian_nll(means_loss, y_loss, var_loss)

        # Calcula loss baseado no tipo configurado
        if loss_type == "asymmetric" and self._asymmetric_loss is not None:
            # Apenas Asymmetric Loss
            total_loss = self._asymmetric_loss(means_loss, y_loss)
            if gnll_loss is not None:
                total_loss = total_loss + gaussian_nll_weight * gnll_loss
            
        elif loss_type == "adaptive_asymmetric" and self._adaptive_loss is not None:
            # Calcular valor real para ponderação baseada em picos
            if mean_target.dim() == 1:
                mean_t = mean_target.unsqueeze(1)
                std_t = std_target.unsqueeze(1)
            else:
                mean_t, std_t = mean_target, std_target
                
            y_true_real = y_norm * std_t + mean_t
            
            if self.hparams.get("log_target", False):
                y_true_real = invert_log1p_pm25_safe(y_true_real)
            if loss_mask is not None:
                y_true_real = y_true_real[loss_mask]
                
            total_loss = self._adaptive_loss(
                means_loss,
                y_loss,
                y_true_real=y_true_real
            )
            if gnll_loss is not None:
                total_loss = total_loss + gaussian_nll_weight * gnll_loss

        elif loss_type == "regime_asymmetric_huber" and self._regime_loss is not None:
            if mean_target.dim() == 1:
                mean_t = mean_target.unsqueeze(1)
                std_t = std_target.unsqueeze(1)
            else:
                mean_t, std_t = mean_target, std_target

            y_true_real = y_norm * std_t + mean_t
            if self.hparams.get("log_target", False):
                y_true_real = invert_log1p_pm25_safe(y_true_real)
            extra_weight = self._build_future_window_weight(y_true_real, loss_mask)
            loss_matrix = self._regime_loss(
                means_norm,
                y_norm,
                y_true_real=y_true_real,
                extra_weight=extra_weight,
                reduction="none",
            )
            if loss_mask is not None:
                total_loss = loss_matrix[loss_mask].mean()
            else:
                total_loss = loss_matrix.mean()
            if gnll_loss is not None:
                total_loss = total_loss + gaussian_nll_weight * gnll_loss

        elif loss_type == "quantile" and self._quantile_loss is not None:
            # Apenas Quantile Loss
            total_loss = self._quantile_loss(means_loss, y_loss)

        elif loss_type == "l1":
            total_loss = torch.abs(means_loss - y_loss).mean()
            if gnll_loss is not None:
                total_loss = total_loss + gaussian_nll_weight * gnll_loss

        elif loss_type == "huber":
            huber_delta = float(loss_cfg.get("huber_delta", 1.0) or 1.0)
            diff = means_loss - y_loss
            abs_diff = torch.abs(diff)
            quadratic = torch.clamp(abs_diff, max=huber_delta)
            linear = abs_diff - quadratic
            total_loss = (0.5 * quadratic.pow(2) + huber_delta * linear).mean()
            if gnll_loss is not None:
                total_loss = total_loss + gaussian_nll_weight * gnll_loss

        elif loss_type == "weighted_l1":
            if mean_target.dim() == 1:
                mean_t = mean_target.unsqueeze(1)
                std_t = std_target.unsqueeze(1)
            else:
                mean_t, std_t = mean_target, std_target

            y_true_real = y_norm * std_t + mean_t
            if self.hparams.get("log_target", False):
                y_true_real = invert_log1p_pm25_safe(y_true_real)

            moderate_threshold = float(loss_cfg.get("moderate_pollution_threshold", 15.0) or 15.0)
            high_threshold = float(loss_cfg.get("high_pollution_threshold", 35.0) or 35.0)
            moderate_weight = float(loss_cfg.get("moderate_weight", 1.25) or 1.25)
            high_weight = float(loss_cfg.get("high_weight", 1.75) or 1.75)
            high_underestimate_factor = float(loss_cfg.get("high_underestimate_factor", 1.25) or 1.25)

            weights = torch.ones_like(y_norm)
            weights = torch.where(
                y_true_real >= moderate_threshold,
                torch.full_like(weights, moderate_weight),
                weights,
            )
            weights = torch.where(
                y_true_real >= high_threshold,
                torch.full_like(weights, high_weight),
                weights,
            )
            high_under_mask = (means_norm < y_norm) & (y_true_real >= high_threshold)
            weights = torch.where(
                high_under_mask,
                weights * high_underestimate_factor,
                weights,
            )
            extra_weight = self._build_future_window_weight(y_true_real, loss_mask)
            if extra_weight is not None:
                weights = weights * extra_weight

            weighted_abs = torch.abs(means_norm - y_norm) * weights
            if loss_mask is not None:
                total_loss = weighted_abs[loss_mask].mean()
            else:
                total_loss = weighted_abs.mean()
            if gnll_loss is not None:
                total_loss = total_loss + gaussian_nll_weight * gnll_loss

        elif loss_type == "mse":
            total_loss = (means_loss - y_loss).pow(2).mean()
            if gnll_loss is not None:
                total_loss = total_loss + gaussian_nll_weight * gnll_loss

        elif loss_type == "combined" and self._asymmetric_loss is not None:
            # Combinação: Asymmetric + L1 + GaussianNLL (com pesos configuráveis)
            asym_weight = loss_cfg.get("asymmetric_weight", 1.0)
            l1_weight = loss_cfg.get("l1_weight", 0.5)
            gnll_weight = loss_cfg.get("gnll_weight", 0.5)

            asym_loss = self._asymmetric_loss(means_loss, y_loss)
            l1_loss = self.l1_loss(means_loss, y_loss)
            gnll_loss = self.gaussian_nll(means_loss, y_loss, var_loss)

            total_loss = (asym_weight * asym_loss +
                          l1_weight * l1_loss +
                          gnll_weight * gnll_loss)
        else:
            # Default: L1 + Gaussian NLL (comportamento original)
            l1_loss = self.l1_loss(means_loss, y_loss)
            gnll_loss = self.gaussian_nll(means_loss, y_loss, var_loss)
            total_loss = l1_loss + gnll_loss

        if mean_target.dim() == 1:
            mean_t = mean_target.unsqueeze(1)
            std_t = std_target.unsqueeze(1)
        else:
            mean_t, std_t = mean_target, std_target
        y_true_real_full = y_norm * std_t + mean_t
        if self.hparams.get("log_target", False):
            y_true_real_full = invert_log1p_pm25_safe(y_true_real_full)

        aux_event_loss, aux_event_metrics = self._compute_aux_event_loss(
            batch,
            y_true_real_full,
            loss_mask,
        )
        if aux_event_loss is not None:
            total_loss = total_loss + aux_event_loss

        extra_loss, extra_metrics = self._compute_extra_loss_terms(
            batch,
            step_name,
            loss_mask,
        )
        if extra_loss is not None:
            total_loss = total_loss + extra_loss

        # Métricas denormalizadas
        should_log_metrics = step_name != "train" or self.hparams.get("log_train_metrics", True)

        if should_log_metrics:
            means_denorm = means_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
            y_denorm = y_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)

            # Se estiver usando Log-Space, reverter com expm1 para métricas reais
            if self.hparams.get("log_target", False):
                means_denorm = invert_log1p_pm25_safe(means_denorm)
                y_denorm = invert_log1p_pm25_safe(y_denorm)

            means_denorm_full = means_denorm
            y_denorm_full = y_denorm
            metrics_mask = self._get_target_observed_mask(batch, y_denorm, for_metrics=True)
            if metrics_mask is not None:
                if not torch.any(metrics_mask):
                    should_log_metrics = False
                else:
                    means_denorm = means_denorm[metrics_mask]
                    y_denorm = y_denorm[metrics_mask]

            with torch.no_grad():
                if should_log_metrics:
                    mae = torch.mean(torch.abs(means_denorm - y_denorm))
                    rmse = torch.sqrt(torch.mean((means_denorm - y_denorm) ** 2))
                    mape = torch.mean(
                        torch.abs(means_denorm - y_denorm) / (torch.abs(y_denorm) + 1e-8)
                    ) * 100.0
                if step_name == "val" and should_log_metrics:
                    self._update_validation_selection_state(
                        means_denorm_full,
                        y_denorm_full,
                        batch_stations=batch.get("estacao"),
                        metrics_mask=metrics_mask,
                    )

        # Log métricas
        if self._is_trainer_attached():
            batch_size = max(1, effective_count)
            sync_dist = self.trainer.world_size > 1

            self.log(f"{step_name}/loss", total_loss, on_step=False, on_epoch=True,
                     prog_bar=True, sync_dist=sync_dist, batch_size=batch_size)

            if should_log_metrics:
                self.log(f"{step_name}/mae", mae, on_step=False, on_epoch=True,
                         prog_bar=True, sync_dist=sync_dist, batch_size=batch_size)
                self.log(f"{step_name}/rmse", rmse, on_step=False, on_epoch=True,
                         prog_bar=False, sync_dist=sync_dist, batch_size=batch_size)
                self.log(f"{step_name}/mape", mape, on_step=False, on_epoch=True,
                         prog_bar=False, sync_dist=sync_dist, batch_size=batch_size)
            for metric_name, metric_value in aux_event_metrics.items():
                self.log(
                    f"{step_name}/{metric_name}",
                    metric_value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=sync_dist,
                    batch_size=batch_size,
                )
            for metric_name, metric_value in extra_metrics.items():
                self.log(
                    f"{step_name}/{metric_name}",
                    metric_value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=sync_dist,
                    batch_size=batch_size,
                )

        return total_loss

    def training_step(self, batch, batch_idx):
        return self._compute_loss_and_metrics(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._compute_loss_and_metrics(batch, "val")

    def on_validation_epoch_start(self):
        self._reset_validation_selection_state()

    def on_validation_epoch_end(self):
        if not self._is_trainer_attached() or self._val_count <= 0:
            return

        overall_mae = self._val_abs_error_sum / max(1, self._val_count)
        overall_mbe = self._val_error_sum / max(1, self._val_count)
        if self._val_peak_count > 0:
            peak_mae = self._val_peak_abs_error_sum / self._val_peak_count
            peak_mbe = self._val_peak_error_sum / self._val_peak_count
        else:
            peak_mae = overall_mae
            peak_mbe = overall_mbe

        val_loss_metric = getattr(self.trainer, "callback_metrics", {}).get("val/loss")
        if val_loss_metric is None:
            return

        cfg = self._get_selection_metric_cfg()
        selection_score = _compute_selection_score(
            overall_mae=overall_mae,
            peak_mae=peak_mae,
            peak_mbe=peak_mbe,
            cfg=cfg,
        )

        batch_size = max(1, self._val_count)
        sync_dist = self.trainer.world_size > 1
        peak_suffix = int(math.floor(cfg["peak_threshold"]))
        self.log(
            f"val/peak{peak_suffix}_mae",
            peak_mae,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )
        self.log(
            f"val/peak{peak_suffix}_mbe",
            peak_mbe,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )
        self.log(
            f"val/peak{peak_suffix}_count",
            float(self._val_peak_count),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )
        self.log(
            "val/selection_score",
            selection_score,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )

        station_scores: Dict[str, float] = {}
        for station, state in self._val_station_state.items():
            count = int(state["count"])
            if count <= 0:
                continue
            station_mae = state["abs_error_sum"] / max(1, count)
            station_mbe = state["error_sum"] / max(1, count)
            station_peak_count = int(state["peak_count"])
            if station_peak_count > 0:
                station_peak_mae = state["peak_abs_error_sum"] / station_peak_count
                station_peak_mbe = state["peak_error_sum"] / station_peak_count
            else:
                station_peak_mae = station_mae
                station_peak_mbe = station_mbe

            station_score = _compute_selection_score(
                overall_mae=station_mae,
                peak_mae=station_peak_mae,
                peak_mbe=station_peak_mbe,
                cfg=cfg,
            )
            station_scores[station] = float(station_score)

            self.log(
                f"val/{station}_selection_score",
                station_score,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
                batch_size=count,
            )
            self.log(
                f"val/{station}_mae",
                station_mae,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
                batch_size=count,
            )
            self.log(
                f"val/{station}_peak{peak_suffix}_mae",
                station_peak_mae,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
                batch_size=count,
            )

        if station_scores:
            station_mean_score = float(np.mean(list(station_scores.values())))
            station_max_score = float(np.max(list(station_scores.values())))
            self.log(
                "val/selection_score_station_mean",
                station_mean_score,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
                batch_size=batch_size,
            )
            self.log(
                "val/selection_score_station_max",
                station_max_score,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
                batch_size=batch_size,
            )

    # =========================================================================
    # TESTE E AVALIAÇÃO
    # =========================================================================

    def test_step(self, batch, batch_idx):
        """Coleta predições de teste para agregação posterior."""
        y_norm = batch["target_normalized"]
        mean_target = batch["mean_target"]
        std_target = batch["std_target"]

        means_norm, stds_norm = self.predict_step(batch)

        # Denormalização
        means_denorm = means_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
        y_denorm = y_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)

        # Reverter Log-Space se necessário
        if self.hparams.get("log_target", False):
            means_denorm = invert_log1p_pm25_safe(means_denorm)
            y_denorm = invert_log1p_pm25_safe(y_denorm)
            # Para desvio padrão no espaço log, a transformação é complexa (approx: std * exp(mu))
            # Mas como stds_norm é na escala normalizada do log, vamos apenas denormalizar a escala linear por enquanto
            # Ou melhor: stds_denorm já está na escala do log.
            # Se y = exp(x), dy = exp(x) dx. Então std_y approx y * std_x.
            # Vamos aplicar isso abaixo para y_pred_std se necessário.

        # Metadados opcionais
        batch_dates = batch.get("dates", [])
        batch_stations = batch.get("estacao", [])
        batch_size = y_norm.size(0)
        metrics_mask = self._get_target_observed_mask(batch, y_denorm, for_metrics=True)
        y_true_all, y_pred_all = y_denorm.detach().clone(), means_denorm.detach().clone()  # antes da mascara (sensibilidade a imputados)
        if metrics_mask is not None:
            nan_value = torch.tensor(float("nan"), device=y_denorm.device, dtype=y_denorm.dtype)
            y_denorm = torch.where(metrics_mask, y_denorm, nan_value)
            means_denorm = torch.where(metrics_mask, means_denorm, nan_value)

        dates_arr = self._extract_dates(batch_dates, batch_size, y_norm.size(1))
        stations_arr = self._extract_stations(batch_stations, batch_size)

        # Armazenar para agregação
        test_entry = {
            "station": stations_arr,
            "dates": dates_arr,
            "y_pred": means_denorm.detach().cpu().numpy(),
            "y_true": y_denorm.detach().cpu().numpy(),
            "y_true_all": y_true_all.cpu().numpy(),
            "y_pred_all": y_pred_all.cpu().numpy(),
            "observed": (metrics_mask.cpu().numpy() if metrics_mask is not None
                         else np.ones(y_true_all.shape, dtype=bool)),
        }

        if self.hparams.get("log_test_artifacts", True):
            stds_denorm = stds_norm * std_target.unsqueeze(1)
            
            if self.hparams.get("log_target", False):
                # Propagação de incerteza: se Y = exp(X), sigma_Y approx Y * sigma_X
                stds_denorm = means_denorm * stds_denorm
            if metrics_mask is not None:
                nan_value = torch.tensor(float("nan"), device=stds_denorm.device, dtype=stds_denorm.dtype)
                stds_denorm = torch.where(metrics_mask, stds_denorm, nan_value)
                
            test_entry["y_pred_std"] = stds_denorm.detach().cpu().numpy()

        self._test_outputs.append(test_entry)

    def _extract_dates(self, batch_dates, batch_size: int, horizon: int) -> np.ndarray:
        """Extrai array de datas do batch."""
        if isinstance(batch_dates, list) and batch_dates:
            try:
                return np.stack(batch_dates)
            except ValueError:
                return np.array(batch_dates)
        return np.full((batch_size, horizon), np.datetime64("NaT"), dtype="datetime64[ns]")

    def _extract_stations(self, batch_stations, batch_size: int) -> np.ndarray:
        """Extrai array de estações do batch."""
        if isinstance(batch_stations, list) and batch_stations:
            return np.array(batch_stations)
        return np.array(["unknown"] * batch_size)

    def on_test_start(self):
        self._test_outputs = []

    def on_test_epoch_end(self):
        """Agrega resultados de teste e gera métricas/artefatos."""
        if not self._test_outputs:
            print("\nAVISO: Nenhuma saída de teste coletada.")
            return

        # Agregar predições
        y_pred = np.concatenate([item["y_pred"] for item in self._test_outputs], axis=0)
        y_true = np.concatenate([item["y_true"] for item in self._test_outputs], axis=0)

        if y_true.size == 0:
            print("\nAVISO: Saídas de teste vazias.")
            return

        num_samples, horizon = y_true.shape
        should_log_artifacts = self.hparams.get("log_test_artifacts", True)
        metric_prefix = self._get_evaluation_metric_prefix()
        artifact_context = self._get_evaluation_artifact_context()

        # Predições oficiais em nível de janela (comparáveis ao baseline)
        window_df = self._build_window_level_predictions(y_true, y_pred, horizon)
        y_true_flat = window_df["y_true"].values
        y_pred_flat = window_df["y_pred"].values

        # Visão temporal auxiliar: agrega janelas sobrepostas no mesmo datetime+estação
        aggregated_df = self._aggregate_predictions(window_df)
        timeline_y_true_flat = aggregated_df["y_true"].values
        timeline_y_pred_flat = aggregated_df["y_pred"].values

        # 1. Métricas gerais
        overall_metrics = self._compute_overall_metrics(y_true_flat, y_pred_flat)
        self._log_overall_metrics(overall_metrics, metric_prefix=metric_prefix)

        # 2. Métricas por estação
        self._log_per_station_metrics(window_df, metric_prefix=metric_prefix)

        # 3. Métricas por horizonte
        horizon_metrics = self._compute_horizon_metrics(y_true, y_pred)
        self._log_horizon_metrics(horizon_metrics, horizon, metric_prefix=metric_prefix)

        # 3b. Métricas auxiliares da visão temporal agregada
        timeline_metrics = self._compute_overall_metrics(
            timeline_y_true_flat,
            timeline_y_pred_flat,
        )
        self._log_timeline_metrics(timeline_metrics, metric_prefix=metric_prefix)

        # 4. Baseline de persistência
        persistence = self._compute_persistence_baseline(y_true, overall_metrics["mae"])
        self._log_persistence_metrics(persistence, metric_prefix=metric_prefix)

        # 5. Salvar CSV de predições
        if should_log_artifacts:
            self._save_predictions_csv(window_df, aggregated_df, metric_prefix=metric_prefix)
            split_name = "val" if metric_prefix in {"val", "validation"} else metric_prefix
            self._save_prediction_artifact(
                self._build_imputed_target_predictions(horizon),
                f"{split_name}_predictions_imputed_targets.csv",
                "validation_outputs" if split_name == "val" else f"{split_name}_outputs",
            )

        # 6. Gerar visualizações (delegado ao módulo de visualização)
        # Executado apenas no final do teste (~6-10s), não impacta treino
        if should_log_artifacts and self._has_mlflow_logger():
            self._generate_visualizations(
                y_true,
                y_pred,
                timeline_y_true_flat,
                timeline_y_pred_flat,
                aggregated_df,
                artifact_context=artifact_context,
            )

    def _build_window_level_predictions(
        self, y_true: np.ndarray, y_pred: np.ndarray, horizon: int
    ) -> pd.DataFrame:
        """Constrói predições em nível de janela para avaliação oficial."""
        dates_list = [item["dates"] for item in self._test_outputs if item["dates"].size > 0]
        stations_list = [item["station"] for item in self._test_outputs if len(item["station"]) > 0]

        num_samples = y_true.shape[0]

        dates = np.concatenate(dates_list, axis=0) if dates_list else \
            np.full((num_samples, horizon), np.datetime64("NaT"), dtype="datetime64[ns]")

        stations = np.concatenate(stations_list, axis=0) if stations_list else \
            np.array(["unknown"] * num_samples)

        y_pred_flat = np.asarray(y_pred, dtype=float).reshape(-1)
        y_true_flat = np.asarray(y_true, dtype=float).reshape(-1)
        df = pd.DataFrame({
            "sample_idx": np.repeat(np.arange(num_samples), horizon),
            "horizon_step": np.tile(np.arange(1, horizon + 1), num_samples),
            "datetime": dates.reshape(-1),
            "station": np.repeat(stations, horizon),
            "y_pred_raw": y_pred_flat,
            "y_pred": np.clip(y_pred_flat, a_min=0.0, a_max=None),
            "y_true": y_true_flat,
        })
        if self.hparams.get("ignore_imputed_target_for_metrics", True):
            df = df[np.isfinite(df["y_true"]) & np.isfinite(df["y_pred"])].copy()
        return df

    def _build_imputed_target_predictions(self, horizon: int) -> pd.DataFrame:
        """Pares cujo alvo foi imputado (fora das metricas oficiais); so para a analise de sensibilidade."""
        entries = [e for e in self._test_outputs if "observed" in e]
        empty = pd.DataFrame(columns=["sample_idx", "horizon_step", "datetime", "station", "y_pred", "y_true_filled"])
        if not entries:
            return empty
        y_true = np.concatenate([e["y_true_all"] for e in entries], axis=0)
        y_pred = np.concatenate([e["y_pred_all"] for e in entries], axis=0)
        observed = np.concatenate([e["observed"] for e in entries], axis=0).astype(bool)
        dates = np.concatenate([e["dates"] for e in entries], axis=0)
        stations = np.concatenate([e["station"] for e in entries], axis=0)
        num_samples = y_true.shape[0]
        frame = pd.DataFrame({
            "sample_idx": np.repeat(np.arange(num_samples), horizon),
            "horizon_step": np.tile(np.arange(1, horizon + 1), num_samples),
            "datetime": dates.reshape(-1),
            "station": np.repeat(stations, horizon),
            "y_pred": np.clip(y_pred.reshape(-1).astype(float), 0.0, None),
            "y_true_filled": y_true.reshape(-1).astype(float),
        })
        keep = (~observed.reshape(-1)) & np.isfinite(frame["y_true_filled"]) & np.isfinite(frame["y_pred"])
        return frame[keep].reset_index(drop=True)

    def _aggregate_predictions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Agrega predições sobrepostas por datetime+estação para análise temporal auxiliar."""
        if df.empty:
            return df.copy()
        grouped = (
            df.groupby(["datetime", "station"], as_index=False)[["y_true", "y_pred", "y_pred_raw"]]
            .mean()
            .reset_index(drop=True)
        )
        if self.hparams.get("ignore_imputed_target_for_metrics", True):
            grouped = grouped[np.isfinite(grouped["y_true"]) & np.isfinite(grouped["y_pred"])].copy()
        return grouped

    def _compute_overall_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calcula métricas gerais."""
        finite_mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = np.asarray(y_true)[finite_mask]
        y_pred = np.asarray(y_pred)[finite_mask]
        if y_true.size == 0:
            return {
                "mae": float("nan"),
                "rmse": float("nan"),
                "mape": float("nan"),
                "wape": float("nan"),
                "smape": float("nan"),
                "r2": float("nan"),
                "mbe": float("nan"),
            }
        r2 = float(r2_score(y_true, y_pred)) if y_true.size >= 2 else float("nan")
        return {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mape": _compute_mape(y_true, y_pred),
            "wape": eval_metrics.wape(y_true, y_pred),
            "smape": eval_metrics.smape(y_true, y_pred),
            "r2": r2,
            "mbe": float(np.mean(y_pred - y_true)),
        }

    def _log_overall_metrics(self, metrics: Dict[str, float], metric_prefix: str = "test") -> None:
        """Loga métricas gerais no MLflow."""
        if not self._is_trainer_attached():
            return

        self.log(f"{metric_prefix}/overall_mae", metrics["mae"], sync_dist=True)
        self.log(f"{metric_prefix}/overall_rmse", metrics["rmse"], sync_dist=True)
        self.log(f"{metric_prefix}/overall_mape", metrics["mape"], sync_dist=True)
        self.log(f"{metric_prefix}/overall_wape", metrics.get("wape", float("nan")), sync_dist=True)
        self.log(f"{metric_prefix}/overall_smape", metrics.get("smape", float("nan")), sync_dist=True)
        self.log(f"{metric_prefix}/overall_r2", metrics["r2"], sync_dist=True)
        self.log(f"{metric_prefix}/overall_mbe", metrics["mbe"], sync_dist=True)

    def _log_timeline_metrics(self, metrics: Dict[str, float], metric_prefix: str = "test") -> None:
        """Loga a visão temporal agregada apenas como métrica auxiliar."""
        if not self._is_trainer_attached():
            return

        self.log(f"{metric_prefix}/timeline_overall_mae", metrics["mae"], sync_dist=True)
        self.log(f"{metric_prefix}/timeline_overall_rmse", metrics["rmse"], sync_dist=True)
        self.log(f"{metric_prefix}/timeline_overall_mape", metrics["mape"], sync_dist=True)
        self.log(f"{metric_prefix}/timeline_overall_r2", metrics["r2"], sync_dist=True)
        self.log(f"{metric_prefix}/timeline_overall_mbe", metrics["mbe"], sync_dist=True)

    def _log_per_station_metrics(self, df: pd.DataFrame, metric_prefix: str = "test") -> None:
        """Loga métricas por estação."""
        if not self._is_trainer_attached():
            return

        for station in df["station"].unique():
            if station == "unknown":
                continue

            station_df = df[df["station"] == station]
            y_true_st = station_df["y_true"].values
            y_pred_st = station_df["y_pred"].values.clip(min=0)

            metrics = self._compute_overall_metrics(y_true_st, y_pred_st)

            self.log(f"{metric_prefix}/{station}_mae", metrics["mae"], sync_dist=True)
            self.log(f"{metric_prefix}/{station}_rmse", metrics["rmse"], sync_dist=True)
            self.log(f"{metric_prefix}/{station}_mape", metrics["mape"], sync_dist=True)
            self.log(f"{metric_prefix}/{station}_r2", metrics["r2"], sync_dist=True)
            self.log(f"{metric_prefix}/{station}_mbe", metrics["mbe"], sync_dist=True)

    def _compute_horizon_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, np.ndarray]:
        """Calcula métricas por horizonte de previsão."""
        y_pred = np.clip(np.asarray(y_pred, dtype=float), a_min=0.0, a_max=None)
        y_true = np.asarray(y_true, dtype=float)
        epsilon = 1e-8
        abs_errors = np.abs(y_true - y_pred)
        sq_errors = np.square(y_true - y_pred)

        return {
            "mae": np.nanmean(abs_errors, axis=0),
            "rmse": np.sqrt(np.nanmean(sq_errors, axis=0)),
            "mape": np.nanmean(abs_errors / (np.abs(y_true) + epsilon), axis=0) * 100,
        }

    def _log_horizon_metrics(
        self,
        metrics: Dict[str, np.ndarray],
        horizon: int,
        metric_prefix: str = "test",
    ) -> None:
        """Loga métricas por horizonte no MLflow."""
        if not self._is_trainer_attached():
            return

        key_horizons = [1, 6, 12, 24]
        for h in key_horizons:
            if h <= horizon:
                idx = h - 1
                self.log(f"{metric_prefix}/horizon_{h}_mae", metrics["mae"][idx], sync_dist=True)
                self.log(f"{metric_prefix}/horizon_{h}_rmse", metrics["rmse"][idx], sync_dist=True)
                self.log(f"{metric_prefix}/horizon_{h}_mape", metrics["mape"][idx], sync_dist=True)

    def _compute_persistence_baseline(self, y_true: np.ndarray, model_mae: float) -> Dict[str, float]:
        """Calcula baseline de persistência."""
        persistence_pred = np.repeat(y_true[:, 0:1], y_true.shape[1], axis=1)

        persistence_mae = np.nanmean(np.abs(y_true - persistence_pred))
        persistence_rmse = np.sqrt(np.nanmean(np.square(y_true - persistence_pred)))
        persistence_mape = np.nanmean(np.abs(y_true - persistence_pred) / (np.abs(y_true) + 1e-8)) * 100.0
        skill_score = 1.0 - (model_mae / persistence_mae) if persistence_mae > 0 else 0.0

        return {
            "mae": persistence_mae,
            "rmse": persistence_rmse,
            "mape": persistence_mape,
            "skill_score": skill_score,
        }

    def _log_persistence_metrics(self, metrics: Dict[str, float], metric_prefix: str = "test") -> None:
        """Loga métricas de persistência."""
        if not self._is_trainer_attached():
            return

        self.log(f"{metric_prefix}/baseline_persistence_mae", metrics["mae"], sync_dist=True)
        self.log(f"{metric_prefix}/baseline_persistence_rmse", metrics["rmse"], sync_dist=True)
        self.log(f"{metric_prefix}/baseline_persistence_mape", metrics["mape"], sync_dist=True)
        self.log(f"{metric_prefix}/skill_score_mae", metrics["skill_score"], sync_dist=True)

    def _save_prediction_artifact(
        self,
        df: pd.DataFrame,
        filename: str,
        artifact_dir: str = "test_outputs",
    ) -> None:
        """Salva um DataFrame de predições como artefato MLflow."""
        if not self._has_mlflow_logger():
            return

        try:
            path = os.path.basename(filename)
            df.to_csv(path, index=False)
            self.logger.experiment.log_artifact(self.logger.run_id, path, artifact_dir)
            os.remove(path)
        except Exception as e:
            print(f"AVISO: Falha ao salvar CSV de predições: {e}")

    def _save_predictions_csv(
        self,
        window_df: pd.DataFrame,
        aggregated_df: pd.DataFrame,
        metric_prefix: str = "test",
    ) -> None:
        """Salva as visões oficial e temporal das predições do split avaliado."""
        split_name = "val" if metric_prefix in {"val", "validation"} else metric_prefix
        artifact_dir = "validation_outputs" if split_name == "val" else f"{split_name}_outputs"
        self._save_prediction_artifact(window_df, f"{split_name}_predictions.csv", artifact_dir)
        self._save_prediction_artifact(window_df, f"{split_name}_predictions_window_level.csv", artifact_dir)
        self._save_prediction_artifact(aggregated_df, f"{split_name}_predictions_timeline.csv", artifact_dir)

    def _generate_visualizations(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_true_flat: np.ndarray,
        y_pred_flat: np.ndarray,
        aggregated_df: pd.DataFrame,
        artifact_context: str = "test",
    ) -> None:
        """
        Gera visualizações usando o módulo de visualização.

        Executado apenas no final do teste (~6-10s), não impacta treino.
        """
        try:
            from src.visualization.test_artifacts import EvaluationArtifactGenerator

            generator = EvaluationArtifactGenerator(
                mlflow_experiment=self.logger.experiment,
                run_id=self.logger.run_id,
            )

            # Atenção (se disponível)
            attention_weights = None
            if hasattr(self, "test_attention_weights") and self.test_attention_weights:
                try:
                    if isinstance(self.test_attention_weights[0], torch.Tensor):
                        attention_weights = torch.cat(self.test_attention_weights, dim=0).numpy()
                except Exception:
                    pass

            # Desvio padrão das previsões (se disponível)
            y_pred_std = None
            if self._test_outputs and "y_pred_std" in self._test_outputs[0]:
                try:
                    y_pred_std = np.concatenate(
                        [item["y_pred_std"] for item in self._test_outputs], axis=0
                    )
                except Exception:
                    pass

            # Métricas por estação (pré-calculadas para evitar recálculo)
            station_metrics = {}
            for station in aggregated_df["station"].unique():
                if station == "unknown":
                    continue
                station_df = aggregated_df[aggregated_df["station"] == station]
                y_true_st = station_df["y_true"].values
                y_pred_st = station_df["y_pred"].values.clip(min=0)
                station_metrics[station] = self._compute_overall_metrics(y_true_st, y_pred_st)

            # Extrair datetimes para análise temporal
            datetimes = None
            try:
                datetimes = aggregated_df["datetime"].values
            except Exception:
                pass

            # Extrair estações por amostra (para separar artefatos por estação)
            sample_stations = None
            try:
                stations_list = [item["station"] for item in self._test_outputs if len(item["station"]) > 0]
                if stations_list:
                    sample_stations = np.concatenate(stations_list, axis=0)
                    if sample_stations.shape[0] != y_true.shape[0]:
                        sample_stations = None
            except Exception:
                sample_stations = None

            generator.generate_all(
                y_true=y_true,
                y_pred=y_pred,
                y_true_flat=y_true_flat,
                y_pred_flat=y_pred_flat,
                attention_weights=attention_weights,
                y_pred_std=y_pred_std,
                stations=aggregated_df["station"].values if "station" in aggregated_df.columns else None,
                sample_stations=sample_stations,
                station_metrics=station_metrics if len(station_metrics) > 1 else None,
                datetimes=datetimes,
                artifact_context=artifact_context,
            )

        except ImportError:
            print("AVISO: Módulo de visualização não disponível. Pulando gráficos.")
        except Exception as e:
            print(f"AVISO: Falha ao gerar visualizações: {e}")

    # =========================================================================
    # UTILIDADES
    # =========================================================================

    def _is_trainer_attached(self) -> bool:
        """Verifica se o trainer está anexado."""
        return getattr(self, "_trainer", None) is not None or getattr(self, "_fabric", None) is not None

    def _has_mlflow_logger(self) -> bool:
        """Verifica se há um logger MLflow ativo."""
        return self.logger is not None and isinstance(self.logger, MLFlowLogger)

    # =========================================================================
    # OTIMIZADOR
    # =========================================================================

    def configure_optimizers(self):
        """Configura otimizador AdamW com scheduler opcional."""
        # Usar fused optimizer quando disponível (10-20% mais rápido)
        use_fused = torch.cuda.is_available() and all(p.is_cuda for p in self.parameters())

        # Desabilitar fused se gradient clipping estiver ativo (incompatível)
        if use_fused and self.trainer is not None:
            grad_clip = getattr(self.trainer, "gradient_clip_val", None)
            if grad_clip is not None and grad_clip > 0:
                use_fused = False

        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.get("weight_decay", 0.0),
            fused=use_fused,
        )

        scheduler_cfg = self.hparams.get("scheduler", {"enabled": False})
        if not scheduler_cfg.get("enabled", False) or self.trainer.max_epochs is None:
            return optimizer

        warmup_epochs = scheduler_cfg.get("warmup_epochs", 5)
        max_epochs = self.trainer.max_epochs

        if warmup_epochs >= max_epochs:
            return optimizer

        # interval="step": aquecimento e decaimento avançam a cada atualização, e não a cada época
        # (com poucas atualizações por época, o aquecimento por época desperdiça a primeira época inteira)
        interval = str(scheduler_cfg.get("interval", "epoch")).lower()
        if interval == "step":
            total_steps = max(2, int(self.trainer.estimated_stepping_batches))
            warmup_steps = max(1, int(round(total_steps * warmup_epochs / max_epochs)))
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=self.hparams.lr * 0.01
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
            }

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-5, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs - warmup_epochs, eta_min=self.hparams.lr * 0.01
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1},
        }
