"""
Módulo base para modelos Lightning de previsão de PM2.5.

Este módulo contém a classe base abstrata que todos os modelos
de previsão herdam, com lógica comum de treinamento e avaliação.
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import lightning.pytorch as pl
from lightning.pytorch.loggers import MLFlowLogger
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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
    - "quantile": Quantile Loss (foca em percentil específico)
    - "combined": Asymmetric + L1 + GaussianNLL
    """

    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.gaussian_nll = nn.GaussianNLLLoss(full=True, reduction="mean")
        self._test_outputs: List[Dict] = []

        # Novas losses (inicializadas sob demanda em _init_loss_functions)
        self._asymmetric_loss: Optional[AsymmetricLoss] = None
        self._adaptive_loss: Optional[AdaptiveAsymmetricFocalLoss] = None
        self._quantile_loss: Optional[QuantileLoss] = None
        self._loss_initialized = False

    def _init_loss_functions(self):
        """Inicializa funções de loss baseado em hparams."""
        if self._loss_initialized:
            return

        # Configuração de loss via hparams
        loss_cfg = self.hparams.get("loss_config", {})
        if not isinstance(loss_cfg, dict):
            loss_cfg = {}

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

        # Determina tipo de loss a usar
        loss_cfg = self.hparams.get("loss_config", {})
        if not isinstance(loss_cfg, dict):
            loss_cfg = {}
        loss_type = loss_cfg.get("type", "default")

        # Calcula loss baseado no tipo configurado
        if loss_type == "asymmetric" and self._asymmetric_loss is not None:
            # Apenas Asymmetric Loss
            total_loss = self._asymmetric_loss(means_norm, y_norm)
            
        elif loss_type == "adaptive_asymmetric" and self._adaptive_loss is not None:
            # Calcular valor real para ponderação baseada em picos
            if mean_target.dim() == 1:
                mean_t = mean_target.unsqueeze(1)
                std_t = std_target.unsqueeze(1)
            else:
                mean_t, std_t = mean_target, std_target
                
            y_true_real = y_norm * std_t + mean_t
            
            if self.hparams.get("log_target", False):
                y_true_real = torch.expm1(y_true_real)
                
            total_loss = self._adaptive_loss(
                means_norm, 
                y_norm, 
                y_true_real=y_true_real
            )

        elif loss_type == "quantile" and self._quantile_loss is not None:
            # Apenas Quantile Loss
            total_loss = self._quantile_loss(means_norm, y_norm)

        elif loss_type == "mse":
            total_loss = (means_norm - y_norm).pow(2).mean()

        elif loss_type == "combined" and self._asymmetric_loss is not None:
            # Combinação: Asymmetric + L1 + GaussianNLL (com pesos configuráveis)
            asym_weight = loss_cfg.get("asymmetric_weight", 1.0)
            l1_weight = loss_cfg.get("l1_weight", 0.5)
            gnll_weight = loss_cfg.get("gnll_weight", 0.5)

            asym_loss = self._asymmetric_loss(means_norm, y_norm)
            l1_loss = self.l1_loss(means_norm, y_norm)
            gnll_loss = self.gaussian_nll(means_norm, y_norm, var_norm)

            total_loss = (asym_weight * asym_loss +
                          l1_weight * l1_loss +
                          gnll_weight * gnll_loss)
        else:
            # Default: L1 + Gaussian NLL (comportamento original)
            l1_loss = self.l1_loss(means_norm, y_norm)
            gnll_loss = self.gaussian_nll(means_norm, y_norm, var_norm)
            total_loss = l1_loss + gnll_loss

        # Métricas denormalizadas
        should_log_metrics = step_name != "train" or self.hparams.get("log_train_metrics", True)

        if should_log_metrics:
            means_denorm = means_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
            y_denorm = y_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)

            # Se estiver usando Log-Space, reverter com expm1 para métricas reais
            if self.hparams.get("log_target", False):
                means_denorm = torch.expm1(means_denorm)
                y_denorm = torch.expm1(y_denorm)

            with torch.no_grad():
                mae = torch.mean(torch.abs(means_denorm - y_denorm))
                rmse = torch.sqrt(torch.mean((means_denorm - y_denorm) ** 2))

        # Log métricas
        if self._is_trainer_attached():
            batch_size = y_norm.size(0)
            sync_dist = self.trainer.world_size > 1

            self.log(f"{step_name}/loss", total_loss, on_step=False, on_epoch=True,
                     prog_bar=True, sync_dist=sync_dist, batch_size=batch_size)

            if should_log_metrics:
                self.log(f"{step_name}/mae", mae, on_step=False, on_epoch=True,
                         prog_bar=True, sync_dist=sync_dist, batch_size=batch_size)
                self.log(f"{step_name}/rmse", rmse, on_step=False, on_epoch=True,
                         prog_bar=False, sync_dist=sync_dist, batch_size=batch_size)

        return total_loss

    def training_step(self, batch, batch_idx):
        return self._compute_loss_and_metrics(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._compute_loss_and_metrics(batch, "val")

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
            means_denorm = torch.expm1(means_denorm)
            y_denorm = torch.expm1(y_denorm)
            # Para desvio padrão no espaço log, a transformação é complexa (approx: std * exp(mu))
            # Mas como stds_norm é na escala normalizada do log, vamos apenas denormalizar a escala linear por enquanto
            # Ou melhor: stds_denorm já está na escala do log.
            # Se y = exp(x), dy = exp(x) dx. Então std_y approx y * std_x.
            # Vamos aplicar isso abaixo para y_pred_std se necessário.

        # Metadados opcionais
        batch_dates = batch.get("dates", [])
        batch_stations = batch.get("estacao", [])
        batch_size = y_norm.size(0)

        dates_arr = self._extract_dates(batch_dates, batch_size, y_norm.size(1))
        stations_arr = self._extract_stations(batch_stations, batch_size)

        # Armazenar para agregação
        test_entry = {
            "station": stations_arr,
            "dates": dates_arr,
            "y_pred": means_denorm.detach().cpu().numpy(),
            "y_true": y_denorm.detach().cpu().numpy(),
        }

        if self.hparams.get("log_test_artifacts", True):
            stds_denorm = stds_norm * std_target.unsqueeze(1)
            
            if self.hparams.get("log_target", False):
                # Propagação de incerteza: se Y = exp(X), sigma_Y approx Y * sigma_X
                stds_denorm = means_denorm * stds_denorm
                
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

        # Agregar dados adicionais
        aggregated_df = self._aggregate_predictions(y_true, y_pred, horizon)
        y_true_flat = aggregated_df["y_true"].values
        y_pred_flat = aggregated_df["y_pred"].values.clip(min=0)

        # 1. Métricas gerais
        overall_metrics = self._compute_overall_metrics(y_true_flat, y_pred_flat)
        self._log_overall_metrics(overall_metrics)

        # 2. Métricas por estação
        self._log_per_station_metrics(aggregated_df)

        # 3. Métricas por horizonte
        horizon_metrics = self._compute_horizon_metrics(y_true, y_pred)
        self._log_horizon_metrics(horizon_metrics, horizon)

        # 4. Baseline de persistência
        persistence = self._compute_persistence_baseline(y_true, overall_metrics["mae"])
        self._log_persistence_metrics(persistence)

        # 5. Salvar CSV de predições
        if should_log_artifacts:
            self._save_predictions_csv(aggregated_df)

        # 6. Gerar visualizações (delegado ao módulo de visualização)
        # Executado apenas no final do teste (~6-10s), não impacta treino
        if should_log_artifacts and self._has_mlflow_logger():
            self._generate_visualizations(y_true, y_pred, y_true_flat, y_pred_flat, aggregated_df)

    def _aggregate_predictions(
        self, y_true: np.ndarray, y_pred: np.ndarray, horizon: int
    ) -> pd.DataFrame:
        """Agrega predições em DataFrame."""
        dates_list = [item["dates"] for item in self._test_outputs if item["dates"].size > 0]
        stations_list = [item["station"] for item in self._test_outputs if len(item["station"]) > 0]

        num_samples = y_true.shape[0]

        dates = np.concatenate(dates_list, axis=0) if dates_list else \
            np.full((num_samples, horizon), np.datetime64("NaT"), dtype="datetime64[ns]")

        stations = np.concatenate(stations_list, axis=0) if stations_list else \
            np.array(["unknown"] * num_samples)

        df = pd.DataFrame({
            "datetime": dates.reshape(-1),
            "station": np.repeat(stations, horizon),
            "y_pred": y_pred.reshape(-1),
            "y_true": y_true.reshape(-1),
        })

        # Agregar por datetime+station (média se houver duplicatas)
        return df.groupby(["datetime", "station"]).mean().reset_index()

    def _compute_overall_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calcula métricas gerais."""
        return {
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "r2": r2_score(y_true, y_pred),
            "mbe": np.mean(y_pred - y_true),
        }

    def _log_overall_metrics(self, metrics: Dict[str, float]) -> None:
        """Loga métricas gerais no MLflow."""
        if not self._is_trainer_attached():
            return

        self.log("test/overall_mae", metrics["mae"], sync_dist=True)
        self.log("test/overall_rmse", metrics["rmse"], sync_dist=True)
        self.log("test/overall_r2", metrics["r2"], sync_dist=True)
        self.log("test/overall_mbe", metrics["mbe"], sync_dist=True)

    def _log_per_station_metrics(self, df: pd.DataFrame) -> None:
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

            self.log(f"test/{station}_mae", metrics["mae"], sync_dist=True)
            self.log(f"test/{station}_rmse", metrics["rmse"], sync_dist=True)
            self.log(f"test/{station}_r2", metrics["r2"], sync_dist=True)
            self.log(f"test/{station}_mbe", metrics["mbe"], sync_dist=True)

    def _compute_horizon_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, np.ndarray]:
        """Calcula métricas por horizonte de previsão."""
        epsilon = 1e-8
        abs_errors = np.abs(y_true - y_pred)
        sq_errors = np.square(y_true - y_pred)

        return {
            "mae": np.mean(abs_errors, axis=0),
            "rmse": np.sqrt(np.mean(sq_errors, axis=0)),
            "mape": np.mean(abs_errors / (np.abs(y_true) + epsilon), axis=0) * 100,
        }

    def _log_horizon_metrics(self, metrics: Dict[str, np.ndarray], horizon: int) -> None:
        """Loga métricas por horizonte no MLflow."""
        if not self._is_trainer_attached():
            return

        key_horizons = [1, 6, 12, 24]
        for h in key_horizons:
            if h <= horizon:
                idx = h - 1
                self.log(f"test/horizon_{h}_mae", metrics["mae"][idx], sync_dist=True)
                self.log(f"test/horizon_{h}_rmse", metrics["rmse"][idx], sync_dist=True)
                self.log(f"test/horizon_{h}_mape", metrics["mape"][idx], sync_dist=True)

    def _compute_persistence_baseline(self, y_true: np.ndarray, model_mae: float) -> Dict[str, float]:
        """Calcula baseline de persistência."""
        persistence_pred = np.repeat(y_true[:, 0:1], y_true.shape[1], axis=1)

        persistence_mae = np.mean(np.abs(y_true - persistence_pred))
        persistence_rmse = np.sqrt(np.mean(np.square(y_true - persistence_pred)))
        skill_score = 1.0 - (model_mae / persistence_mae) if persistence_mae > 0 else 0.0

        return {
            "mae": persistence_mae,
            "rmse": persistence_rmse,
            "skill_score": skill_score,
        }

    def _log_persistence_metrics(self, metrics: Dict[str, float]) -> None:
        """Loga métricas de persistência."""
        if not self._is_trainer_attached():
            return

        self.log("test/baseline_persistence_mae", metrics["mae"], sync_dist=True)
        self.log("test/baseline_persistence_rmse", metrics["rmse"], sync_dist=True)
        self.log("test/skill_score_mae", metrics["skill_score"], sync_dist=True)

    def _save_predictions_csv(self, df: pd.DataFrame) -> None:
        """Salva CSV de predições como artefato MLflow."""
        if not self._has_mlflow_logger():
            return

        try:
            path = "test_predictions.csv"
            df.to_csv(path, index=False)
            self.logger.experiment.log_artifact(self.logger.run_id, path, "test_outputs")
            os.remove(path)
        except Exception as e:
            print(f"AVISO: Falha ao salvar CSV de predições: {e}")

    def _generate_visualizations(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_true_flat: np.ndarray,
        y_pred_flat: np.ndarray,
        aggregated_df: pd.DataFrame,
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
