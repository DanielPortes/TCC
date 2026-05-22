# src/visualization/test_artifacts.py
"""
Gerador de artefatos de teste para avaliação de modelos.

Este módulo separa a lógica de visualização da lógica do modelo,
seguindo o princípio de Single Responsibility.

Gráficos gerados (todos no final do teste, sem impacto em treino):
1. Degradação por horizonte - MAE/RMSE vs horizonte de previsão
2. Previsão vs Real - série temporal comparativa
3. Scatter Real vs Previsto - correlação visual + linha ideal
4. Análise de Resíduos - histograma + Q-Q plot
5. Erro por Estação - comparação Cascata vs Piratininga
6. Previsão com Incerteza - banda de confiança (se std disponível)
7. Heatmap de Atenção - interpretabilidade (modelos seq2seq)

Uso:
    generator = TestArtifactGenerator(mlflow_client, run_id)
    generator.generate_all(y_true, y_pred, ...)
"""

from __future__ import annotations

import os
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from src.visualization.kaleido_runtime import ensure_kaleido_runtime

if TYPE_CHECKING:
    from mlflow.tracking import MlflowClient


@dataclass
class HorizonMetrics:
    """Métricas calculadas por horizonte de previsão."""

    steps: np.ndarray          # [1, 2, ..., horizon]
    mae: np.ndarray            # MAE por horizonte
    rmse: np.ndarray           # RMSE por horizonte
    mape: np.ndarray           # MAPE por horizonte

    @classmethod
    def from_predictions(cls, y_true: np.ndarray, y_pred: np.ndarray) -> "HorizonMetrics":
        """Calcula métricas por horizonte a partir de predições."""
        if y_true.ndim != 2:
            raise ValueError(f"y_true deve ser 2D, recebeu {y_true.ndim}D")

        horizon = y_true.shape[1]
        epsilon = 1e-8

        absolute_errors = np.abs(y_true - y_pred)
        squared_errors = np.square(y_true - y_pred)

        return cls(
            steps=np.arange(1, horizon + 1),
            mae=np.nanmean(absolute_errors, axis=0),
            rmse=np.sqrt(np.nanmean(squared_errors, axis=0)),
            mape=np.nanmean(absolute_errors / (np.abs(y_true) + epsilon), axis=0) * 100,
        )

    def to_dict(self) -> dict:
        """Converte para dicionário (para DataFrame/CSV)."""
        return {
            "horizon_step": self.steps,
            "mae": self.mae,
            "rmse": self.rmse,
            "mape": self.mape,
        }


@dataclass
class PersistenceBaseline:
    """Baseline de persistência (naive forecast)."""

    mae: float
    rmse: float
    skill_score: float  # 1 - (model_mae / persistence_mae)

    @classmethod
    def compute(cls, y_true: np.ndarray, model_mae: float) -> "PersistenceBaseline":
        """Calcula baseline de persistência."""
        # Persistência: previsão = primeiro valor da janela de saída
        # (proxy para último valor conhecido da entrada)
        persistence_pred = np.repeat(y_true[:, 0:1], y_true.shape[1], axis=1)

        persistence_mae = np.mean(np.abs(y_true - persistence_pred))
        persistence_rmse = np.sqrt(np.mean(np.square(y_true - persistence_pred)))

        skill = 1.0 - (model_mae / persistence_mae) if persistence_mae > 0 else 0.0

        return cls(mae=persistence_mae, rmse=persistence_rmse, skill_score=skill)


class EvaluationArtifactGenerator:
    """
    Gera artefatos visuais para avaliação de modelos.

    Todos os gráficos usam Plotly para interatividade e consistência.
    """

    # Configurações de estilo
    COLORS = {
        "primary": "#3498db",
        "secondary": "#e74c3c",
        "success": "#2ecc71",
        "warning": "#f39c12",
        "neutral": "#95a5a6",
    }

    LAYOUT_DEFAULTS = {
        "template": "plotly_white",
        "font": {"family": "Arial, sans-serif", "size": 12},
        "title_font": {"size": 16},
    }

    TIME_AXIS_SELECTOR = {
        "buttons": [
            {"count": 7, "label": "7d", "step": "day", "stepmode": "backward"},
            {"count": 1, "label": "1m", "step": "month", "stepmode": "backward"},
            {"count": 3, "label": "3m", "step": "month", "stepmode": "backward"},
            {"count": 6, "label": "6m", "step": "month", "stepmode": "backward"},
            {"count": 1, "label": "1a", "step": "year", "stepmode": "backward"},
            {"label": "Tudo", "step": "all"},
        ]
    }

    def __init__(self, mlflow_experiment, run_id: str):
        """
        Args:
            mlflow_experiment: Cliente MLflow experiment
            run_id: ID do run para salvar artefatos
        """
        self.experiment = mlflow_experiment
        self.run_id = run_id
        self._generation_errors = []

    def generate_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_true_flat: np.ndarray,
        y_pred_flat: np.ndarray,
        attention_weights: Optional[np.ndarray] = None,
        y_pred_std: Optional[np.ndarray] = None,
        stations: Optional[np.ndarray] = None,
        sample_stations: Optional[np.ndarray] = None,
        station_metrics: Optional[Dict[str, Dict[str, float]]] = None,
        datetimes: Optional[np.ndarray] = None,
        artifact_context: Optional[str] = None,
    ) -> None:
        """
        Gera todos os artefatos de teste.

        Tempo estimado: ~10-15 segundos (não impacta treino).

        Args:
            y_true: Array 2D (samples, horizon) de valores reais
            y_pred: Array 2D (samples, horizon) de previsões
            y_true_flat: Array 1D de valores reais (agregados)
            y_pred_flat: Array 1D de previsões (agregados)
            attention_weights: Opcional, pesos de atenção (samples, out_seq, in_seq)
            y_pred_std: Opcional, desvio padrão das previsões para intervalo de confiança
            stations: Opcional, array de nomes das estações por linha agregada
            sample_stations: Opcional, array de nomes das estações por amostra (2D)
            station_metrics: Opcional, métricas pré-calculadas por estação
            datetimes: Opcional, array de datetimes para análise temporal
            artifact_context: Opcional, contexto para separar artefatos (ex: validation/test)
        """
        station_list = self._resolve_station_list(stations, sample_stations)
        has_multiple_stations = len(station_list) > 1
        y_pred_report = np.clip(np.asarray(y_pred, dtype=float), a_min=0.0, a_max=None)
        context = self._sanitize_station_name(artifact_context) if artifact_context else ""
        plot_dir = f"plots/{context}" if context else "plots"
        output_dir = f"{context}_outputs" if context else "test_outputs"

        def plot_path(name: str) -> str:
            return f"{plot_dir}/{name}"

        def output_path(name: str) -> str:
            return f"{output_dir}/{name}"

        y_pred_std_flat = None
        if y_pred_std is not None:
            flat = y_pred_std.flatten()
            if len(flat) == len(y_true_flat):
                y_pred_std_flat = flat

        # =====================================================================
        # GRÁFICOS ESSENCIAIS (separados por estação quando aplicável)
        # =====================================================================
        if has_multiple_stations:
            sample_stations_ok = sample_stations is not None and len(sample_stations) == len(y_true)
            stations_ok = stations is not None and len(stations) == len(y_true_flat)

            for station in station_list:
                tag = self._sanitize_station_name(station)
                title_suffix = f" - {station}"

                # 1. Degradação por horizonte + métricas por horizonte (por estação)
                if sample_stations_ok:
                    mask_samples = sample_stations == station
                    y_true_st = y_true[mask_samples]
                    y_pred_st = y_pred_report[mask_samples]
                    if y_true_st.size > 0:
                        try:
                            horizon_metrics = HorizonMetrics.from_predictions(y_true_st, y_pred_st)
                            self._safe_call(
                                f"horizon_degradation_plot_{station}",
                                self._save_horizon_degradation_plot,
                                horizon_metrics,
                                filename=plot_path(f"horizon_degradation_{tag}.html"),
                                title_suffix=title_suffix,
                            )
                            self._safe_call(
                                f"horizon_metrics_csv_{station}",
                                self._save_horizon_metrics_csv,
                                horizon_metrics,
                                filename=output_path(f"per_horizon_metrics_{tag}.csv"),
                            )
                        except Exception as exc:
                            self._record_generation_error(f"horizon_metrics_{station}", exc)

                        self._safe_call(
                            f"horizon_error_boxplot_{station}",
                            self._save_horizon_boxplot,
                            y_true_st,
                            y_pred_st,
                            filename=plot_path(f"horizon_error_boxplot_{tag}.html"),
                            title_suffix=title_suffix,
                        )

                # 2. Previsão vs Real - série temporal (por estação)
                if stations_ok:
                    mask_flat = stations == station
                    y_true_flat_st = y_true_flat[mask_flat]
                    y_pred_flat_st = y_pred_flat[mask_flat]
                    if y_true_flat_st.size > 0:
                        self._safe_call(
                            f"prediction_comparison_plot_full_{station}",
                            self._save_prediction_comparison_plot,
                            y_true_flat_st,
                            y_pred_flat_st,
                            y_pred_std=y_pred_std_flat[mask_flat] if y_pred_std_flat is not None else None,
                            datetimes=datetimes[mask_flat] if datetimes is not None else None,
                            filename=plot_path(f"prediction_vs_actual_full_{tag}.html"),
                            title_suffix=title_suffix,
                        )
                        self._safe_call(
                            f"prediction_comparison_plot_168_{station}",
                            self._save_prediction_comparison_plot,
                            y_true_flat_st,
                            y_pred_flat_st,
                            sample_size=168,
                            y_pred_std=y_pred_std_flat[mask_flat] if y_pred_std_flat is not None else None,
                            datetimes=datetimes[mask_flat] if datetimes is not None else None,
                            filename=plot_path(f"prediction_vs_actual_168_{tag}.html"),
                            title_suffix=title_suffix,
                        )

                        # 3. Scatter Real vs Previsto
                        self._safe_call(
                            f"scatter_plot_{station}",
                            self._save_scatter_plot,
                            y_true_flat_st,
                            y_pred_flat_st,
                            filename=plot_path(f"scatter_real_vs_pred_{tag}.html"),
                            title_suffix=title_suffix,
                        )

                        # 4. Análise de resíduos
                        self._safe_call(
                            f"residual_analysis_plot_{station}",
                            self._save_residual_analysis_plot,
                            y_true_flat_st,
                            y_pred_flat_st,
                            filename=plot_path(f"residual_analysis_{tag}.html"),
                            title_suffix=title_suffix,
                        )

                        # 5. Erro por nível de PM2.5
                        self._safe_call(
                            f"error_by_pollution_level_{station}",
                            self._save_error_by_pollution_level,
                            y_true_flat_st,
                            y_pred_flat_st,
                            filename=plot_path(f"error_by_pollution_level_{tag}.html"),
                            title_suffix=title_suffix,
                        )

                        # 6. Análise temporal
                        if datetimes is not None and len(datetimes) == len(y_true_flat):
                            dt_station = datetimes[mask_flat]
                            self._safe_call(
                                f"error_by_hour_{station}",
                                self._save_error_by_hour,
                                y_true_flat_st,
                                y_pred_flat_st,
                                dt_station,
                                filename=plot_path(f"error_by_hour_{tag}.html"),
                                title_suffix=title_suffix,
                            )
                            self._safe_call(
                                f"error_heatmap_hour_dayofweek_{station}",
                                self._save_error_heatmap_hour_dayofweek,
                                y_true_flat_st,
                                y_pred_flat_st,
                                dt_station,
                                filename=plot_path(f"error_heatmap_hour_dayofweek_{tag}.html"),
                                title_suffix=title_suffix,
                            )
                            self._safe_call(
                                f"error_by_month_{station}",
                                self._save_error_by_month,
                                y_true_flat_st,
                                y_pred_flat_st,
                                dt_station,
                                filename=plot_path(f"error_by_month_{tag}.html"),
                                title_suffix=title_suffix,
                            )

                # 7. Heatmap de atenção (por estação, se disponível)
                if attention_weights is not None and len(attention_weights) > 0 and sample_stations_ok:
                    mask_samples = sample_stations == station
                    if mask_samples.any():
                        y_true_st = y_true[mask_samples]
                        y_pred_st = y_pred_report[mask_samples]
                        attn_st = attention_weights[mask_samples]
                        errors = np.mean(np.abs(y_true_st - y_pred_st), axis=1)
                        best_idx = int(np.argmin(errors))
                        worst_idx = int(np.argmax(errors))
                        self._safe_call(
                            f"attention_heatmap_best_case_{station}",
                            self._save_attention_heatmap,
                            attn_st[best_idx],
                            "best_case",
                            filename=plot_path(f"attention_heatmap_best_case_{tag}.html"),
                            title_suffix=title_suffix,
                        )
                        self._safe_call(
                            f"attention_heatmap_worst_case_{station}",
                            self._save_attention_heatmap,
                            attn_st[worst_idx],
                            "worst_case",
                            filename=plot_path(f"attention_heatmap_worst_case_{tag}.html"),
                            title_suffix=title_suffix,
                        )

        else:
            # =====================================================================
            # GRÁFICOS ESSENCIAIS (modo único / sem estação)
            # =====================================================================
            horizon_metrics = None
            try:
                horizon_metrics = HorizonMetrics.from_predictions(y_true, y_pred_report)
            except Exception as exc:
                self._record_generation_error("horizon_metrics", exc)

            if horizon_metrics is not None:
                self._safe_call(
                    "horizon_degradation_plot",
                    self._save_horizon_degradation_plot,
                    horizon_metrics,
                    filename=plot_path("horizon_degradation.html"),
                )
                self._safe_call(
                    "horizon_metrics_csv",
                    self._save_horizon_metrics_csv,
                    horizon_metrics,
                    filename=output_path("per_horizon_metrics.csv"),
                )

            self._safe_call(
                "horizon_error_boxplot",
                self._save_horizon_boxplot,
                y_true,
                y_pred_report,
                filename=plot_path("horizon_error_boxplot.html"),
            )
            self._safe_call(
                "prediction_comparison_plot_full",
                self._save_prediction_comparison_plot,
                y_true_flat,
                y_pred_flat,
                y_pred_std=y_pred_std_flat,
                datetimes=datetimes,
                filename=plot_path("prediction_vs_actual_full.html"),
            )
            self._safe_call(
                "prediction_comparison_plot_168",
                self._save_prediction_comparison_plot,
                y_true_flat,
                y_pred_flat,
                sample_size=168,
                y_pred_std=y_pred_std_flat,
                datetimes=datetimes,
                filename=plot_path("prediction_vs_actual_168.html"),
            )
            self._safe_call(
                "scatter_plot",
                self._save_scatter_plot,
                y_true_flat,
                y_pred_flat,
                filename=plot_path("scatter_real_vs_pred.html"),
            )
            self._safe_call(
                "residual_analysis_plot",
                self._save_residual_analysis_plot,
                y_true_flat,
                y_pred_flat,
                filename=plot_path("residual_analysis.html"),
            )
            self._safe_call(
                "error_by_pollution_level",
                self._save_error_by_pollution_level,
                y_true_flat,
                y_pred_flat,
                filename=plot_path("error_by_pollution_level.html"),
            )

            if datetimes is not None and len(datetimes) > 0:
                self._safe_call(
                    "error_by_hour",
                    self._save_error_by_hour,
                    y_true_flat,
                    y_pred_flat,
                    datetimes,
                    filename=plot_path("error_by_hour.html"),
                )
                self._safe_call(
                    "error_heatmap_hour_dayofweek",
                    self._save_error_heatmap_hour_dayofweek,
                    y_true_flat,
                    y_pred_flat,
                    datetimes,
                    filename=plot_path("error_heatmap_hour_dayofweek.html"),
                )
                self._safe_call(
                    "error_by_month",
                    self._save_error_by_month,
                    y_true_flat,
                    y_pred_flat,
                    datetimes,
                    filename=plot_path("error_by_month.html"),
                )

            if attention_weights is not None and len(attention_weights) > 0:
                errors = np.mean(np.abs(y_true - y_pred), axis=1)
                best_idx = int(np.argmin(errors))
                worst_idx = int(np.argmax(errors))
                self._safe_call(
                    "attention_heatmap_best_case",
                    self._save_attention_heatmap,
                    attention_weights[best_idx],
                    "best_case",
                    filename=plot_path("attention_heatmap_best_case.html"),
                )
                self._safe_call(
                    "attention_heatmap_worst_case",
                    self._save_attention_heatmap,
                    attention_weights[worst_idx],
                    "worst_case",
                    filename=plot_path("attention_heatmap_worst_case.html"),
                )

            if station_metrics and len(station_metrics) > 1:
                self._safe_call(
                    "station_comparison_plot",
                    self._save_station_comparison_plot,
                    station_metrics,
                    filename=plot_path("station_comparison.html"),
                )

        self._log_generation_errors()

    def _safe_call(self, name: str, fn, *args, **kwargs) -> None:
        """Executa chamada de geração com captura de erros."""
        try:
            fn(*args, **kwargs)
        except Exception as exc:
            self._record_generation_error(name, exc)

    def _record_generation_error(self, name: str, exc: Exception) -> None:
        """Registra erro de geração com traceback."""
        trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self._generation_errors.append({"name": name, "error": str(exc), "trace": trace})
        print(f"AVISO: Falha ao gerar artefato '{name}': {exc}")
        print(trace)

    def _log_generation_errors(self) -> None:
        """Salva relatório de erros de geração como artefato."""
        if not self._generation_errors:
            return

        path = "artifact_generation_errors.txt"
        with open(path, "w", encoding="utf-8") as handle:
            for entry in self._generation_errors:
                handle.write(f"artifact={entry['name']}\n")
                handle.write(f"error={entry['error']}\n")
                handle.write(entry["trace"])
                handle.write("\n")

        self.experiment.log_artifact(self.run_id, path, "test_outputs")
        os.remove(path)

    def _save_horizon_degradation_plot(
        self,
        metrics: HorizonMetrics,
        filename: str = "plots/horizon_degradation.html",
        title_suffix: str = "",
    ) -> None:
        """Gera gráfico de degradação do erro por horizonte."""
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=metrics.steps,
            y=metrics.mae,
            mode="lines+markers",
            name="MAE",
            line={"color": self.COLORS["primary"], "width": 2},
            marker={"size": 6},
        ))

        fig.add_trace(go.Scatter(
            x=metrics.steps,
            y=metrics.rmse,
            mode="lines+markers",
            name="RMSE",
            line={"color": self.COLORS["secondary"], "width": 2},
            marker={"size": 6},
        ))

        fig.update_layout(
            **self.LAYOUT_DEFAULTS,
            title=f"Degradação do Erro por Horizonte de Previsão{title_suffix}",
            xaxis_title="Horizonte de Previsão (horas)",
            yaxis_title="Erro (μg/m³)",
            legend={"yanchor": "top", "y": 0.99, "xanchor": "left", "x": 0.01},
            hovermode="x unified",
        )

        self._log_figure(fig, filename)

    def _save_horizon_metrics_csv(
        self,
        metrics: HorizonMetrics,
        filename: str = "test_outputs/per_horizon_metrics.csv",
    ) -> None:
        """Salva métricas por horizonte em CSV."""
        import pandas as pd

        df = pd.DataFrame(metrics.to_dict())
        path = os.path.basename(filename) or "per_horizon_metrics.csv"
        df.to_csv(path, index=False)
        artifact_dir = os.path.dirname(filename) or "test_outputs"
        self.experiment.log_artifact(self.run_id, path, artifact_dir)
        os.remove(path)

    def _save_prediction_comparison_plot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sample_size: Optional[int] = None,
        y_pred_std: Optional[np.ndarray] = None,
        datetimes: Optional[np.ndarray] = None,
        filename: str = "plots/prediction_vs_actual.html",
        title_suffix: str = "",
    ) -> None:
        """Gera gráfico de previsão vs real com intervalo de confiança opcional."""
        # Por padrão, plota a série temporal completa. sample_size fica disponível
        # apenas para chamadas explícitas que precisem de uma prévia menor.
        n_samples = len(y_true)
        full_series = sample_size is None
        sample_size = n_samples if full_series else min(sample_size, n_samples)
        start_idx = 0 if full_series else max(0, n_samples // 2 - sample_size // 2)
        end_idx = start_idx + sample_size

        time_axis = np.arange(sample_size)
        y_true_sample = y_true[start_idx:end_idx]
        y_pred_sample = y_pred[start_idx:end_idx]
        xaxis_title = "Tempo (horas)"
        xaxis_type = None

        if datetimes is not None and len(datetimes) == len(y_true):
            time_axis = datetimes[start_idx:end_idx]
            xaxis_title = "Data"
            xaxis_type = "date"

        fig = go.Figure()

        # Intervalo de confiança (95% ≈ 1.96 * std)
        if y_pred_std is not None:
            std_sample = y_pred_std[start_idx:end_idx]
            upper_bound = y_pred_sample + 1.96 * std_sample
            lower_bound = np.maximum(0, y_pred_sample - 1.96 * std_sample)

            fig.add_trace(go.Scatter(
                x=np.concatenate([time_axis, time_axis[::-1]]),
                y=np.concatenate([upper_bound, lower_bound[::-1]]),
                fill="toself",
                fillcolor="rgba(231, 76, 60, 0.2)",
                line={"color": "rgba(255,255,255,0)"},
                name="IC 95%",
                showlegend=True,
            ))

        fig.add_trace(go.Scatter(
            x=time_axis,
            y=y_true_sample,
            mode="lines",
            name="Real",
            line={"color": self.COLORS["primary"], "width": 2},
        ))

        fig.add_trace(go.Scatter(
            x=time_axis,
            y=y_pred_sample,
            mode="lines",
            name="Previsão",
            line={"color": self.COLORS["secondary"], "width": 2, "dash": "dash"},
        ))

        fig.update_layout(
            **self.LAYOUT_DEFAULTS,
            title=(
                f"Previsão vs Real (série completa, {sample_size} pontos){title_suffix}"
                if full_series
                else f"Previsão vs Real (amostra de {sample_size}h){title_suffix}"
            ),
            xaxis_title=xaxis_title,
            xaxis_type=xaxis_type,
            yaxis_title="PM2.5 (μg/m³)",
            legend={"yanchor": "top", "y": 0.99, "xanchor": "right", "x": 0.99},
            hovermode="x unified",
        )

        if xaxis_type == "date":
            self._add_time_axis_controls(fig)

        self._log_figure(fig, filename)

    def _add_time_axis_controls(self, fig: go.Figure) -> None:
        """Adiciona range slider e seletores rápidos em plots temporais."""
        fig.update_xaxes(
            rangeselector=self.TIME_AXIS_SELECTOR,
            rangeslider={"visible": True},
            type="date",
        )

    @staticmethod
    def _sanitize_station_name(station: str) -> str:
        safe = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(station))
        return "_".join(filter(None, safe.split("_")))

    def _resolve_station_list(
        self,
        stations: Optional[np.ndarray],
        sample_stations: Optional[np.ndarray],
    ) -> list[str]:
        station_list = []
        if stations is not None:
            station_list.extend([st for st in np.unique(stations) if st != "unknown"])
        if sample_stations is not None:
            station_list.extend([st for st in np.unique(sample_stations) if st != "unknown"])
        if not station_list:
            return []
        seen = set()
        ordered = []
        for st in station_list:
            if st in seen:
                continue
            ordered.append(st)
            seen.add(st)
        return ordered

    def _save_scatter_plot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        filename: str = "plots/scatter_real_vs_pred.html",
        title_suffix: str = "",
    ) -> None:
        """Gera scatter plot Real vs Previsto com linha ideal e métricas."""
        # Calcular métricas para exibir no gráfico
        correlation = np.corrcoef(y_true, y_pred)[0, 1]
        r2 = correlation ** 2

        fig = go.Figure()

        # Scatter points (subsample se muitos pontos para performance)
        max_points = 5000
        if len(y_true) > max_points:
            idx = np.random.choice(len(y_true), max_points, replace=False)
            y_true_plot = y_true[idx]
            y_pred_plot = y_pred[idx]
        else:
            y_true_plot = y_true
            y_pred_plot = y_pred

        fig.add_trace(go.Scatter(
            x=y_true_plot,
            y=y_pred_plot,
            mode="markers",
            name="Previsões",
            marker={
                "size": 3,
                "color": self.COLORS["primary"],
                "opacity": 0.4,
            },
        ))

        # Linha ideal (y = x)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal (y=x)",
            line={"color": self.COLORS["secondary"], "dash": "dash", "width": 2},
        ))

        # Linha de regressão
        slope, intercept = np.polyfit(y_true, y_pred, 1)
        regression_line = slope * np.array([min_val, max_val]) + intercept
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=regression_line,
            mode="lines",
            name=f"Regressão (R²={r2:.3f})",
            line={"color": self.COLORS["success"], "width": 2},
        ))

        fig.update_layout(
            **self.LAYOUT_DEFAULTS,
            title=f"Scatter: Real vs Previsto (r={correlation:.3f}){title_suffix}",
            xaxis_title="PM2.5 Real (μg/m³)",
            yaxis_title="PM2.5 Previsto (μg/m³)",
            legend={"yanchor": "top", "y": 0.99, "xanchor": "left", "x": 0.01},
        )

        # Manter aspecto quadrado
        fig.update_xaxes(scaleanchor="y", scaleratio=1)

        self._log_figure(fig, filename)

    def _save_station_comparison_plot(
        self,
        station_metrics: Dict[str, Dict[str, float]],
        filename: str = "plots/station_comparison.html",
    ) -> None:
        """Gera gráfico comparando métricas por estação."""
        stations = list(station_metrics.keys())
        if len(stations) < 2:
            return  # Não faz sentido comparar 1 estação

        metrics_to_plot = ["mae", "rmse", "mape", "r2"]
        metric_labels = {
            "mae": "MAE (μg/m³)",
            "rmse": "RMSE (μg/m³)",
            "mape": "MAPE (%)",
            "r2": "R²",
        }

        fig = make_subplots(
            rows=1, cols=4,
            subplot_titles=[metric_labels[m] for m in metrics_to_plot],
        )

        colors = [
            self.COLORS["primary"],
            self.COLORS["secondary"],
            self.COLORS["warning"],
            self.COLORS["success"],
        ]

        for i, metric in enumerate(metrics_to_plot):
            values = [station_metrics[st].get(metric, 0) for st in stations]

            fig.add_trace(
                go.Bar(
                    x=stations,
                    y=values,
                    name=metric.upper(),
                    marker_color=colors[i],
                    text=[f"{v:.3f}" for v in values],
                    textposition="outside",
                    showlegend=False,
                ),
                row=1, col=i+1,
            )

        fig.update_layout(
            **self.LAYOUT_DEFAULTS,
            title="Comparação de Performance por Estação",
            height=400,
        )

        self._log_figure(fig, filename)

    def _save_residual_analysis_plot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        filename: str = "plots/residual_analysis.html",
        title_suffix: str = "",
    ) -> None:
        """Gera gráfico de análise de resíduos (histograma + Q-Q plot)."""
        residuals = y_pred - y_true
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Distribuição dos Resíduos", "Q-Q Plot"),
        )

        # Histograma
        fig.add_trace(
            go.Histogram(
                x=residuals,
                nbinsx=50,
                name="Resíduos",
                marker_color=self.COLORS["primary"],
                opacity=0.7,
                histnorm="probability density",
            ),
            row=1, col=1,
        )

        # Linha vertical no zero
        fig.add_vline(x=0, line_dash="dash", line_color=self.COLORS["secondary"], row=1, col=1)

        # Linha vertical na média
        fig.add_vline(
            x=mean_residual,
            line_dash="solid",
            line_color=self.COLORS["warning"],
            annotation_text=f"Média: {mean_residual:.2f}",
            row=1, col=1,
        )

        # Q-Q Plot
        sorted_residuals = np.sort(residuals)
        n = len(sorted_residuals)
        theoretical_quantiles = np.linspace(0.001, 0.999, n)
        theoretical_values = stats.norm.ppf(theoretical_quantiles) * std_residual + mean_residual

        fig.add_trace(
            go.Scatter(
                x=theoretical_values,
                y=sorted_residuals,
                mode="markers",
                name="Quantis",
                marker={"size": 2, "color": self.COLORS["primary"], "opacity": 0.5},
            ),
            row=1, col=2,
        )

        # Linha de referência (ideal)
        min_val = min(theoretical_values.min(), sorted_residuals.min())
        max_val = max(theoretical_values.max(), sorted_residuals.max())
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Ideal",
                line={"color": self.COLORS["secondary"], "dash": "dash"},
            ),
            row=1, col=2,
        )

        fig.update_layout(
            **self.LAYOUT_DEFAULTS,
            title=f"Análise de Resíduos{title_suffix}",
            showlegend=False,
        )

        fig.update_xaxes(title_text="Resíduo (Previsão - Real)", row=1, col=1)
        fig.update_yaxes(title_text="Densidade", row=1, col=1)
        fig.update_xaxes(title_text="Quantis Teóricos (Normal)", row=1, col=2)
        fig.update_yaxes(title_text="Quantis Observados", row=1, col=2)

        self._log_figure(fig, filename)

    def _save_horizon_boxplot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        filename: str = "plots/horizon_error_boxplot.html",
        title_suffix: str = "",
    ) -> None:
        """Gera boxplot de erros absolutos por horizonte (mostra distribuição, não só média)."""
        horizon = y_true.shape[1]
        abs_errors = np.abs(y_true - y_pred)

        # Selecionar horizontes representativos para não sobrecarregar o gráfico
        if horizon <= 12:
            selected_horizons = list(range(horizon))
        else:
            # Selecionar ~12 horizontes espaçados uniformemente
            selected_horizons = list(range(0, horizon, max(1, horizon // 12)))
            if horizon - 1 not in selected_horizons:
                selected_horizons.append(horizon - 1)

        fig = go.Figure()

        for h in selected_horizons:
            fig.add_trace(go.Box(
                y=abs_errors[:, h],
                name=f"h{h+1}",
                marker_color=self.COLORS["primary"],
                boxpoints=False,  # Não mostrar outliers individuais (performance)
            ))

        fig.update_layout(
            **self.LAYOUT_DEFAULTS,
            title=f"Distribuição do Erro Absoluto por Horizonte{title_suffix}",
            xaxis_title="Horizonte de Previsão",
            yaxis_title="Erro Absoluto (μg/m³)",
            showlegend=False,
        )

        self._log_figure(fig, filename)

    def _save_error_by_pollution_level(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        filename: str = "plots/error_by_pollution_level.html",
        title_suffix: str = "",
    ) -> None:
        """Gera análise de erro por nível de poluição (baixo/médio/alto)."""
        # Definir thresholds baseados em padrões de qualidade do ar
        # PM2.5: <12 (bom), 12-35 (moderado), >35 (ruim) - padrões EPA
        thresholds = [0, 12, 35, np.inf]
        labels = ["Baixo (<12)", "Moderado (12-35)", "Alto (>35)"]
        colors = [self.COLORS["success"], self.COLORS["warning"], self.COLORS["secondary"]]

        errors = np.abs(y_pred - y_true)

        # Calcular métricas por categoria
        categories_data = []
        for i in range(len(labels)):
            mask = (y_true >= thresholds[i]) & (y_true < thresholds[i + 1])
            if mask.sum() > 0:
                cat_errors = errors[mask]
                categories_data.append({
                    "label": labels[i],
                    "count": mask.sum(),
                    "mae": np.mean(cat_errors),
                    "std": np.std(cat_errors),
                    "median": np.median(cat_errors),
                    "color": colors[i],
                })

        if not categories_data:
            return

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("MAE por Nível de PM2.5", "Distribuição de Amostras"),
            specs=[[{"type": "xy"}, {"type": "domain"}]],
        )

        # Gráfico de barras - MAE
        fig.add_trace(
            go.Bar(
                x=[d["label"] for d in categories_data],
                y=[d["mae"] for d in categories_data],
                error_y={"type": "data", "array": [d["std"] for d in categories_data]},
                marker_color=[d["color"] for d in categories_data],
                text=[f'{d["mae"]:.2f}' for d in categories_data],
                textposition="outside",
                showlegend=False,
            ),
            row=1, col=1,
        )

        # Gráfico de pizza - distribuição
        fig.add_trace(
            go.Pie(
                labels=[d["label"] for d in categories_data],
                values=[d["count"] for d in categories_data],
                marker_colors=[d["color"] for d in categories_data],
                textinfo="percent+label",
                showlegend=False,
            ),
            row=1, col=2,
        )

        fig.update_layout(
            **self.LAYOUT_DEFAULTS,
            title=f"Análise de Erro por Nível de Poluição PM2.5{title_suffix}",
            height=400,
        )

        fig.update_yaxes(title_text="MAE (μg/m³)", row=1, col=1)

        self._log_figure(fig, filename)

    def _save_error_by_hour(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        datetimes: np.ndarray,
        filename: str = "plots/error_by_hour.html",
        title_suffix: str = "",
    ) -> None:
        """Gera análise de erro por hora do dia (sazonalidade diária)."""
        import pandas as pd

        try:
            # Converter para pandas datetime se necessário
            if not isinstance(datetimes, pd.DatetimeIndex):
                datetimes = pd.to_datetime(datetimes)

            hours = datetimes.hour
            errors = np.abs(y_pred - y_true)

            # Calcular MAE por hora
            hour_mae = []
            hour_std = []
            for h in range(24):
                mask = hours == h
                if mask.sum() > 0:
                    hour_mae.append(np.mean(errors[mask]))
                    hour_std.append(np.std(errors[mask]))
                else:
                    hour_mae.append(np.nan)
                    hour_std.append(np.nan)

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=list(range(24)),
                y=hour_mae,
                mode="lines+markers",
                name="MAE",
                line={"color": self.COLORS["primary"], "width": 2},
                marker={"size": 8},
                error_y={"type": "data", "array": hour_std, "visible": True},
            ))

            # Destacar horários de pico (manhã e fim de tarde)
            fig.add_vrect(x0=6, x1=9, fillcolor="rgba(255, 193, 7, 0.2)",
                          line_width=0, annotation_text="Pico manhã")
            fig.add_vrect(x0=17, x1=20, fillcolor="rgba(255, 193, 7, 0.2)",
                          line_width=0, annotation_text="Pico tarde")

            fig.update_layout(
                **self.LAYOUT_DEFAULTS,
                title=f"Erro por Hora do Dia (Sazonalidade Diária){title_suffix}",
                xaxis_title="Hora do Dia",
                yaxis_title="MAE (μg/m³)",
                xaxis={"tickmode": "linear", "tick0": 0, "dtick": 2},
            )

            self._log_figure(fig, filename)

        except Exception as e:
            print(f"AVISO: Falha ao gerar gráfico de erro por hora: {e}")

    def _save_error_heatmap_hour_dayofweek(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        datetimes: np.ndarray,
        filename: str = "plots/error_heatmap_hour_dayofweek.html",
        title_suffix: str = "",
    ) -> None:
        """Gera heatmap de erro: hora do dia x dia da semana."""
        import pandas as pd

        try:
            if not isinstance(datetimes, pd.DatetimeIndex):
                datetimes = pd.to_datetime(datetimes)

            hours = datetimes.hour
            dayofweek = datetimes.dayofweek
            errors = np.abs(y_pred - y_true)

            # Criar matriz 7x24 (dias x horas)
            heatmap_data = np.zeros((7, 24))
            counts = np.zeros((7, 24))

            for h, d, e in zip(hours, dayofweek, errors):
                heatmap_data[d, h] += e
                counts[d, h] += 1

            # Média
            with np.errstate(divide='ignore', invalid='ignore'):
                heatmap_data = np.where(counts > 0, heatmap_data / counts, np.nan)

            days = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta", "Sábado", "Domingo"]

            fig = go.Figure(data=go.Heatmap(
                z=heatmap_data,
                x=list(range(24)),
                y=days,
                colorscale="RdYlGn_r",  # Vermelho = alto erro, verde = baixo
                colorbar={"title": "MAE"},
            ))

            fig.update_layout(
                **self.LAYOUT_DEFAULTS,
                title=f"Padrão de Erro: Hora x Dia da Semana{title_suffix}",
                xaxis_title="Hora do Dia",
                yaxis_title="Dia da Semana",
                xaxis={"tickmode": "linear", "tick0": 0, "dtick": 2},
            )

            self._log_figure(fig, filename)

        except Exception as e:
            print(f"AVISO: Falha ao gerar heatmap hora x dia: {e}")

    def _save_error_by_month(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        datetimes: np.ndarray,
        filename: str = "plots/error_by_month.html",
        title_suffix: str = "",
    ) -> None:
        """Gera análise de erro por mês (sazonalidade anual)."""
        import pandas as pd

        try:
            if not isinstance(datetimes, pd.DatetimeIndex):
                datetimes = pd.to_datetime(datetimes)

            months = datetimes.month
            errors = np.abs(y_pred - y_true)

            month_names = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
                           "Jul", "Ago", "Set", "Out", "Nov", "Dez"]

            # Calcular MAE por mês
            month_mae = []
            month_std = []
            for m in range(1, 13):
                mask = months == m
                if mask.sum() > 0:
                    month_mae.append(np.mean(errors[mask]))
                    month_std.append(np.std(errors[mask]))
                else:
                    month_mae.append(np.nan)
                    month_std.append(np.nan)

            # Cores por estação (verão, outono, inverno, primavera no hemisfério sul)
            # Verão: Dez-Fev, Outono: Mar-Mai, Inverno: Jun-Ago, Primavera: Set-Nov
            season_colors = [
                self.COLORS["secondary"],  # Jan - verão
                self.COLORS["secondary"],  # Fev - verão
                self.COLORS["warning"],    # Mar - outono
                self.COLORS["warning"],    # Abr - outono
                self.COLORS["warning"],    # Mai - outono
                self.COLORS["primary"],    # Jun - inverno
                self.COLORS["primary"],    # Jul - inverno
                self.COLORS["primary"],    # Ago - inverno
                self.COLORS["success"],    # Set - primavera
                self.COLORS["success"],    # Out - primavera
                self.COLORS["success"],    # Nov - primavera
                self.COLORS["secondary"],  # Dez - verão
            ]

            fig = go.Figure()

            fig.add_trace(go.Bar(
                x=month_names,
                y=month_mae,
                error_y={"type": "data", "array": month_std, "visible": True},
                marker_color=season_colors,
                text=[f'{m:.2f}' if not np.isnan(m) else '' for m in month_mae],
                textposition="outside",
            ))

            fig.update_layout(
                **self.LAYOUT_DEFAULTS,
                title=f"Erro por Mês (Sazonalidade Anual){title_suffix}",
                xaxis_title="Mês",
                yaxis_title="MAE (μg/m³)",
                showlegend=False,
            )

            # Adicionar legenda de estações
            fig.add_annotation(
                text="<b>Estações:</b> 🔴 Verão | 🟠 Outono | 🔵 Inverno | 🟢 Primavera",
                xref="paper", yref="paper",
                x=0.5, y=-0.15,
                showarrow=False,
                font={"size": 10},
            )

            self._log_figure(fig, filename)

        except Exception as e:
            print(f"AVISO: Falha ao gerar gráfico de erro por mês: {e}")

    def _save_attention_heatmap(
        self,
        attention_matrix: np.ndarray,
        case_name: str,
        filename: Optional[str] = None,
        title_suffix: str = "",
    ) -> None:
        """Gera heatmap de pesos de atenção."""
        fig = go.Figure(data=go.Heatmap(
            z=attention_matrix,
            colorscale="Viridis",
            colorbar={"title": "Peso"},
        ))

        case_label = "Melhor Caso" if case_name == "best_case" else "Pior Caso"

        fig.update_layout(
            **self.LAYOUT_DEFAULTS,
            title=f"Pesos de Atenção - {case_label}{title_suffix}",
            xaxis_title="Passos de Entrada (Encoder)",
            yaxis_title="Passos de Saída (Decoder)",
        )

        artifact = filename or f"plots/attention_heatmap_{case_name}.html"
        self._log_figure(fig, artifact)

    def _log_figure(self, fig: go.Figure, artifact_path: str) -> None:
        """Salva figura no MLflow."""
        # Salvar como HTML interativo
        html_path = artifact_path
        html_dir = os.path.dirname(html_path)
        if html_dir:
            os.makedirs(html_dir, exist_ok=True)
        fig.write_html(html_path)
        self.experiment.log_artifact(self.run_id, html_path, os.path.dirname(artifact_path) or None)
        os.remove(html_path)

        if os.environ.get("TCC_SKIP_PLOT_PNG_EXPORT", "0") == "1":
            return

        # Também salvar como PNG estático para slides
        png_path = artifact_path.replace(".html", ".png")
        png_dir = os.path.dirname(png_path)
        if png_dir:
            os.makedirs(png_dir, exist_ok=True)
        try:
            ensure_kaleido_runtime()
            fig.write_image(png_path, scale=2)
            self.experiment.log_artifact(self.run_id, png_path, os.path.dirname(artifact_path) or None)
            os.remove(png_path)
        except Exception as exc:
            self._record_generation_error(f"png_export:{artifact_path}", exc)
