from pathlib import Path

import numpy as np
import pytest

from src.visualization.test_artifacts import EvaluationArtifactGenerator, HorizonMetrics


class DummyExperiment:
    def __init__(self) -> None:
        self.logged = []

    def log_artifact(self, run_id, path, artifact_path=None):
        self.logged.append((run_id, path, artifact_path))


class FakeFigure:
    def __init__(self, fail_png: bool = False) -> None:
        self.fail_png = fail_png

    def write_html(self, path):
        Path(path).write_text("<html></html>")

    def write_image(self, path, scale=2):
        if self.fail_png:
            raise RuntimeError("png export failed")
        Path(path).write_bytes(b"png")


def test_log_figure_png_failure_does_not_raise(tmp_path, monkeypatch):
    exp = DummyExperiment()
    generator = EvaluationArtifactGenerator(exp, "run-1")
    monkeypatch.chdir(tmp_path)

    generator._log_figure(FakeFigure(fail_png=True), "plots/test_plot.html")

    assert any(
        entry["name"] == "png_export:plots/test_plot.html"
        for entry in generator._generation_errors
    )
    assert any(entry[1] == "plots/test_plot.html" for entry in exp.logged)


def test_generate_all_continues_after_plot_error(tmp_path, monkeypatch):
    exp = DummyExperiment()
    generator = EvaluationArtifactGenerator(exp, "run-2")
    monkeypatch.chdir(tmp_path)

    called = {"csv": False}

    def fail_plot(*args, **kwargs):
        raise RuntimeError("plot failed")

    def mark_csv(*args, **kwargs):
        called["csv"] = True

    generator._save_horizon_degradation_plot = fail_plot
    generator._save_horizon_metrics_csv = mark_csv
    generator._save_horizon_boxplot = lambda *args, **kwargs: None
    generator._save_prediction_comparison_plot = lambda *args, **kwargs: None
    generator._save_scatter_plot = lambda *args, **kwargs: None
    generator._save_residual_analysis_plot = lambda *args, **kwargs: None
    generator._save_error_by_pollution_level = lambda *args, **kwargs: None
    generator._log_generation_errors = lambda: None

    y_true = np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]])
    y_pred = np.array([[1.1, 2.1, 2.9], [1.4, 2.6, 3.6]])
    y_true_flat = y_true.reshape(-1)
    y_pred_flat = y_pred.reshape(-1)

    generator.generate_all(
        y_true=y_true,
        y_pred=y_pred,
        y_true_flat=y_true_flat,
        y_pred_flat=y_pred_flat,
    )

    assert called["csv"] is True
    assert any(
        entry["name"] == "horizon_degradation_plot"
        for entry in generator._generation_errors
    )


def test_horizon_metrics_ignores_nan_values():
    y_true = np.array([[1.0, 2.0, np.nan], [2.0, np.nan, 4.0]])
    y_pred = np.array([[1.5, 1.5, np.nan], [1.0, np.nan, 5.0]])

    metrics = HorizonMetrics.from_predictions(y_true, y_pred)

    assert np.isfinite(metrics.mae).all()
    assert np.isfinite(metrics.rmse).all()
    assert metrics.mae[0] == np.abs(np.array([0.5, -1.0])).mean()


def test_generate_all_clips_negative_predictions_for_horizon_artifacts(tmp_path, monkeypatch):
    exp = DummyExperiment()
    generator = EvaluationArtifactGenerator(exp, "run-3")
    monkeypatch.chdir(tmp_path)

    captured = {}

    generator._save_horizon_degradation_plot = lambda *args, **kwargs: None
    generator._save_horizon_boxplot = lambda *args, **kwargs: None
    generator._save_prediction_comparison_plot = lambda *args, **kwargs: None
    generator._save_scatter_plot = lambda *args, **kwargs: None
    generator._save_residual_analysis_plot = lambda *args, **kwargs: None
    generator._save_error_by_pollution_level = lambda *args, **kwargs: None
    generator._log_generation_errors = lambda: None

    def capture_horizon_csv(metrics, **kwargs):
        captured["metrics"] = metrics

    generator._save_horizon_metrics_csv = capture_horizon_csv

    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[-1.0, 2.0], [-2.0, 4.0]])

    generator.generate_all(
        y_true=y_true,
        y_pred=y_pred,
        y_true_flat=y_true.reshape(-1),
        y_pred_flat=np.clip(y_pred.reshape(-1), a_min=0.0, a_max=None),
    )

    assert "metrics" in captured
    assert captured["metrics"].mae[0] == pytest.approx(2.0)
    assert captured["metrics"].mae[1] == pytest.approx(0.0)


def test_prediction_comparison_plot_uses_full_series_by_default(tmp_path, monkeypatch):
    exp = DummyExperiment()
    generator = EvaluationArtifactGenerator(exp, "run-4")
    monkeypatch.chdir(tmp_path)

    captured = {}

    def capture_fig(fig, filename):
        captured["fig"] = fig
        captured["filename"] = filename

    generator._log_figure = capture_fig  # type: ignore[method-assign]

    y_true = np.arange(240, dtype=float)
    y_pred = y_true + 1.0
    datetimes = np.arange(
        np.datetime64("2020-01-01T00:00:00"),
        np.datetime64("2020-01-11T00:00:00"),
        np.timedelta64(1, "h"),
    )

    generator._save_prediction_comparison_plot(
        y_true,
        y_pred,
        datetimes=datetimes,
        filename="plots/test/prediction_vs_actual_full.html",
    )

    fig = captured["fig"]
    assert captured["filename"] == "plots/test/prediction_vs_actual_full.html"
    assert len(fig.data[0].x) == 240
    assert "série completa" in fig.layout.title.text
    assert fig.layout.xaxis.rangeslider.visible is True
    assert [button.label for button in fig.layout.xaxis.rangeselector.buttons] == [
        "7d",
        "1m",
        "3m",
        "6m",
        "1a",
        "Tudo",
    ]


def test_generate_all_writes_full_and_168_prediction_plots(tmp_path, monkeypatch):
    exp = DummyExperiment()
    generator = EvaluationArtifactGenerator(exp, "run-5")
    monkeypatch.chdir(tmp_path)

    captured = []

    generator._save_horizon_degradation_plot = lambda *args, **kwargs: None
    generator._save_horizon_metrics_csv = lambda *args, **kwargs: None
    generator._save_horizon_boxplot = lambda *args, **kwargs: None
    generator._save_scatter_plot = lambda *args, **kwargs: None
    generator._save_residual_analysis_plot = lambda *args, **kwargs: None
    generator._save_error_by_pollution_level = lambda *args, **kwargs: None
    generator._log_generation_errors = lambda: None

    def capture_prediction_plot(*args, **kwargs):
        captured.append((kwargs["filename"], kwargs.get("sample_size")))

    generator._save_prediction_comparison_plot = capture_prediction_plot

    y_true = np.arange(240, dtype=float).reshape(10, 24)
    y_pred = y_true + 1.0

    generator.generate_all(
        y_true=y_true,
        y_pred=y_pred,
        y_true_flat=y_true.reshape(-1),
        y_pred_flat=y_pred.reshape(-1),
        artifact_context="test",
    )

    assert ("plots/test/prediction_vs_actual_full.html", None) in captured
    assert ("plots/test/prediction_vs_actual_168.html", 168) in captured
