import numpy as np
import pandas as pd
import pytest
import torch
import pipelines.tasks.data_tasks as data_tasks_module
import mlflow
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
import mlflow.tracking
from pathlib import Path
from omegaconf import OmegaConf
import src.visualization.test_artifacts as test_artifacts

from pipelines.tasks.model_tasks import (
    _build_window_level_prediction_frame,
    _build_station_metrics,
    _complete_horizon_selector,
    _evaluate_xgboost_split_predictions,
    _generate_baseline_visualizations,
    _masked_horizon_mae,
    _resolve_holdout_dates,
    _resolve_xgb_multi_strategy,
    _save_prediction_artifact,
    _save_xgboost_split_artifacts,
    create_xgboost_features,
)
from pipelines.tasks.data_tasks import (
    _features_cache_key_fn,
    _imputation_cache_key_fn,
    _save_processed_dataset_cache_key_fn,
    _wide_to_station_long,
    get_data_config_hash_task,
)
from src.models.base import BaseLightningModule


class DummyEvalModel(BaseLightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters({"ignore_imputed_target_for_metrics": True})

    def predict_step(self, batch):
        raise NotImplementedError

    def configure_optimizers(self):
        return torch.optim.Adam([torch.nn.Parameter(torch.tensor(0.0))], lr=1e-3)


def test_window_level_predictions_remain_official_and_timeline_is_auxiliary():
    model = DummyEvalModel()
    model._test_outputs = [
        {
            "station": np.array(["A", "A"], dtype=object),
            "dates": np.array(
                [
                    [np.datetime64("2020-01-01T00:00:00"), np.datetime64("2020-01-01T01:00:00")],
                    [np.datetime64("2020-01-01T01:00:00"), np.datetime64("2020-01-01T02:00:00")],
                ],
                dtype="datetime64[ns]",
            ),
            "y_pred": np.array([[0.0, 0.0], [0.0, 100.0]], dtype=float),
            "y_true": np.array([[0.0, 100.0], [100.0, 100.0]], dtype=float),
        }
    ]

    y_true = model._test_outputs[0]["y_true"]
    y_pred = model._test_outputs[0]["y_pred"]

    window_df = model._build_window_level_predictions(y_true, y_pred, horizon=2)
    timeline_df = model._aggregate_predictions(window_df)

    assert list(window_df["horizon_step"]) == [1, 2, 1, 2]
    assert len(window_df) == 4
    assert len(timeline_df) == 3

    window_metrics = model._compute_overall_metrics(window_df["y_true"].to_numpy(), window_df["y_pred"].to_numpy())
    timeline_metrics = model._compute_overall_metrics(
        timeline_df["y_true"].to_numpy(),
        timeline_df["y_pred"].to_numpy(),
    )

    assert window_metrics["mae"] == pytest.approx(50.0)
    assert timeline_metrics["mae"] == pytest.approx(100.0 / 3.0)
    assert window_metrics["mae"] > timeline_metrics["mae"]


def test_overall_metrics_include_mape():
    model = DummyEvalModel()

    metrics = model._compute_overall_metrics(
        np.array([10.0, 20.0], dtype=float),
        np.array([12.0, 18.0], dtype=float),
    )

    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["mape"] == pytest.approx(15.0)


def test_horizon_metrics_clip_negative_predictions_before_scoring():
    model = DummyEvalModel()

    y_true = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=float)
    y_pred = np.array([[-1.0, 2.0], [-2.0, 4.0]], dtype=float)

    metrics = model._compute_horizon_metrics(y_true, y_pred)

    assert metrics["mae"][0] == pytest.approx(2.0)
    assert metrics["mae"][1] == pytest.approx(0.0)
    assert metrics["mape"][0] == pytest.approx(100.0)
    assert metrics["mape"][1] == pytest.approx(0.0)


def test_create_xgboost_features_returns_prediction_metadata():
    dates = pd.date_range("2020-01-01", periods=6, freq="h")
    df = pd.DataFrame(
        {
            "Data e Hora": list(dates) * 2,
            "Estacao": ["A"] * 6 + ["B"] * 6,
            "PM2.5": np.arange(12, dtype=float),
            "Temperatura": np.linspace(20.0, 25.5, 12),
        }
    )

    X, y, metadata = create_xgboost_features(
        df=df,
        target_col="PM2.5",
        in_seq_len=2,
        out_seq_len=2,
        return_metadata=True,
    )

    assert X.shape == (6, 2)
    assert y.shape == (6, 2)
    assert metadata["dates"].shape == (6, 2)
    assert metadata["stations"].tolist() == ["A", "A", "A", "B", "B", "B"]
    assert list(metadata["dates"][0]) == [dates[2].to_datetime64(), dates[3].to_datetime64()]


def test_create_xgboost_features_can_append_known_future_inputs_without_target_leakage():
    dates = pd.date_range("2020-01-01", periods=6, freq="h")
    df = pd.DataFrame(
        {
            "Data e Hora": dates,
            "Estacao": ["A"] * 6,
            "PM2.5": np.arange(6, dtype=float),
            "PM2.5__miss": [0, 1, 0, 1, 0, 1],
            "PM2.5_lag_1": np.arange(6, dtype=float) - 1.0,
            "Temperatura": np.linspace(20.0, 25.0, 6),
            "Temperatura__miss": [0, 0, 1, 0, 1, 0],
            "Temperatura_proxy_exante": np.linspace(19.0, 24.0, 6),
            "sin_24h_harm1": np.linspace(0.0, 0.5, 6),
        }
    )

    X_base, _, _ = create_xgboost_features(
        df=df,
        target_col="PM2.5",
        in_seq_len=2,
        out_seq_len=2,
        return_metadata=True,
    )
    X_with_future, _, _ = create_xgboost_features(
        df=df,
        target_col="PM2.5",
        in_seq_len=2,
        out_seq_len=2,
        return_metadata=True,
        append_known_future_inputs=True,
    )

    assert X_base.shape == (3, 12)
    assert X_with_future.shape == (3, 16)
    # Apenas features ex-ante/deterministicas sao anexadas do bloco futuro.
    np.testing.assert_allclose(
        X_with_future[0, -4:],
        np.array([21.0, 22.0, 0.2, 0.3], dtype=np.float32),
    )


def test_create_xgboost_features_respects_window_stride_like_dl_dataset():
    dates = pd.date_range("2020-01-01", periods=7, freq="h")
    df = pd.DataFrame(
        {
            "Data e Hora": dates,
            "Estacao": ["A"] * 7,
            "PM2.5": np.arange(7, dtype=float),
            "Temperatura": np.linspace(20.0, 26.0, 7),
        }
    )

    X, y, metadata = create_xgboost_features(
        df=df,
        target_col="PM2.5",
        in_seq_len=2,
        out_seq_len=2,
        return_metadata=True,
        window_stride=2,
    )

    assert X.shape == (2, 2)
    assert y.shape == (2, 2)
    assert list(metadata["window_start_dates"]) == [dates[0].to_datetime64(), dates[2].to_datetime64()]


def test_create_xgboost_features_drops_irregular_windows_like_dl_dataset():
    dates = pd.to_datetime(
        [
            "2020-01-01 00:00:00",
            "2020-01-01 01:00:00",
            "2020-01-01 03:00:00",
            "2020-01-01 04:00:00",
            "2020-01-01 05:00:00",
        ]
    )
    df = pd.DataFrame(
        {
            "Data e Hora": dates,
            "Estacao": ["A"] * len(dates),
            "PM2.5": np.arange(len(dates), dtype=float),
            "Temperatura": np.linspace(20.0, 24.0, len(dates)),
        }
    )

    _, y, metadata = create_xgboost_features(
        df=df,
        target_col="PM2.5",
        in_seq_len=2,
        out_seq_len=1,
        return_metadata=True,
    )

    assert y.shape == (1, 1)
    assert y[0, 0] == pytest.approx(4.0)
    assert list(metadata["window_start_dates"]) == [dates[2].to_datetime64()]


def test_create_xgboost_features_can_match_dl_encoder_information_contract():
    dates = pd.date_range("2020-01-01", periods=5, freq="h")
    df = pd.DataFrame(
        {
            "Data e Hora": list(dates) * 2,
            "Estacao": ["A"] * 5 + ["B"] * 5,
            "PM2.5": np.arange(10, dtype=float),
            "Temperatura": np.linspace(20.0, 29.0, 10),
        }
    )

    X_base, _, _ = create_xgboost_features(
        df=df,
        target_col="PM2.5",
        in_seq_len=2,
        out_seq_len=1,
        return_metadata=True,
    )
    X_with_future, _, metadata = create_xgboost_features(
        df=df,
        target_col="PM2.5",
        in_seq_len=2,
        out_seq_len=1,
        return_metadata=True,
        include_historical_target=True,
        include_station_features=True,
    )

    assert X_base.shape == (6, 2)
    assert X_with_future.shape == (6, 8)
    assert metadata["stations"].tolist() == ["A", "A", "A", "B", "B", "B"]


def test_baseline_window_artifact_preserves_sparse_horizon_labels():
    y_true = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=float)
    y_pred = np.array([[11.0, 19.0], [29.0, 41.0]], dtype=float)
    dates = np.array(
        [
            [np.datetime64("2020-01-01T01:00:00"), np.datetime64("2020-01-01T06:00:00")],
            [np.datetime64("2020-01-01T02:00:00"), np.datetime64("2020-01-01T12:00:00")],
        ],
        dtype="datetime64[ns]",
    )
    stations = np.array(["A", "A"], dtype=object)

    df = _build_window_level_prediction_frame(
        y_true=y_true,
        y_pred=y_pred,
        dates=dates,
        stations=stations,
        horizon_steps=[1, 6],
    )

    assert list(df["horizon_step"]) == [1, 6, 1, 6]


def test_masked_horizon_mae_returns_nan_for_empty_observed_selector():
    y_true = np.array([1.0, 2.0, 3.0], dtype=float)
    y_pred = np.array([1.5, 2.5, 3.5], dtype=float)
    selector = np.array([False, False, False])

    mae = _masked_horizon_mae(y_true, y_pred, selector)

    assert np.isnan(mae)


def test_masked_horizon_mae_scores_only_observed_targets():
    y_true = np.array([1.0, 2.0, 3.0], dtype=float)
    y_pred = np.array([0.0, 10.0, 1.0], dtype=float)
    selector = np.array([True, False, True])

    mae = _masked_horizon_mae(y_true, y_pred, selector)

    assert mae == pytest.approx(1.5)


def test_complete_horizon_selector_requires_all_selected_targets_observed():
    observed_mask = np.array(
        [
            [True, True, True],
            [True, False, True],
            [False, True, True],
            [True, True, False],
        ]
    )

    selector = _complete_horizon_selector(observed_mask, [0, 2])

    assert selector.tolist() == [True, True, False, False]


def test_xgboost_baseline_allows_only_native_multi_output_tree():
    assert _resolve_xgb_multi_strategy({}) == "multi_output_tree"
    assert _resolve_xgb_multi_strategy({"multi_strategy": "multi_output_tree"}) == "multi_output_tree"
    with pytest.raises(ValueError, match="multi_output_tree"):
        _resolve_xgb_multi_strategy({"multi_strategy": "unsupported_strategy"})


def test_save_predictions_csv_keeps_legacy_window_level_filename():
    model = DummyEvalModel()
    saved = []

    def fake_save(df, filename, artifact_dir="test_outputs"):
        saved.append((filename, artifact_dir, df.copy()))

    model._save_prediction_artifact = fake_save  # type: ignore[method-assign]

    window_df = pd.DataFrame({"y_true": [1.0], "y_pred": [2.0]})
    timeline_df = pd.DataFrame({"y_true": [1.5], "y_pred": [1.7]})

    model._save_predictions_csv(window_df, timeline_df)

    saved_map = {filename: (artifact_dir, df) for filename, artifact_dir, df in saved}
    assert set(saved_map) == {
        "test_predictions.csv",
        "test_predictions_window_level.csv",
        "test_predictions_timeline.csv",
    }
    assert saved_map["test_predictions.csv"][0] == "test_outputs"
    pd.testing.assert_frame_equal(saved_map["test_predictions.csv"][1], window_df)
    pd.testing.assert_frame_equal(saved_map["test_predictions_window_level.csv"][1], window_df)
    pd.testing.assert_frame_equal(saved_map["test_predictions_timeline.csv"][1], timeline_df)


def test_save_predictions_csv_separates_validation_outputs():
    model = DummyEvalModel()
    saved = []

    def fake_save(df, filename, artifact_dir="test_outputs"):
        saved.append((filename, artifact_dir, df.copy()))

    model._save_prediction_artifact = fake_save  # type: ignore[method-assign]

    window_df = pd.DataFrame({"y_true": [1.0], "y_pred": [2.0]})
    timeline_df = pd.DataFrame({"y_true": [1.5], "y_pred": [1.7]})

    model._save_predictions_csv(window_df, timeline_df, metric_prefix="val")

    saved_map = {filename: (artifact_dir, df) for filename, artifact_dir, df in saved}
    assert set(saved_map) == {
        "val_predictions.csv",
        "val_predictions_window_level.csv",
        "val_predictions_timeline.csv",
    }
    assert {artifact_dir for artifact_dir, _ in saved_map.values()} == {"validation_outputs"}
    pd.testing.assert_frame_equal(saved_map["val_predictions.csv"][1], window_df)
    pd.testing.assert_frame_equal(saved_map["val_predictions_timeline.csv"][1], timeline_df)


def test_xgboost_split_evaluation_logs_validation_contract_with_observed_mask():
    dates = np.array(
        [
            [
                np.datetime64("2020-01-01T01:00:00"),
                np.datetime64("2020-01-01T02:00:00"),
                np.datetime64("2020-01-01T03:00:00"),
            ],
            [
                np.datetime64("2020-01-01T04:00:00"),
                np.datetime64("2020-01-01T05:00:00"),
                np.datetime64("2020-01-01T06:00:00"),
            ],
        ],
        dtype="datetime64[ns]",
    )
    metadata = {
        "dates": dates,
        "stations": np.array(["A", "A"], dtype=object),
    }
    y = np.array([[10.0, 20.0, 30.0], [11.0, 21.0, 31.0]], dtype=float)
    y_pred = np.array([[12.0, 29.0], [9.0, 32.0]], dtype=float)
    target_mask = np.array([[True, False, True], [False, True, True]], dtype=bool)

    result = _evaluate_xgboost_split_predictions(
        split_name="val",
        y=y,
        y_pred=y_pred,
        metadata=metadata,
        target_mask=target_mask,
        horizon_indices=[0, 2],
        horizon_labels=[1, 3],
    )

    assert result["valid"] is True
    metrics = result["metrics"]
    assert metrics["val/overall_mae"] == pytest.approx((2.0 + 1.0 + 1.0) / 3.0)
    assert metrics["val/horizon_1_mae"] == pytest.approx(2.0)
    assert metrics["val/horizon_3_mae"] == pytest.approx(1.0)
    assert metrics["val/horizon_3_rmse"] == pytest.approx(1.0)
    assert metrics["val/observed_point_count"] == pytest.approx(3.0)
    assert result["window_df"]["horizon_step"].tolist() == [1, 3, 3]
    assert np.isnan(result["y_true_for_artifacts"][1, 0])


def test_save_prediction_artifact_accepts_validation_output_dir(tmp_path, monkeypatch):
    logged = []

    def fake_log_artifact(filename, artifact_dir):
        logged.append((Path(filename).name, artifact_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mlflow, "log_artifact", fake_log_artifact)

    _save_prediction_artifact(
        pd.DataFrame({"y_true": [1.0], "y_pred": [1.5]}),
        "val_predictions.csv",
        "validation_outputs",
    )

    assert logged == [("val_predictions.csv", "validation_outputs")]
    assert not (tmp_path / "val_predictions.csv").exists()


def test_xgboost_split_artifacts_preserve_legacy_test_horizon_filename(tmp_path, monkeypatch):
    logged = []

    def fake_log_artifact(filename, artifact_dir):
        logged.append((Path(filename).name, artifact_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mlflow, "log_artifact", fake_log_artifact)
    eval_result = {
        "valid": True,
        "horizon_metrics": [{"horizon": 1, "mae": 1.0, "rmse": 1.2, "mape": 10.0}],
        "window_df": pd.DataFrame({"y_true": [1.0], "y_pred": [1.5]}),
        "timeline_df": pd.DataFrame({"y_true": [1.0], "y_pred": [1.5]}),
    }

    _save_xgboost_split_artifacts(
        eval_result,
        metric_prefix="test",
        log_legacy_baseline_horizon=True,
    )

    assert ("xgboost_test_horizon_metrics.csv", "test_outputs") in logged
    assert ("xgboost_horizon_metrics.csv", "baseline_outputs") in logged
    assert ("test_predictions.csv", "test_outputs") in logged
    assert ("test_predictions_window_level.csv", "test_outputs") in logged
    assert ("test_predictions_timeline.csv", "test_outputs") in logged
    assert not any(tmp_path.iterdir())


def test_baseline_holdout_split_applies_embargo_like_final_model():
    unique_dates = list(pd.date_range("2020-01-01", periods=40, freq="h"))
    cfg = OmegaConf.create({"training": {"embargo_size": 2, "leakage_checks": None}})

    train_dates, val_dates, test_dates = _resolve_holdout_dates(unique_dates, cfg)

    assert train_dates == unique_dates[:-12]
    assert val_dates == unique_dates[-12 + 2:-6]
    assert test_dates == unique_dates[-6 + 2:]


def test_locked_scope_configs_score_all_forecast_steps():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg_24 = compose(config_name="thesis_pm25_cascata_48x24")
        cfg_12 = compose(config_name="thesis_pm25_cascata_48x12")

    assert cfg_24.experiment.out_seq_len == 24
    assert cfg_24.baseline.horizons is None
    assert cfg_24.baseline.multi_strategy == "multi_output_tree"
    assert cfg_12.experiment.out_seq_len == 12
    assert cfg_12.baseline.horizons is None
    assert cfg_12.baseline.multi_strategy == "multi_output_tree"


def test_build_station_metrics_uses_timeline_frame_per_station():
    df = pd.DataFrame(
        {
            "station": ["A", "A", "B"],
            "y_true": [1.0, 3.0, 2.0],
            "y_pred": [2.0, 1.0, 2.5],
        }
    )

    metrics = _build_station_metrics(df)

    assert sorted(metrics) == ["A", "B"]
    assert metrics["A"]["mae"] == pytest.approx(1.5)
    assert metrics["A"]["mape"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0 * 100.0)
    assert metrics["B"]["rmse"] == pytest.approx(0.5)
    assert metrics["B"]["mape"] == pytest.approx(25.0)


def test_generate_baseline_visualizations_uses_timeline_and_station_metadata(monkeypatch):
    captured = {}

    class FakeGenerator:
        def __init__(self, mlflow_experiment, run_id):
            captured["client"] = mlflow_experiment
            captured["run_id"] = run_id

        def generate_all(self, **kwargs):
            captured["kwargs"] = kwargs

    monkeypatch.setattr(test_artifacts, "EvaluationArtifactGenerator", FakeGenerator)
    monkeypatch.setattr(mlflow.tracking, "MlflowClient", lambda: "mlflow-client")

    timeline_df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 01:00:00"]),
            "station": ["A", "A"],
            "y_true": [10.0, 12.0],
            "y_pred": [11.0, 13.0],
        }
    )

    _generate_baseline_visualizations(
        run_id="run-123",
        y_true=np.array([[10.0, 12.0]], dtype=float),
        y_pred=np.array([[11.0, 13.0]], dtype=float),
        timeline_df=timeline_df,
        sample_stations=np.array(["A"], dtype=object),
    )

    assert captured["client"] == "mlflow-client"
    assert captured["run_id"] == "run-123"
    assert captured["kwargs"]["sample_stations"].tolist() == ["A"]
    assert captured["kwargs"]["stations"].tolist() == ["A", "A"]
    assert captured["kwargs"]["y_true_flat"].tolist() == [10.0, 12.0]
    assert captured["kwargs"]["y_pred_flat"].tolist() == [11.0, 13.0]


def test_imputation_cache_key_changes_with_station_scope():
    key_a = _imputation_cache_key_fn(
        None,
        {
            "consolidated_data_path": "data/ibirite/bruto_consolidado.csv",
            "cfg_imputation": {"name": "linear"},
            "cfg_data_source": {
                "estacoes": ["Cascata"],
                "start_date": "2016-01-01 00:00:00",
                "end_date": "2020-12-31 23:00:00",
                "exclude_covid_period": False,
                "end_training_date": None,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
            },
        },
    )
    key_b = _imputation_cache_key_fn(
        None,
        {
            "consolidated_data_path": "data/ibirite/bruto_consolidado.csv",
            "cfg_imputation": {"name": "linear"},
            "cfg_data_source": {
                "estacoes": ["Cascata", "Piratininga"],
                "start_date": "2016-01-01 00:00:00",
                "end_date": "2020-12-31 23:00:00",
                "exclude_covid_period": False,
                "end_training_date": None,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
            },
        },
    )

    assert key_a != key_b


def test_feature_cache_key_changes_with_station_scope():
    df = pd.DataFrame(
        {
            "Data e Hora": pd.date_range("2020-01-01", periods=2, freq="h"),
            "Estacao": ["Cascata", "Cascata"],
            "PM2.5": [1.0, 2.0],
        }
    )

    key_a = _features_cache_key_fn(
        None,
        {
            "df": df,
            "cfg_features": {"name": "lag"},
            "cfg_data_source": {
                "estacoes": ["Cascata"],
                "target_col": "PM2.5",
                "use_cols": ["PM2.5"],
            },
        },
    )
    key_b = _features_cache_key_fn(
        None,
        {
            "df": df,
            "cfg_features": {"name": "lag"},
            "cfg_data_source": {
                "estacoes": ["Cascata", "Piratininga"],
                "target_col": "PM2.5",
                "use_cols": ["PM2.5"],
            },
        },
    )

    assert key_a != key_b


def test_wide_to_station_long_filters_to_requested_stations():
    df_wide = pd.DataFrame(
        {
            "Data e Hora": pd.date_range("2020-01-01", periods=2, freq="h"),
            "PM2.5_Cascata": [1.0, 2.0],
            "PM2.5_Piratininga": [10.0, 20.0],
        }
    ).set_index("Data e Hora")

    df_long = _wide_to_station_long(df_wide, logger=None, stations=["Cascata"])

    assert sorted(df_long["Estacao"].unique().tolist()) == ["Cascata"]
    assert df_long["PM2.5"].tolist() == [1.0, 2.0]


def test_save_processed_dataset_cache_key_changes_with_dataframe_content():
    df_a = pd.DataFrame({"PM2.5": [1.0, 2.0]})
    df_b = pd.DataFrame({"PM2.5": [10.0, 20.0]})

    key_a = _save_processed_dataset_cache_key_fn(
        None,
        {"df": df_a, "config_hash": "abc123", "storage_cfg": {"format": "parquet"}},
    )
    key_b = _save_processed_dataset_cache_key_fn(
        None,
        {"df": df_b, "config_hash": "abc123", "storage_cfg": {"format": "parquet"}},
    )

    assert key_a != key_b


def test_cache_keys_allow_null_station_scope():
    imputation_key = _imputation_cache_key_fn(
        None,
        {
            "consolidated_data_path": "data/ibirite/bruto_consolidado.csv",
            "cfg_imputation": {"name": "linear"},
            "cfg_data_source": {
                "estacoes": None,
                "start_date": "2016-01-01 00:00:00",
                "end_date": "2020-12-31 23:00:00",
                "exclude_covid_period": False,
                "end_training_date": None,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
            },
        },
    )
    feature_key = _features_cache_key_fn(
        None,
        {
            "df": pd.DataFrame(
                {
                    "Data e Hora": pd.date_range("2020-01-01", periods=2, freq="h"),
                    "Estacao": ["Cascata", "Piratininga"],
                    "PM2.5": [1.0, 2.0],
                }
            ),
            "cfg_features": {"name": "lag"},
            "cfg_data_source": {
                "estacoes": None,
                "target_col": "PM2.5",
                "use_cols": None,
            },
        },
    )

    assert isinstance(imputation_key, str)
    assert isinstance(feature_key, str)


def test_data_config_hash_changes_when_data_prep_cache_version_changes(tmp_path, monkeypatch):
    data_path = tmp_path / "consolidated.csv"
    data_path.write_text("Data e Hora,PM2.5_Cascata\n2020-01-01 00:00:00,1.0\n", encoding="utf-8")
    config = {
        "data_source": {"estacoes": ["Cascata"], "target_col": "PM2.5"},
        "imputation": {"name": "linear"},
        "feature_set": {"name": "lag"},
        "log_target": False,
    }

    monkeypatch.setattr(data_tasks_module, "DATA_PREP_CACHE_VERSION", "station_scope_v3")
    hash_v3 = get_data_config_hash_task.fn(config, str(data_path))

    monkeypatch.setattr(data_tasks_module, "DATA_PREP_CACHE_VERSION", "station_scope_v4")
    hash_v4 = get_data_config_hash_task.fn(config, str(data_path))

    assert hash_v3 != hash_v4
