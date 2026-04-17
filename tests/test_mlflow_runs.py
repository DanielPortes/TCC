from __future__ import annotations

from pathlib import Path

import mlflow

from pipelines.utils.mlflow_runs import list_parent_runs, select_best_run


def _sqlite_tracking_uri(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path.joinpath('mlflow.db').as_posix()}"


def _create_run(
    experiment_name: str,
    tags: dict[str, str],
    params: dict[str, str],
    metrics: dict[str, float],
    nested: bool = False,
    status: str = "FINISHED",
) -> str:
    mlflow.set_experiment(experiment_name)
    run = mlflow.start_run(nested=nested)
    try:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        run_id = run.info.run_id
    finally:
        mlflow.end_run(status)
    return run_id


def test_list_parent_runs_filters_batch_and_child_runs(tmp_path: Path) -> None:
    tracking_uri = _sqlite_tracking_uri(tmp_path)
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = "unit_test_batch_filter"

    parent_tags = {"ablation_batch_id": "batch_a", "ablation_step": "0"}
    parent_params = {
        "model.name": "seq2seq_attention",
        "imputation.name": "knn",
        "feature_set.name": "fs_lag",
        "experiment.name": "seq_len_24h",
    }
    parent_metrics = {"val/selection_score": 0.42}

    parent_run = mlflow.start_run(experiment_id=mlflow.set_experiment(experiment_name).experiment_id)
    try:
        mlflow.set_tags(parent_tags)
        mlflow.log_params(parent_params)
        mlflow.log_metric("val/selection_score", 0.42)
        with mlflow.start_run(nested=True):
            mlflow.log_param("trial_id", "0")
            mlflow.log_metric("val/selection_score", 0.10)
        parent_run_id = parent_run.info.run_id
    finally:
        mlflow.end_run()

    _create_run(
        experiment_name=experiment_name,
        tags={"ablation_batch_id": "batch_b", "ablation_step": "0"},
        params=parent_params,
        metrics={"val/selection_score": 0.12},
    )
    _create_run(
        experiment_name=experiment_name,
        tags=parent_tags,
        params=parent_params,
        metrics={},
        status="FAILED",
    )

    runs = list_parent_runs(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        required_tags={"ablation_batch_id": "batch_a"},
        required_params=["model.name", "imputation.name", "feature_set.name", "experiment.name"],
    )

    assert [run.info.run_id for run in runs] == [parent_run_id]


def test_select_best_run_extracts_canonical_state(tmp_path: Path) -> None:
    tracking_uri = _sqlite_tracking_uri(tmp_path)
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = "unit_test_best_run"

    base_params = {
        "model.name": "seq2seq_attention",
        "imputation.name": "knn",
        "feature_set.name": "fs_physics",
        "experiment.name": "seq_len_72h",
        "period.name": "consolidated",
        "model.loss_config.type": "adaptive_asymmetric",
        "model.residual_learning": "True",
        "log_target": "True",
    }
    tags = {
        "ablation_batch_id": "batch_x",
        "ablation_step": "5",
        "run_name_tag": "seq2seq_attention_knn_fs_physics_seq_len_72h",
    }
    _create_run(
        experiment_name=experiment_name,
        tags=tags,
        params=base_params,
        metrics={"val/selection_score": 0.35},
    )
    _create_run(
        experiment_name=experiment_name,
        tags=tags,
        params={**base_params, "feature_set.name": "fs_lag"},
        metrics={"val/selection_score": 0.21},
    )

    runs = list_parent_runs(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        required_tags={"ablation_batch_id": "batch_x", "ablation_step": "5"},
        required_params=["model.name", "imputation.name", "feature_set.name", "experiment.name"],
    )
    best = select_best_run(runs, metric_key="val/selection_score", minimize=True)

    assert best.metric_value == 0.21
    assert best.canonical_state["model"] == "seq2seq_attention"
    assert best.canonical_state["imputation"] == "knn"
    assert best.canonical_state["feature_set"] == "fs_lag"
    assert best.canonical_state["experiment"] == "seq_len_72h"
    assert best.canonical_state["loss_type"] == "adaptive_asymmetric"
    assert best.canonical_state["log_target"] is True
    assert best.canonical_state["residual_learning"] is True


def test_select_best_run_prefers_real_run_params_over_input_state_tags(tmp_path: Path) -> None:
    tracking_uri = _sqlite_tracking_uri(tmp_path)
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = "unit_test_best_run_prefers_state_tags"

    run_id = _create_run(
        experiment_name=experiment_name,
        tags={
            "ablation_batch_id": "batch_state_tags",
            "ablation_step": "1",
            "state_model": "seq2seq_attention",
            "state_imputation": "knn",
            "state_feature_set": "fs_lag",
            "state_experiment": "seq_len_24h",
            "state_period": "consolidated",
            "state_loss_type": "regime_asymmetric_huber",
            "state_log_target": "false",
            "state_residual_learning": "true",
            "run_name_tag": "seq2seq_attention_knn_lag_seq_len_24h_consolidated_delta",
        },
        params={
            "model.name": "seq2seq_attention",
            "imputation.name": "knn",
            "feature_set.name": "lag",
            "experiment.name": "seq_len_24h",
            "period.name": "consolidated",
            "model.loss_config.type": "regime_asymmetric_huber",
            "model.residual_learning": "True",
            "log_target": "False",
        },
        metrics={"val/selection_score": 0.10},
    )

    runs = list_parent_runs(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        required_tags={"ablation_batch_id": "batch_state_tags", "ablation_step": "1"},
        required_params=["model.name", "imputation.name", "feature_set.name", "experiment.name"],
    )
    best = select_best_run(runs, metric_key="val/selection_score", minimize=True)

    assert best.run_id == run_id
    assert best.canonical_state["model"] == "seq2seq_attention"
    assert best.canonical_state["imputation"] == "knn"
    assert best.canonical_state["feature_set"] == "lag"
    assert best.canonical_state["experiment"] == "seq_len_24h"
    assert best.canonical_state["period"] == "consolidated"
    assert best.canonical_state["loss_type"] == "regime_asymmetric_huber"
    assert best.canonical_state["log_target"] is False
    assert best.canonical_state["residual_learning"] is True


def test_select_best_run_falls_back_to_state_tags_when_params_are_missing(tmp_path: Path) -> None:
    tracking_uri = _sqlite_tracking_uri(tmp_path)
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = "unit_test_best_run_state_tag_fallback"

    run_id = _create_run(
        experiment_name=experiment_name,
        tags={
            "ablation_batch_id": "batch_state_tags",
            "ablation_step": "1",
            "state_model": "seq2seq_attention",
            "state_imputation": "linear",
            "state_feature_set": "fs_physics",
            "state_experiment": "seq_len_24h",
            "state_period": "consolidated",
            "state_loss_type": "mse",
            "state_log_target": "true",
            "state_residual_learning": "false",
        },
        params={
            "model.name": "seq2seq_attention",
            "experiment.name": "seq_len_24h",
        },
        metrics={"val/selection_score": 0.10},
    )

    runs = list_parent_runs(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        required_tags={"ablation_batch_id": "batch_state_tags", "ablation_step": "1"},
        required_params=["model.name", "experiment.name"],
    )
    best = select_best_run(runs, metric_key="val/selection_score", minimize=True)

    assert best.run_id == run_id
    assert best.canonical_state["imputation"] == "linear"
    assert best.canonical_state["feature_set"] == "fs_physics"
    assert best.canonical_state["loss_type"] == "mse"
    assert best.canonical_state["log_target"] is True
    assert best.canonical_state["residual_learning"] is False
