from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import mlflow
from mlflow.entities import Run
from mlflow.tracking import MlflowClient


@dataclass(frozen=True)
class SelectedRun:
    run_id: str
    run_name: str
    experiment_id: str
    metric_key: str
    metric_value: float
    params: dict[str, str]
    tags: dict[str, str]
    canonical_state: dict[str, Any]


def _coerce_bool(value: Any, default: bool | None = None) -> bool | None:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _first_present(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and value == "":
            continue
        return value
    return None


def _matches_tags(run: Run, required_tags: Mapping[str, Any] | None) -> bool:
    if not required_tags:
        return True

    run_tags = run.data.tags or {}
    for key, expected in required_tags.items():
        if str(run_tags.get(key)) != str(expected):
            return False
    return True


def _is_parent_run(run: Run) -> bool:
    parent_run_id = (run.data.tags or {}).get("mlflow.parentRunId")
    return not parent_run_id


def _has_required_params(run: Run, required_params: Iterable[str] | None) -> bool:
    if not required_params:
        return True

    params = run.data.params or {}
    for key in required_params:
        value = params.get(key)
        if value is None or value == "":
            return False
    return True


def get_experiment(experiment_name: str) -> mlflow.entities.Experiment:
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experimento '{experiment_name}' nao encontrado no MLflow.")
    return experiment


def list_parent_runs(
    experiment_name: str,
    tracking_uri: str | None = None,
    required_tags: Mapping[str, Any] | None = None,
    required_params: Iterable[str] | None = None,
    finished_only: bool = True,
    max_results: int = 50000,
) -> list[Run]:
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    experiment = get_experiment(experiment_name)
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attribute.start_time DESC"],
        max_results=max_results,
    )

    selected: list[Run] = []
    for run in runs:
        if not _is_parent_run(run):
            continue
        if finished_only and run.info.status != "FINISHED":
            continue
        if not _matches_tags(run, required_tags):
            continue
        if not _has_required_params(run, required_params):
            continue
        selected.append(run)
    return selected


def extract_canonical_state(run: Run) -> dict[str, Any]:
    params = run.data.params or {}
    tags = run.data.tags or {}

    loss_type = _first_present(
        params.get("model.loss_config.type")
        or params.get("loss_type"),
        tags.get("state_loss_type"),
        tags.get("loss_type"),
        "default",
    )

    log_target_raw = _first_present(
        params.get("log_target"),
        tags.get("state_log_target"),
        tags.get("log_target"),
        False,
    )
    residual_raw = _first_present(
        params.get("model.residual_learning"),
        tags.get("state_residual_learning"),
        tags.get("residual_learning"),
    )

    return {
        "model": _first_present(params.get("model.name"), params.get("model_name"), tags.get("state_model")),
        "imputation": _first_present(params.get("imputation.name"), params.get("imputation"), tags.get("state_imputation")),
        "feature_set": _first_present(params.get("feature_set.name"), params.get("feature_set"), tags.get("state_feature_set")),
        "experiment": _first_present(params.get("experiment.name"), tags.get("state_experiment")),
        "period": _first_present(params.get("period.name"), tags.get("state_period")),
        "loss_type": loss_type,
        "log_target": _coerce_bool(log_target_raw, default=False),
        "residual_learning": _coerce_bool(residual_raw, default=None),
        "run_name_tag": tags.get("run_name_tag"),
        "ablation_batch_id": tags.get("ablation_batch_id"),
        "ablation_step": tags.get("ablation_step"),
    }


def select_best_run(
    runs: Iterable[Run],
    metric_key: str,
    minimize: bool = True,
) -> SelectedRun:
    candidates: list[tuple[float, Run]] = []
    for run in runs:
        metric_value = run.data.metrics.get(metric_key)
        if metric_value is None:
            continue
        candidates.append((float(metric_value), run))

    if not candidates:
        raise ValueError(f"Nenhuma run valida encontrada com metrica '{metric_key}'.")

    candidates.sort(key=lambda item: item[0], reverse=not minimize)
    best_metric, best_run = candidates[0]
    tags = dict(best_run.data.tags or {})
    params = dict(best_run.data.params or {})
    return SelectedRun(
        run_id=best_run.info.run_id,
        run_name=tags.get("mlflow.runName", best_run.info.run_id),
        experiment_id=best_run.info.experiment_id,
        metric_key=metric_key,
        metric_value=float(best_metric),
        params=params,
        tags=tags,
        canonical_state=extract_canonical_state(best_run),
    )
