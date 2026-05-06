#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

import mlflow
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.flows.main_experiment import main_experiment_flow
from pipelines.utils.mlflow_runs import SelectedRun, list_parent_runs, select_best_run


DEFAULT_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
DEFAULT_SELECTION_METRIC = "val/selection_score"
DEFAULT_SELECTION_MODE = "min"
SUMMARY_DIR = PROJECT_ROOT / "runtime" / "reports" / "ablation"
CONFIGS_DIR = PROJECT_ROOT / "configs"
STATE_KEYS = (
    "model",
    "imputation",
    "feature_set",
    "experiment",
    "period",
    "loss_type",
    "log_target",
    "residual_learning",
)
STATE_CONFIG_GROUPS = {
    "model": "model",
    "imputation": "imputation",
    "feature_set": "feature_set",
    "experiment": "experiment",
    "period": "period",
}


def _fmt_bool(value: bool) -> str:
    return str(bool(value)).lower()


def _hydra_string(value: object) -> str:
    return json.dumps(str(value), ensure_ascii=True)


def _hydra_list(values: Iterable[str]) -> str:
    return "[" + ",".join(values) + "]"


def _unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


@lru_cache(maxsize=None)
def _config_name_index(group: str) -> dict[str, str]:
    group_dir = CONFIGS_DIR / group
    mapping: dict[str, str] = {}
    if not group_dir.exists():
        return mapping

    for path in sorted(group_dir.glob("*.yaml")):
        config_id = path.stem
        mapping.setdefault(config_id, config_id)
        try:
            cfg = OmegaConf.load(path)
        except Exception:
            continue
        config_name = cfg.get("name") if cfg is not None else None
        if config_name is not None:
            mapping.setdefault(str(config_name), config_id)
    return mapping


def _resolve_state_value(key: str, value: object) -> object:
    if value is None:
        return None
    group = STATE_CONFIG_GROUPS.get(key)
    if group is None:
        return value
    return _config_name_index(group).get(str(value), value)


def _apply_winner_state(state: dict[str, object], winner: SelectedRun) -> dict[str, object]:
    updated = deepcopy(state)
    for key in STATE_KEYS:
        value = winner.canonical_state.get(key)
        if value is not None:
            updated[key] = _resolve_state_value(key, value)
    updated["last_winner_run_id"] = winner.run_id
    updated["last_winner_metric"] = winner.metric_value
    updated["last_winner_name"] = winner.run_name
    return updated


def _build_common_overrides(
    run_id: str,
    batch_id: str,
    step_id: str,
    step_name: str,
    tracking_uri: str,
    selection_metric: str,
    selection_mode: str,
    state: dict[str, object],
) -> list[str]:
    return [
        f"++mlflow.tags.ablation_suite={_hydra_string('tcc_ablation')}",
        f"++mlflow.tags.ablation_run_id={_hydra_string(run_id)}",
        f"++mlflow.tags.ablation_batch_id={_hydra_string(batch_id)}",
        f"++mlflow.tags.ablation_step={_hydra_string(step_id)}",
        f"++mlflow.tags.ablation_step_name={_hydra_string(step_name.replace(' ', '_').lower())}",
        f"++mlflow.tags.ablation_selection_metric={_hydra_string(selection_metric)}",
        f"++mlflow.tags.ablation_selection_mode={_hydra_string(selection_mode)}",
        f"++mlflow.tags.orchestrator={_hydra_string('run_tcc_ablation')}",
        f"++mlflow.tags.state_model={_hydra_string(state['model'])}",
        f"++mlflow.tags.state_imputation={_hydra_string(state['imputation'])}",
        f"++mlflow.tags.state_feature_set={_hydra_string(state['feature_set'])}",
        f"++mlflow.tags.state_experiment={_hydra_string(state['experiment'])}",
        f"++mlflow.tags.state_period={_hydra_string(state['period'])}",
        f"++mlflow.tags.state_loss_type={_hydra_string(state['loss_type'])}",
        f"++mlflow.tags.state_log_target={_fmt_bool(bool(state['log_target']))}",
        f"++mlflow.tags.state_residual_learning={_fmt_bool(bool(state['residual_learning']))}",
        f"++mlflow.tags.tracking_uri={_hydra_string(tracking_uri)}",
        "++optimization.pruner=none",
        "data_source.exclude_covid_period=false",
        "period.exclude_covid_period=false",
    ]


def _with_state_overrides(state: dict[str, object]) -> list[str]:
    return [
        f"pipeline.imputation_methods={_hydra_list([str(state['imputation'])])}",
        f"pipeline.feature_sets={_hydra_list([str(state['feature_set'])])}",
        f"pipeline.seq_lens={_hydra_list([str(state['experiment'])])}",
        f"pipeline.periods={_hydra_list([str(state['period'])])}",
        f"++pipeline.model.residual_learning={_fmt_bool(bool(state['residual_learning']))}",
        f"++pipeline.model.loss_config.type={state['loss_type']}",
        f"++log_target={_fmt_bool(bool(state['log_target']))}",
    ]


def _step1_overrides(state: dict[str, object]) -> list[str]:
    return [
        f"pipeline.deep_learning_models={_hydra_list([str(state['model'])])}",
        *_with_state_overrides(state),
        "baseline.enabled=false",
    ]


def _step2_imputation_overrides(state: dict[str, object]) -> list[str]:
    return [
        f"pipeline.deep_learning_models={_hydra_list([str(state['model'])])}",
        f"pipeline.feature_sets={_hydra_list([str(state['feature_set'])])}",
        f"pipeline.seq_lens={_hydra_list([str(state['experiment'])])}",
        f"pipeline.periods={_hydra_list([str(state['period'])])}",
        f"++pipeline.model.residual_learning={_fmt_bool(bool(state['residual_learning']))}",
        f"++pipeline.model.loss_config.type={state['loss_type']}",
        f"++log_target={_fmt_bool(bool(state['log_target']))}",
    ]


def _step2_physics_overrides(state: dict[str, object]) -> list[str]:
    return [
        f"pipeline.deep_learning_models={_hydra_list([str(state['model'])])}",
        f"pipeline.imputation_methods={_hydra_list([str(state['imputation'])])}",
        f"pipeline.seq_lens={_hydra_list([str(state['experiment'])])}",
        f"pipeline.periods={_hydra_list([str(state['period'])])}",
        f"++pipeline.model.residual_learning={_fmt_bool(bool(state['residual_learning']))}",
        f"++pipeline.model.loss_config.type={state['loss_type']}",
        f"++log_target={_fmt_bool(bool(state['log_target']))}",
    ]


def _step3_overrides(state: dict[str, object]) -> list[str]:
    models = _unique(["lstm_recursive", "lstm_direct", "seq2seq_basic", "seq2seq_attention", str(state["model"])])
    return [
        f"pipeline.deep_learning_models={_hydra_list(models)}",
        *_with_state_overrides(state),
        "baseline.enabled=false",
    ]


def _step5_overrides(state: dict[str, object]) -> list[str]:
    feature_sets = _unique([str(state["feature_set"]), "fs_physics"])
    return [
        f"pipeline.deep_learning_models={_hydra_list([str(state['model'])])}",
        f"pipeline.imputation_methods={_hydra_list([str(state['imputation'])])}",
        f"pipeline.feature_sets={_hydra_list(feature_sets)}",
        f"pipeline.seq_lens={_hydra_list([str(state['experiment'])])}",
        f"pipeline.periods={_hydra_list([str(state['period'])])}",
        f"++pipeline.model.residual_learning={_fmt_bool(bool(state['residual_learning']))}",
    ]


def _smoke_overrides() -> list[str]:
    return [
        "optimization.n_trials=0",
        "training.max_epochs_final=1",
        "training.patience_final=1",
        "training.n_splits_validation=2",
        "training.num_workers=0",
        "training.batch_size_train=64",
        "training.batch_size_val=64",
        "training.batch_size_test=64",
        f"data_source.start_date={_hydra_string('2019-01-01 00:00:00')}",
        f"data_source.end_date={_hydra_string('2019-03-31 23:00:00')}",
        "++data_source.disable_cache=true",
        "++pipeline.model.compile_model=false",
        "baseline.enabled=false",
        "training.enable_rich_progress=false",
        "training.enable_lr_monitor=false",
        "training.log_attention=false",
    ]


@dataclass(frozen=True)
class StepSpec:
    step_id: str
    name: str
    config_name: str
    build_step_overrides: Callable[[dict[str, object]], list[str]]


STEP_SPECS: list[StepSpec] = [
    StepSpec("1", "Residual vs Absolute", "ablation_new/step1_delta_impact", _step1_overrides),
    StepSpec("2_imputation", "Imputation Impact", "ablation_new/step2_imputation_impact", _step2_imputation_overrides),
    StepSpec("2_physics", "Physics Feature Impact", "ablation_new/step2_physics_impact", _step2_physics_overrides),
    StepSpec("3", "Architecture Comparison", "ablation_new/step3_architectures", _step3_overrides),
    StepSpec("5", "Champion Refinement", "ablation_new/step5_champion", _step5_overrides),
]
STEP_INDEX = {step.step_id: step for step in STEP_SPECS}


def _resolve_steps(requested_step: str) -> list[StepSpec]:
    if requested_step == "all":
        return STEP_SPECS
    if requested_step == "2":
        return [STEP_INDEX["2_imputation"], STEP_INDEX["2_physics"]]
    return [STEP_INDEX[requested_step]]


def _select_step_winner(
    experiment_name: str,
    tracking_uri: str,
    batch_id: str,
    step_id: str,
    metric_key: str,
    minimize: bool,
) -> SelectedRun:
    required_tags = {
        "ablation_batch_id": batch_id,
        "ablation_step": step_id,
    }
    required_params = ["model.name", "imputation.name", "feature_set.name", "experiment.name"]
    runs = list_parent_runs(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        required_tags=required_tags,
        required_params=required_params,
        finished_only=True,
    )
    return select_best_run(runs, metric_key=metric_key, minimize=minimize)


def _summary_path(run_id: str) -> Path:
    return SUMMARY_DIR / f"{run_id}.json"


def _write_summary(run_id: str, payload: dict[str, object]) -> Path:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    path = _summary_path(run_id)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True, default=str)
    return path


def _load_summary(path: str | None) -> tuple[str | None, dict[str, object], list[dict[str, object]]]:
    if not path:
        return None, {}, []
    summary_path = Path(path)
    with open(summary_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    state = payload.get("final_state", {}) or {}
    history = payload.get("history", []) or []
    return payload.get("run_id"), state, history


def _initial_state() -> dict[str, object]:
    return {
        "model": "seq2seq_attention",
        "imputation": "knn",
        "feature_set": "fs_lag",
        "experiment": "seq_len_24h",
        "period": "consolidated",
        "loss_type": "regime_asymmetric_huber",
        "log_target": False,
        "residual_learning": True,
    }


def _run_step(
    step: StepSpec,
    state: dict[str, object],
    run_id: str,
    tracking_uri: str,
    selection_metric: str,
    selection_mode: str,
    use_smoke: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    batch_id = f"{run_id}_{step.step_id}"
    common_overrides = _build_common_overrides(
        run_id=run_id,
        batch_id=batch_id,
        step_id=step.step_id,
        step_name=step.name,
        tracking_uri=tracking_uri,
        selection_metric=selection_metric,
        selection_mode=selection_mode,
        state=state,
    )
    step_overrides = step.build_step_overrides(state)
    all_overrides = common_overrides + step_overrides
    if use_smoke:
        all_overrides.extend(_smoke_overrides())

    print("\n" + "=" * 80)
    print(f"STEP {step.step_id}: {step.name}")
    print("=" * 80)
    print(f"Base config: {step.config_name}")
    print(f"State in: {json.dumps(state, indent=2, ensure_ascii=True)}")
    print(f"Batch ID: {batch_id}")
    print(f"Overrides: {all_overrides}")

    main_experiment_flow(
        config_name=step.config_name,
        config_overrides=all_overrides,
        report_filter_tags={
            "ablation_batch_id": batch_id,
            "ablation_step": step.step_id,
        },
        report_selection_metric=selection_metric,
        report_selection_mode=selection_mode,
    )

    winner = _select_step_winner(
        experiment_name=_resolve_experiment_name(step.config_name, all_overrides),
        tracking_uri=tracking_uri,
        batch_id=batch_id,
        step_id=step.step_id,
        metric_key=selection_metric,
        minimize=selection_mode == "min",
    )
    next_state = _apply_winner_state(state, winner)
    step_summary = {
        "step_id": step.step_id,
        "step_name": step.name,
        "config_name": step.config_name,
        "batch_id": batch_id,
        "selection_metric": selection_metric,
        "selection_mode": selection_mode,
        "overrides": all_overrides,
        "state_in": deepcopy(state),
        "winner": {
            "run_id": winner.run_id,
            "run_name": winner.run_name,
            "metric_key": winner.metric_key,
            "metric_value": winner.metric_value,
            "canonical_state": winner.canonical_state,
            "params": winner.params,
            "tags": winner.tags,
        },
        "state_out": deepcopy(next_state),
    }
    print(f"Selected run: {winner.run_name} ({winner.run_id}) -> {winner.metric_key}={winner.metric_value:.6f}")
    print(f"State out: {json.dumps(next_state, indent=2, ensure_ascii=True)}")
    return next_state, step_summary


def _resolve_experiment_name(config_name: str, overrides: list[str]) -> str:
    experiment_name = None
    for override in overrides:
        if override.startswith("mlflow.experiment_name="):
            experiment_name = override.split("=", 1)[1]
        if override.startswith("++mlflow.experiment_name="):
            experiment_name = override.split("=", 1)[1]
    if experiment_name:
        return experiment_name

    config_map = {
        "ablation_new/step1_delta_impact": "TCC_Ablation_New_Step1_Delta",
        "ablation_new/step2_imputation_impact": "TCC_Ablation_New_Step2_Imputation",
        "ablation_new/step2_physics_impact": "TCC_Ablation_New_Step2_Physics",
        "ablation_new/step3_architectures": "TCC_Ablation_New_Step3_Architectures",
        "ablation_new/step5_champion": "TCC_Ablation_New_Step5_Champion",
    }
    if config_name not in config_map:
        raise ValueError(f"Experimento MLflow nao mapeado para config '{config_name}'.")
    return config_map[config_name]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orquestrador confiavel da ablation do TCC.")
    parser.add_argument(
        "--step",
        default="all",
        choices=list(STEP_INDEX.keys()) + ["2", "all"],
        help="Executa uma etapa especifica ou a sequencia completa.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=DEFAULT_TRACKING_URI,
        help="MLflow Tracking URI usado para registrar e selecionar vencedores.",
    )
    parser.add_argument(
        "--selection-metric",
        default=DEFAULT_SELECTION_METRIC,
        help="Metrica usada para escolher o vencedor de cada etapa.",
    )
    parser.add_argument(
        "--selection-mode",
        default=DEFAULT_SELECTION_MODE,
        choices=["min", "max"],
        help="Sentido da otimizacao da metrica de selecao.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Identificador externo da rodada de ablation. Tambem nomeia o arquivo de resumo.",
    )
    parser.add_argument(
        "--resume-summary",
        default=None,
        help="Arquivo JSON de resumo anterior para retomar o estado final salvo.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Executa com overrides leves para validacao operacional.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ["MLFLOW_TRACKING_URI"] = args.tracking_uri
    mlflow.set_tracking_uri(args.tracking_uri)

    previous_run_id, resumed_state, history = _load_summary(args.resume_summary)
    run_id = args.run_id or previous_run_id or f"tcc_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    state = _initial_state()
    if resumed_state:
        for key in STATE_KEYS:
            if key in resumed_state and resumed_state[key] is not None:
                state[key] = resumed_state[key]

    print(f"Tracking URI: {args.tracking_uri}")
    print(f"Run ID: {run_id}")
    print(f"Selection metric: {args.selection_metric} ({args.selection_mode})")
    if args.resume_summary:
        print(f"Resuming from: {args.resume_summary}")
        print(f"Loaded state from run: {previous_run_id}")

    steps_to_run = _resolve_steps(args.step)
    if args.resume_summary and args.step == "all":
        completed_steps = {entry.get("step_id") for entry in history}
        steps_to_run = [step for step in steps_to_run if step.step_id not in completed_steps]

    if not steps_to_run:
        print("No pending steps to execute.")
        print(f"Summary file: {_summary_path(run_id)}")
        return 0

    for step in steps_to_run:
        state, step_summary = _run_step(
            step=step,
            state=state,
            run_id=run_id,
            tracking_uri=args.tracking_uri,
            selection_metric=args.selection_metric,
            selection_mode=args.selection_mode,
            use_smoke=args.smoke,
        )
        history.append(step_summary)
        summary_payload = {
            "run_id": run_id,
            "tracking_uri": args.tracking_uri,
            "selection_metric": args.selection_metric,
            "selection_mode": args.selection_mode,
            "history": history,
            "final_state": state,
            "updated_at": datetime.now().isoformat(),
        }
        summary_path = _write_summary(run_id, summary_payload)
        print(f"Summary updated: {summary_path}")

    print("\nAblation orchestration completed successfully.")
    print(json.dumps(state, indent=2, ensure_ascii=True))
    print(f"Summary file: {_summary_path(run_id)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
