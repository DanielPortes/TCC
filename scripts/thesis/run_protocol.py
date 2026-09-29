"""Orquestrador unico do protocolo experimental do TCC.

Exemplos::

    python -m scripts.thesis.run_protocol plan                       # mostra o plano e valida
    python -m scripts.thesis.run_protocol datasets                   # constroi os datasets (por contrato)
    python -m scripts.thesis.run_protocol hpo --group primary        # HPO walk-forward (orcamento igual)
    python -m scripts.thesis.run_protocol final --group primary      # treino final, 4 sementes
    python -m scripts.thesis.run_protocol baselines                  # ingenuos e Ridge
    python -m scripts.thesis.run_protocol all --group primary loss extras pm10_ablation

Teste rapido de fumaca (NAO polui a pasta oficial; exige diretorio de saida proprio)::

    THESIS_OUTPUT_DIR=/tmp/thesis_smoke python -m scripts.thesis.run_protocol all \
        --group primary --smoke

Cada etapa e idempotente (``--skip-existing`` e o padrao): reexecutar continua de onde parou.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from scripts.thesis import protocol as P
from scripts.thesis.common import (CHECKPOINTS_DIR, DATASETS_DIR, dataset_path, git_state, hpo_path,
                                   predictions_path, read_json, run_dir, sha256_file, summary_path,
                                   write_json, write_manifest)
from src.data import thesis_dataset
from src.evaluation import metrics as M

EXPERIMENT_NAME = "TCC_Thesis_Protocol"


# --------------------------------------------------------------------------- #
# Infra
# --------------------------------------------------------------------------- #
def _budget(cfg: DictConfig, args: argparse.Namespace) -> DictConfig:
    """Aplica o orcamento reduzido do modo --smoke ou sobrescritas explicitas (nunca no protocolo oficial)."""
    OmegaConf.set_struct(cfg, False)
    if args.smoke:
        cfg.optimization.n_trials = min(int(cfg.optimization.n_trials), args.smoke_trials)
        cfg.optimization.min_completed_trials = min(int(cfg.optimization.get("min_completed_trials", 1)), args.smoke_trials)
        cfg.optimization.max_epochs = min(int(cfg.optimization.max_epochs), args.smoke_epochs) or args.smoke_epochs
        cfg.training.max_epochs_final = args.smoke_epochs
        cfg.training.patience_final = args.smoke_epochs
        cfg.training.patience_hpo = args.smoke_epochs
        cfg.training.n_splits_validation = min(int(cfg.training.n_splits_validation), 2)
        cfg.dataset.train_window_stride = max(int(cfg.dataset.train_window_stride), 8)
        cfg.dataset.hpo_train_window_stride = max(int(cfg.dataset.hpo_train_window_stride), 16)
    if getattr(args, "final_epochs", None):
        cfg.training.max_epochs_final = int(args.final_epochs)
    if getattr(args, "hpo_trials", None) and int(cfg.optimization.n_trials) > 0:
        cfg.optimization.n_trials = int(args.hpo_trials)
        cfg.optimization.min_completed_trials = min(int(cfg.optimization.get("min_completed_trials", 1)), int(args.hpo_trials))
    if getattr(args, "hpo_epochs", None) and int(cfg.optimization.max_epochs) > 0:
        cfg.optimization.max_epochs = int(args.hpo_epochs)
    OmegaConf.set_struct(cfg, True)
    return cfg


def _overridden(args: argparse.Namespace) -> bool:
    return bool(args.smoke or args.final_epochs or args.hpo_trials or args.hpo_epochs)


def _setup_mlflow() -> Any:
    import mlflow
    from mlflow.tracking import MlflowClient

    db = P.OUTPUT_DIR / "mlflow" / "mlflow.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        artifacts = P.OUTPUT_DIR / "mlartifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    return MlflowClient(tracking_uri=mlflow.get_tracking_uri())


def _guard_smoke(args: argparse.Namespace) -> None:
    if _overridden(args) and not os.environ.get("THESIS_OUTPUT_DIR"):
        sys.exit("--smoke/--final-epochs/--hpo-trials/--hpo-epochs alteram o protocolo e exigem THESIS_OUTPUT_DIR "
                 "proprio para nao misturar com a pasta oficial.")


def _reference_cfg(args: argparse.Namespace, contract: str = "clean_pm10_decoder_proxy") -> DictConfig:
    case = P.CASES["lstm_direct__huber"]
    cfg = P.compose_cfg(case, phase="final", experiment_name=EXPERIMENT_NAME)
    OmegaConf.set_struct(cfg, False)
    cfg.feature_set.thesis_contract = contract
    OmegaConf.set_struct(cfg, True)
    return cfg


def _raw_csv(cfg: DictConfig) -> Path:
    station = list(cfg.data_source.estacoes)[0]
    return Path(str(cfg.data_source.data_root)) / str(cfg.data_source.raw_files[station])


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
def build_datasets(args: argparse.Namespace, contracts: list[str]) -> dict[str, str]:
    from src.training import trainer as trainer_mod

    paths: dict[str, str] = {}
    for contract in contracts:
        target = dataset_path(contract)
        cfg = _reference_cfg(args, contract)
        if target.exists() and args.skip_existing:
            paths[contract] = str(target)
            continue
        spec = trainer_mod._thesis_spec_from_cfg(cfg)
        raw_csv = _raw_csv(cfg)
        if not raw_csv.exists():
            sys.exit(f"CSV bruto nao encontrado: {raw_csv} (execute a partir da raiz do repositorio).")
        df = thesis_dataset.build_thesis_dataset_from_csv(
            raw_csv, end_training_date=cfg.training.train_end, spec=spec
        )
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(target, index=False)
        info = {**thesis_dataset.dataset_fingerprint(df), "contract": contract, "path": str(target),
                "train_end": str(cfg.training.train_end), "val_end": str(cfg.training.val_end),
                "raw_csv": str(raw_csv), "raw_csv_sha256": sha256_file(raw_csv),
                "parquet_sha256": sha256_file(target)}
        write_json(DATASETS_DIR / f"{contract}.json", info)
        print(f"[datasets] {contract}: {info['rows']} linhas {info['min_date']} -> {info['max_date']}", flush=True)
        paths[contract] = str(target)
    return paths


def _dataset_info(contract: str) -> dict[str, Any]:
    info_path = DATASETS_DIR / f"{contract}.json"
    return read_json(info_path) if info_path.exists() else {}


# --------------------------------------------------------------------------- #
# HPO
# --------------------------------------------------------------------------- #
def run_hpo(case: P.Case, args: argparse.Namespace, ds_path: str) -> dict[str, Any]:
    import mlflow

    from src.training.trainer import run_optuna_study

    target = hpo_path(case.name)
    if target.exists() and args.skip_existing:
        return read_json(target)
    cfg = _budget(P.compose_cfg(case, phase="hpo", experiment_name=EXPERIMENT_NAME), args)
    started = time.time()
    if case.family == "xgboost":
        from scripts.thesis import xgb_runner
        from src.training import trainer as trainer_mod

        raw_wide = thesis_dataset.load_raw_station_wide(_raw_csv(cfg), station=trainer_mod._thesis_spec_from_cfg(cfg).station)
        payload = xgb_runner.run_xgb_hpo(cfg, ds_path, raw_wide, case.name)
    else:
        with mlflow.start_run(run_name=f"{case.name}_hpo") as run:
            mlflow.set_tags({"suite": "thesis_protocol", "phase": "hpo", "case": case.name, "arch": case.arch})
            best = run_optuna_study(cfg, ds_path, run.info.run_id)
        payload = {
            "case": case.name, "family": "dl", "arch": case.arch, "loss": case.loss,
            "n_trials_requested": int(cfg.optimization.n_trials), "best_params": dict(best),
            "fold_specific_imputation": bool(cfg.training.hpo_fold_specific_imputation),
            "search_space": dict(P.SEARCH_SPACES[case.arch]),
        }
    payload.update({"seconds": round(time.time() - started, 1), "git": git_state(), "smoke": bool(args.smoke),
                    "protocol_override": _overridden(args)})
    write_json(target, payload)
    print(f"[hpo] {case.name}: {payload['best_params']}", flush=True)
    return payload


def _params_for(case: P.Case) -> dict[str, Any]:
    parent = case.hpo_from or case.name
    path = hpo_path(parent)
    if not path.exists():
        raise FileNotFoundError(f"HPO de {parent!r} ainda nao executada ({path}). Rode: hpo --case {parent}")
    return dict(read_json(path)["best_params"])


# --------------------------------------------------------------------------- #
# Treino final
# --------------------------------------------------------------------------- #
def _best_epoch(experiment: str, run_id: str) -> int | None:
    from src.training import trainer as trainer_mod

    ckpt = trainer_mod._resolve_checkpoint_dir(experiment, run_id) / "best_model.ckpt"
    if not ckpt.exists():
        return None
    import torch

    return int(torch.load(ckpt, map_location="cpu", weights_only=False).get("epoch", -1))


def _prune_run_artifacts(client: Any, run_id: str) -> None:
    """Remove copias volumosas de previsoes do armazenamento do MLflow (a copia oficial fica em runs/)."""
    from urllib.parse import unquote, urlparse

    try:
        uri = client.get_run(run_id).info.artifact_uri
        base = Path(unquote(urlparse(uri).path))
        for name in ("test_outputs", "validation_outputs"):
            shutil.rmtree(base / name, ignore_errors=True)
    except Exception:  # pragma: no cover - limpeza e' melhor-esforco
        pass


def run_final_dl(case: P.Case, seed: int, args: argparse.Namespace, ds_path: str, client: Any) -> dict[str, Any]:
    import mlflow

    from src.training import trainer as trainer_mod
    from src.training.trainer import run_final_model_training

    if summary_path(case.name, seed).exists() and args.skip_existing:
        return read_json(summary_path(case.name, seed))
    params = _params_for(case)
    cfg = _budget(P.compose_cfg(case, seed=seed, phase="final", experiment_name=EXPERIMENT_NAME), args)
    started = time.time()
    with mlflow.start_run(run_name=f"{case.name}_seed_{seed}") as run:
        mlflow.set_tags({"suite": "thesis_protocol", "phase": "final", "case": case.name, "seed": str(seed)})
        run_final_model_training(cfg=cfg, dataset_path=ds_path, best_params=params, parent_run_id=run.info.run_id)
        run_id = run.info.run_id
    out = run_dir(case.name, seed)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_mlflow"
    downloaded = Path(client.download_artifacts(run_id, "test_outputs", str(tmp)))
    pd.read_csv(downloaded / "test_predictions_window_level.csv").to_csv(predictions_path(case.name, seed), index=False)
    shutil.rmtree(tmp, ignore_errors=True)
    _prune_run_artifacts(client, run_id)

    ckpt = trainer_mod._resolve_checkpoint_dir(cfg.mlflow.experiment_name, run_id) / "best_model.ckpt"
    if ckpt.exists():
        CHECKPOINTS_DIR.joinpath(case.name).mkdir(parents=True, exist_ok=True)
        shutil.copy(ckpt, CHECKPOINTS_DIR / case.name / f"seed_{seed}.ckpt")

    frame = pd.read_csv(predictions_path(case.name, seed))
    summary = {
        "case": case.name, "family": "dl", "arch": case.arch, "loss": case.loss, "seed": int(seed),
        "residual": case.residual, "aux_event": case.aux_event, "contract": case.contract,
        "params": params, "params_from": case.hpo_from or case.name, "run_id": run_id,
        "best_epoch": _best_epoch(cfg.mlflow.experiment_name, run_id),
        "max_epochs": int(cfg.training.max_epochs_final), "test_pairs": int(len(frame)),
        "metrics": M.summarize(frame["y_true"], frame["y_pred"]),
        "seconds": round(time.time() - started, 1), "dataset": _dataset_info(case.contract),
        "git": git_state(), "smoke": bool(args.smoke), "protocol_override": _overridden(args),
    }
    write_json(summary_path(case.name, seed), summary)
    print(f"[final] {case.name} seed={seed} MAE={summary['metrics']['mae']:.4f}", flush=True)
    return summary


def run_final_xgb(case: P.Case, seed: int, args: argparse.Namespace, ds_path: str) -> dict[str, Any]:
    from scripts.thesis import xgb_runner

    if summary_path(case.name, seed).exists() and args.skip_existing:
        return read_json(summary_path(case.name, seed))
    cfg = _budget(P.compose_cfg(case, seed=seed, phase="final", experiment_name=EXPERIMENT_NAME), args)
    started = time.time()
    summary = xgb_runner.run_xgb_final(cfg, ds_path, case.name, seed, _params_for(case))
    summary.update({"seconds": round(time.time() - started, 1), "dataset": _dataset_info(case.contract),
                    "git": git_state(), "smoke": bool(args.smoke), "protocol_override": _overridden(args), "contract": case.contract})
    write_json(summary_path(case.name, seed), summary)
    print(f"[final] {case.name} seed={seed} MAE={summary['metrics']['mae']:.4f}", flush=True)
    return summary


def run_baselines(args: argparse.Namespace, ds_path: str) -> None:
    from scripts.thesis import baselines

    cfg = _budget(_reference_cfg(args), args)
    naive = baselines.run_naive(cfg, ds_path)
    ridge = baselines.run_ridge(cfg, ds_path)
    for name, summary in {**naive, "ridge": ridge}.items():
        print(f"[baseline] {name} MAE={summary['metrics']['mae']:.4f}", flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["plan", "datasets", "hpo", "final", "baselines", "all"])
    parser.add_argument("--group", nargs="*", default=None, choices=list(P.GROUPS))
    parser.add_argument("--case", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="permite executar com a arvore git modificada (o manifesto registra dirty=true)")
    parser.add_argument("--final-epochs", type=int, default=None, help="sobrescreve as epocas do treino final (teste)")
    parser.add_argument("--hpo-trials", type=int, default=None, help="sobrescreve o numero de tentativas da HPO (teste)")
    parser.add_argument("--hpo-epochs", type=int, default=None, help="sobrescreve as epocas por tentativa da HPO (teste)")
    parser.add_argument("--smoke", action="store_true", help="orcamento minimo para validar o codigo")
    parser.add_argument("--smoke-trials", type=int, default=2)
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.set_defaults(skip_existing=True)
    return parser


def _plan(cases: list[P.Case], seeds: list[int], args: argparse.Namespace) -> None:
    cfg = _budget(P.compose_cfg(P.CASES["lstm_direct__huber"], phase="hpo"), args)
    final_cfg = _budget(_reference_cfg(args), args)
    print(f"Saida: {P.OUTPUT_DIR}")
    print(f"Sementes: {seeds} | HPO: {cfg.optimization.n_trials} tentativas x {cfg.training.n_splits_validation} dobras "
          f"x ate {cfg.optimization.max_epochs} epocas | treino final: {final_cfg.training.max_epochs_final} epocas")
    print(f"{'caso':58s} {'grupo':13s} {'HPO proprio':11s} {'params de'}")
    for case in cases:
        print(f"{case.name:58s} {case.group:13s} {str(case.own_hpo):11s} {case.hpo_from or '-'}")
    n_hpo = sum(1 for c in cases if c.own_hpo)
    n_final = len(cases) * len(seeds)
    print(f"Total: {n_hpo} HPOs, {n_final} treinos finais.")


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    _guard_smoke(args)
    cfg = _reference_cfg(args)
    seeds = args.seeds or list(cfg.protocol.seeds)
    if args.smoke and not args.seeds:
        seeds = seeds[:1]
    cases = P.select_cases(groups=args.group, names=args.case)
    if args.stage == "plan":
        _plan(cases, seeds, args)
        return

    state = git_state()
    if state["dirty"] and not args.smoke and not args.allow_dirty and args.stage != "datasets":
        sys.exit("Arvore git modificada: faca commit (congele o codigo) antes da execucao oficial, "
                 "ou use --allow-dirty (o manifesto registrara dirty=true). Arquivos: "
                 + ", ".join(state["dirty_files"][:8]))
    write_manifest({"stage": args.stage, "seeds": seeds, "cases": [c.name for c in cases], "smoke": bool(args.smoke)})
    contracts = sorted({c.contract for c in cases} | {"clean_pm10_decoder_proxy"})
    ds_paths = build_datasets(args, contracts)
    if args.stage == "datasets":
        return
    client = _setup_mlflow()  # HPO e treino final registram no mesmo MLflow do protocolo

    if args.stage in {"hpo", "all"}:
        needed = {c.hpo_from or c.name: P.CASES[c.hpo_from or c.name] for c in cases}
        for case in needed.values():
            run_hpo(case, args, ds_paths[case.contract])
    if args.stage in {"final", "all"}:
        for case in cases:
            for seed in seeds:
                if case.family == "xgboost":
                    run_final_xgb(case, seed, args, ds_paths[case.contract])
                else:
                    run_final_dl(case, seed, args, ds_paths[case.contract], client)
    if args.stage in {"baselines", "all"}:
        run_baselines(args, ds_paths["clean_pm10_decoder_proxy"])


if __name__ == "__main__":
    main()
