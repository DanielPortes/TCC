"""Experimentos fora do protocolo oficial: efeito do treino, dos dados e da perda.

Executa o treino final (e, nos experimentos com ``hpo``, também a busca de hiperparâmetros) de um caso,
alterando um conjunto de fatores, e grava tudo em THESIS_OUTPUT_DIR/<experimento> (obrigatório), sem tocar
nos resultados oficiais. O estudo do Optuna recebe um sufixo próprio, para não retomar o estudo oficial.
O teste final (2021 a 2023) é o mesmo em todos os experimentos.

Uso:
    THESIS_OUTPUT_DIR=runtime/reports/experiments_training THESIS_OFFICIAL_DIR=runtime/reports/thesis_protocol \
    python -m scripts.thesis.experiments_training --case seq2seq_attention_new__huber --exp E1 --seeds 42 7
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

OFFICIAL = Path(os.environ.get("THESIS_OFFICIAL_DIR", Path(__file__).resolve().parents[2] / "runtime" / "reports" / "thesis_protocol"))

TRAIN_END_RECENT, VAL_END_RECENT = "2020-05-27 06:30:00", "2020-12-31 23:30:00"

# imputação no treino; lote; fim do treino e da validação; agenda por passo; delta da Huber;
# busca própria de hiperparâmetros; objetivo e profundidade do XGBoost
BASE = {"imputation": "linear", "batch": None, "train_end": None, "val_end": None, "step_schedule": False,
        "huber_delta": None, "hpo": False, "xgb_objective": None, "xgb_depth": None}
EXPERIMENTS = {
    "E0": {},
    "E1": {"batch": 256},
    "E2": {"imputation": "ffill"},
    "E3": {"imputation": "ffill", "batch": 256},
    "E4": {"imputation": "ffill", "batch": 256, "train_end": TRAIN_END_RECENT, "val_end": VAL_END_RECENT},
    "E5": {"imputation": "ffill", "batch": 256, "step_schedule": True},
    "E6": {"imputation": "ffill", "batch": 256, "step_schedule": True, "hpo": True},
    "E7": {"imputation": "ffill", "batch": 256, "step_schedule": True, "huber_delta": 1000.0},
    "E8a": {"xgb_objective": "reg:squarederror"},
    "E8b": {"xgb_depth": 1},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = parser.parse_args()
    out_root = os.environ.get("THESIS_OUTPUT_DIR")
    if not out_root:
        raise SystemExit("Defina THESIS_OUTPUT_DIR para não sobrescrever o protocolo oficial.")
    exp = {**BASE, **EXPERIMENTS[args.exp]}
    exp_root = Path(out_root) / args.exp
    os.environ["THESIS_OUTPUT_DIR"] = str(exp_root)

    # os módulos leem THESIS_OUTPUT_DIR na importação
    from omegaconf import OmegaConf

    from scripts.thesis import protocol as P
    from scripts.thesis import run_protocol as RP
    from scripts.thesis import xgb_runner
    from scripts.thesis.common import HPO_DIR, hpo_path
    from src.data import thesis_dataset
    from src.training import trainer as trainer_mod

    HPO_DIR.mkdir(parents=True, exist_ok=True)
    if not exp["hpo"]:
        for f in (OFFICIAL / "hpo").glob("*.json"):
            shutil.copy(f, HPO_DIR / f.name)

    case = P.CASES[args.case] if args.case != "ridge" else P.CASES["lstm_direct__huber"]
    original_compose = P.compose_cfg

    def compose(case_, **kw):
        cfg = original_compose(case_, **kw)
        OmegaConf.set_struct(cfg, False)
        cfg.imputation.name = exp["imputation"]
        if exp["batch"]:
            cfg.training.batch_size_train = int(exp["batch"])
        if exp["train_end"]:
            cfg.training.train_end = exp["train_end"]
            cfg.training.val_end = exp["val_end"]
        if exp["step_schedule"]:
            cfg.training.scheduler.interval = "step"
        cfg.optimization.study_name_suffix = f"exp_{args.exp}"
        OmegaConf.set_struct(cfg, True)
        return cfg

    P.compose_cfg = compose

    original_params = RP._params_for

    def params_for(case_):
        params = original_params(case_)
        if exp["huber_delta"] is not None and "loss_huber_delta" in params:
            params["loss_huber_delta"] = float(exp["huber_delta"])
        if exp["xgb_depth"] is not None and "max_depth" in params:
            params["max_depth"] = int(exp["xgb_depth"])
        return params

    RP._params_for = params_for
    if exp["xgb_objective"]:
        original_native = xgb_runner.native_params
        xgb_runner.native_params = lambda params, seed, objective=None: original_native(params, seed, exp["xgb_objective"])

    cfg = compose(case, phase="final")
    spec = trainer_mod._thesis_spec_from_cfg(cfg)
    ds_dir = exp_root / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    ds_path = ds_dir / f"{case.contract}.parquet"
    if not ds_path.exists():
        df = thesis_dataset.build_thesis_dataset_from_csv(RP._raw_csv(cfg), end_training_date=cfg.training.train_end, spec=spec)
        df.to_parquet(ds_path, index=False)

    run_args = argparse.Namespace(skip_existing=True, smoke=False, final_epochs=None, hpo_trials=None, hpo_epochs=None)
    client = RP._setup_mlflow()
    if args.case == "ridge":
        RP.run_baselines(run_args, str(ds_path))
        return
    if exp["hpo"] and not hpo_path(case.name).exists():
        RP.run_hpo(case, run_args, str(ds_path))
    for seed in args.seeds:
        if case.family == "dl":
            RP.run_final_dl(case, seed, run_args, str(ds_path), client)
        else:
            RP.run_final_xgb(case, seed, run_args, str(ds_path))


if __name__ == "__main__":
    main()
