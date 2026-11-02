"""Resume os experimentos de treino no teste final (2021 a 2023): MAE, horas de pico e mudanças bruscas."""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MAIN = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runtime" / "reports"
OFFICIAL = MAIN / "thesis_protocol"
EXP = MAIN / "experiments_training"


def observed_change() -> pd.Series:
    ds = pd.read_parquet(OFFICIAL / "datasets" / "clean_pm10_decoder_proxy.parquet")
    s = ds.assign(t=pd.to_datetime(ds["Data e Hora"])).set_index("t")
    y = s["PM2.5"].where(s["PM2.5__miss"] == 0)
    return (y - y.shift(1)).abs()


def summarize(files: list[str], dy: pd.Series) -> dict:
    rows = []
    for f in files:
        p = pd.read_csv(f, parse_dates=["datetime"])
        p = p[p.datetime >= "2021-01-01"]
        ae = (p.y_pred - p.y_true).abs()
        d = dy.reindex(p.datetime.values).values
        rows.append({"MAE": ae.mean(), "MAE pico": ae[p.y_true >= 35].mean(),
                     "MAE brusca": ae[d >= 5].mean(), "MAE calma": ae[d < 2].mean(),
                     "MBE": (p.y_pred - p.y_true).mean()})
    out = pd.DataFrame(rows).mean().to_dict()
    out["sementes"] = len(rows)
    return out


def main() -> None:
    dy = observed_change()
    table = {}
    for case_dir in sorted(OFFICIAL.joinpath("runs").glob("*")):
        if case_dir.name in {"ridge", "xgboost__absolute", "seq2seq_attention_new__huber", "lstm_direct__huber", "seq2seq_attention__huber"}:
            table[("oficial", case_dir.name)] = summarize(sorted(glob.glob(f"{case_dir}/seed_*/test_predictions_window_level.csv.gz")), dy)
    for exp_dir in sorted(EXP.glob("E*")):
        for case_dir in sorted(exp_dir.joinpath("runs").glob("*")):
            files = sorted(glob.glob(f"{case_dir}/seed_*/test_predictions_window_level.csv*"))
            if files:
                table[(exp_dir.name, case_dir.name)] = summarize(files, dy)
    df = pd.DataFrame(table).T.round(3)
    print(df.to_string())


if __name__ == "__main__":
    main()
