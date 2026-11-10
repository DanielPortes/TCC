"""Contraprova da atencao aprendida (Jain e Wallace, 2019) nos modelos com atencao.

Para cada checkpoint salvo pelo protocolo, substitui a atencao aprendida por pesos
alternativos no teste (sem retreinar) e mede o efeito:

* ``learned``: atencao aprendida (referencia);
* ``uniform``: media uniforme dos estados do codificador;
* ``last``: apenas o ultimo estado; ``lag24``/``lag48``: apenas o estado defasado;
* ``zero_context``: remove o contexto de atencao.

Se ``uniform`` (ou outro padrao fixo) produz o mesmo erro que ``learned``, a atencao
temporal aprendida nao e funcionalmente decisiva (a leitura adotada no Capitulo 5).

Uso::

    python -m scripts.thesis.attention_counterfactual --case seq2seq_attention_new__huber
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.thesis import analyze
from scripts.thesis import protocol as P
from scripts.thesis.common import CHECKPOINTS_DIR, DATASETS_DIR, TABLES_DIR
from src.data import datasets, processing
from src.evaluation import metrics as M
from src.models.base import invert_log1p_pm25_safe
from src.training.trainer import MODEL_CLASSES

DIAG_NAMES = {
    "attention_entropy_norm": "Entropia normalizada", "attention_max_weight": "Peso máximo",
    "attention_top3_mass": "Massa nas 3 maiores posições", "attention_last_step_mass": "Massa na última hora",
    "attention_last6_mass": "Massa nas últimas 6 horas", "attention_lag24_aligned_mass": "Massa no mesmo horário do dia anterior",
    "attention_lag48_aligned_mass": "Massa no mesmo horário de dois dias antes",
}
MODE_NAMES = {"learned": "aprendidos", "uniform": "uniformes", "bucket_uniform": "uniformes por faixa",
              "last": "só a última hora", "lag24": "só 24 h antes", "lag48": "só 48 h antes", "zero_context": "contexto zerado"}
PERIOD_NAMES = {"teste_historico": "teste preliminar", "holdout": "teste final"}
MODES = ("learned", "uniform", "bucket_uniform", "last", "lag24", "lag48", "zero_context")
DIAGNOSTIC_MODES = ("learned", "uniform", "bucket_uniform")


def build_test_loader(cfg, dataset_path: str, batch_size: int = 4096) -> DataLoader:
    df = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    numeric_cols = sorted(c for c in df.columns if c not in ["Data e Hora", "Estacao"]
                          and pd.api.types.is_numeric_dtype(df[c]))
    train_dates, _, test_dates = processing.resolve_holdout_split_dates(
        sorted(df["Data e Hora"].unique()), split_cfg=cfg.training)
    stats = processing.compute_station_stats(
        df[df["Data e Hora"].isin(train_dates)], numeric_cols,
        ignore_imputed_values=bool(cfg.get("normalization", {}).get("ignore_imputed_values", False)))
    _, dataset_class = MODEL_CLASSES[cfg.model.name]
    ds = dataset_class(
        df[df["Data e Hora"].isin(test_dates)], cfg.experiment.in_seq_len, cfg.experiment.out_seq_len,
        cfg.data_source.target_col, stats, return_dates=True, device="cpu", fast_indexing=False,
        return_station=True,
        decoder_exog_exclude_prefixes=cfg.model.get("decoder_exog_exclude_prefixes", []),
        decoder_exog_allowlist_prefixes=cfg.model.get("decoder_exog_allowlist_prefixes", None),
        decoder_exog_allowlist_exact=cfg.model.get("decoder_exog_allowlist_exact", None),
        decoder_exog_mode=cfg.model.get("decoder_exog_mode", "default"),
        include_station_features=cfg.model.get("include_station_features", True),
        return_full_target=cfg.model.get("return_full_target", False),
        full_target_indices=cfg.model.get("full_target_indices", None),
        window_stride=int(cfg.dataset.eval_window_stride),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=datasets.fast_collate_fn)


def load_model(ckpt_path: Path, device: torch.device):
    model_class, _ = MODEL_CLASSES["seq2seq_attention"]
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = model_class(**dict(checkpoint.get("hyper_parameters", {})))
    model.load_state_dict(dict(checkpoint["state_dict"]), strict=True)
    return model.to(device).eval()


@torch.no_grad()
def predict_mode(model, loader: DataLoader, device: torch.device, mode: str) -> pd.DataFrame:
    model.model.decoder.attention.set_override_mode(mode)
    model._reset_attention_diagnostics_state()
    frames = []
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        means_norm, _stds, attention, _event = model.model(
            batch["encoder_input"], batch["decoder_input"],
            encoder_target_observed_mask=batch.get("encoder_target_observed_mask"))
        if attention is not None:
            model._update_attention_diagnostics(attention.detach())
        scale, shift = batch["std_target"].unsqueeze(1), batch["mean_target"].unsqueeze(1)
        pred = means_norm * scale + shift
        true = batch["target_normalized"] * scale + shift
        if model.hparams.get("log_target", False):
            pred, true = invert_log1p_pm25_safe(pred), invert_log1p_pm25_safe(true)
        mask = model._get_target_observed_mask(batch, true, for_metrics=True)
        b, h = true.shape
        dates = model._extract_dates(batch.get("dates", []), b, h)
        frame = pd.DataFrame({
            "datetime": np.asarray(dates).reshape(-1),
            "horizon_step": np.tile(np.arange(1, h + 1), b),
            "y_true": true.cpu().numpy().reshape(-1).round(4),
            "y_pred": np.clip(pred.cpu().numpy().reshape(-1), 0.0, None),
        })
        if mask is not None:
            frame = frame[mask.cpu().numpy().reshape(-1)]
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    return out[np.isfinite(out["y_true"]) & np.isfinite(out["y_pred"])].reset_index(drop=True)


def run(case: str, seeds: list[int], modes: tuple[str, ...], out_dir: Path) -> pd.DataFrame:
    cfg = P.compose_cfg(P.CASES[case], phase="final")
    periods = analyze.default_periods(str(cfg.protocol.holdout_start), dev_start=str(cfg.training.val_end))
    dataset_path = str(DATASETS_DIR / f"{P.CASES[case].contract}.parquet")
    loader = build_test_loader(cfg, dataset_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    for seed in seeds:
        ckpt = CHECKPOINTS_DIR / case / f"seed_{seed}.ckpt"
        if not ckpt.exists():
            print(f"[aviso] checkpoint ausente: {ckpt}")
            continue
        model = load_model(ckpt, device)
        learned = predict_mode(model, loader, device, "learned").set_index(["datetime", "horizon_step"])
        diag_rows.append({"case": case, "seed": seed, "modo": "learned", **model._attention_diagnostics()})
        grouped = model.model.decoder.attention.group_mode == "lag_buckets"
        for mode in modes:
            if mode == "bucket_uniform" and not grouped:
                continue
            frame = learned.reset_index() if mode == "learned" else predict_mode(model, loader, device, mode)
            if mode in DIAGNOSTIC_MODES and mode != "learned":
                diag_rows.append({"case": case, "seed": seed, "modo": mode, **model._attention_diagnostics()})
            joined = frame.set_index(["datetime", "horizon_step"]).join(
                learned[["y_pred"]].rename(columns={"y_pred": "y_learned"}), how="inner").reset_index()
            for pname, period in periods.items():
                sub = S_restrict(joined, period)
                if sub.empty:
                    continue
                summary = M.summarize(sub["y_true"], sub["y_pred"], thresholds=(35.0,))
                rows.append({
                    "case": case, "seed": seed, "modo": mode, "periodo": pname, "mae": summary["mae"],
                    "rmse": summary["rmse"], "peak35_mae": summary["peak35_mae"], "std_ratio": summary["std_ratio"],
                    "delta_mae_vs_aprendida": summary["mae"] - M.mae(sub["y_true"], sub["y_learned"]),
                    "mudanca_media_previsao": float(np.mean(np.abs(sub["y_pred"] - sub["y_learned"]))),
                })
    result = pd.DataFrame(rows)
    write_tables(case, result, pd.DataFrame(diag_rows), out_dir)
    return result


def write_tables(case: str, result: pd.DataFrame, diag: pd.DataFrame, out_dir: Path) -> None:
    """Grava CSV e LaTeX (também usada por ``--tables-only``, sem recalcular as previsões)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not diag.empty:  # uniforme = entropia normalizada 1,0 e massa 1/48 (0,0208) em cada defasagem
        diag.to_csv(out_dir / f"atencao_diagnostico_{case}.csv", index=False)
        mean = diag.drop(columns=["case", "seed"]).groupby("modo").mean().T.reset_index(names="métrica")
        mean = mean.rename(columns={"learned": "aprendida", "uniform": "uniforme por posição", "bucket_uniform": "uniforme por faixa"})
        mean["métrica"] = mean["métrica"].map(DIAG_NAMES).fillna(mean["métrica"])
        mean = mean[["métrica", "aprendida", "uniforme por faixa", "uniforme por posição"]]
        (out_dir / f"atencao_diagnostico_{case}.tex").write_text(
            analyze.to_latex(mean, f"Diagnóstico da atenção aprendida frente a pesos uniformes ({analyze.pretty(case)})",
                             f"tab:atencao_diag_{case}", headers={"métrica": "Medida"}), encoding="utf-8")
    result.to_csv(out_dir / f"atencao_contrafactual_{case}.csv", index=False)
    if not result.empty:
        agg = result.groupby(["periodo", "modo"], as_index=False)[
            ["mae", "delta_mae_vs_aprendida", "peak35_mae", "mudanca_media_previsao"]].mean()
        order = {m: i for i, m in enumerate(MODES)}
        agg = agg.sort_values(["periodo", "modo"], key=lambda col: col.map(order) if col.name == "modo" else col)
        (out_dir / f"atencao_contrafactual_{case}.tex").write_text(
            analyze.to_latex(agg.assign(periodo=agg["periodo"].map(PERIOD_NAMES).fillna(agg["periodo"]),
                                        modo=agg["modo"].map(MODE_NAMES).fillna(agg["modo"])),
                             f"Troca dos pesos de atenção ({analyze.pretty(case)})", f"tab:atencao_{case}",
                             headers={"periodo": "Período", "modo": "Pesos usados", "mae": "MAE",
                                      "delta_mae_vs_aprendida": "Δ MAE vs. aprendida", "peak35_mae": "MAE ≥35",
                                      "mudanca_media_previsao": "Mudança média da previsão"}), encoding="utf-8")


def S_restrict(df: pd.DataFrame, period) -> pd.DataFrame:
    from src.evaluation.stats import restrict_period

    return restrict_period(df, period[0], period[1])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", default="seq2seq_attention_new__huber")
    parser.add_argument("--seeds", nargs="*", type=int, default=[42, 7, 21, 123])
    parser.add_argument("--modes", nargs="*", default=list(MODES), choices=list(MODES))
    parser.add_argument("--out", type=Path, default=TABLES_DIR)
    parser.add_argument("--tables-only", action="store_true",
                        help="refaz apenas o LaTeX a partir dos CSV já gravados (não recalcula previsões)")
    args = parser.parse_args(argv)
    if args.tables_only:
        write_tables(args.case, pd.read_csv(args.out / f"atencao_contrafactual_{args.case}.csv"),
                     pd.read_csv(args.out / f"atencao_diagnostico_{args.case}.csv"), args.out)
        return
    result = run(args.case, args.seeds, tuple(args.modes), args.out)
    if not result.empty:
        print(result.groupby(["periodo", "modo"])[["mae", "delta_mae_vs_aprendida"]].mean().round(4))


if __name__ == "__main__":
    main()
