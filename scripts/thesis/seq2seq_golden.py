"""Saidas de referencia (golden) do Seq2Seq com atencao para cada caso do protocolo.

Serve para enxugar/refatorar ``src/models/seq2seq_attention.py`` sem mudar o comportamento: para cada
caso do protocolo constroi o modelo com a mesma receita do treino (dimensoes reais do dataset Sapo),
semente fixa, e registra a estrutura de parametros e as saidas. ``tests/test_seq2seq_golden.py`` exige
resultado identico (bit a bit na CPU).

    python -m scripts.thesis.seq2seq_golden --write     # so ao mudar o comportamento de proposito
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.thesis import protocol as P

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "tests" / "golden" / "seq2seq_protocol_cases.npz"
DIMS = {"encoder_input_dim": 30, "input_dim": 30, "decoder_input_dim": 24, "decoder_input_dim_target_only": 1,
        "decoder_exog_dim": 23, "out_seq_len": 24, "target_idx_in_numeric": 4, "num_station_features": 1,
        "aux_target_dim": 0, "aux_target_indices_in_numeric": [], "aux_target_names": []}
HPO_LIKE = {"hidden_dim_encoder": 48, "hidden_dim_decoder": 40, "input_attention_hidden_dim": 24,
            "horizon_embedding_dim": 8, "dropout": 0.0, "num_layers": 1, "lr": 1e-3, "weight_decay": 0.0}


def golden_cases() -> list[str]:
    return sorted(n for n, c in P.CASES.items() if c.family == "dl" and c.arch.startswith("seq2seq_attention"))


def build_module(case_name: str):
    from src.models.seq2seq_attention import Seq2SeqAttnScheduledLightningModule

    cfg = P.compose_cfg(P.CASES[case_name], phase="final")
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    kwargs = {**DIMS, **model_cfg, **HPO_LIKE, "log_target": False, "scheduler": OmegaConf.to_container(cfg.training.scheduler),
              "log_train_metrics": False, "log_attention": False, "log_test_artifacts": False,
              "selection_metric_cfg": {}, "ignore_imputed_target_for_loss": True, "ignore_imputed_target_for_metrics": True}
    kwargs.pop("name", None)
    torch.manual_seed(1234)
    return Seq2SeqAttnScheduledLightningModule(**kwargs).eval()


def run_case(case_name: str) -> dict[str, np.ndarray]:
    module = build_module(case_name)
    g = torch.Generator().manual_seed(99)
    enc = torch.randn(3, 48, 30, generator=g)
    dec = torch.randn(3, 24, 24, generator=g)
    target = torch.randn(3, 24, generator=g)
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for tag in ("free", "teacher"):
            means, stds, attn, event = module.model(enc, dec)
            out[f"{tag}_means"] = means.numpy()
            out[f"{tag}_stds"] = stds.numpy()
            out[f"{tag}_attn"] = attn.numpy()
            if event is not None:
                out[f"{tag}_event"] = event.numpy()
    # passo de treino completo (perda + termos auxiliares) com mascara de alvos observados
    module.train()
    torch.manual_seed(5)
    batch = {"encoder_input": enc, "decoder_input": dec, "target_normalized": target,
             "mean_target": torch.full((3,), 9.0), "std_target": torch.full((3,), 7.0),
             "target_observed_mask": torch.rand(3, 24, generator=g) > 0.2}
    loss = module._compute_loss_and_metrics(batch, step_name="train")
    out["train_loss"] = np.array([float(loss)])
    module.eval()
    params = module.model.state_dict()
    out["param_names"] = np.array(sorted(params))
    out["param_sums"] = np.array([float(params[k].double().sum()) for k in sorted(params)])
    return out


def write_golden() -> Path:
    payload = {}
    for name in golden_cases():
        for key, value in run_case(name).items():
            payload[f"{name}::{key}"] = value
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, **payload)
    return GOLDEN_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        print(write_golden())
