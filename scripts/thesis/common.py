"""Utilitarios compartilhados: caminhos, manifesto de reproducao e serializacao."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

from scripts.thesis.protocol import OUTPUT_DIR, PROJECT_ROOT

RUNS_DIR = OUTPUT_DIR / "runs"
HPO_DIR = OUTPUT_DIR / "hpo"
DATASETS_DIR = OUTPUT_DIR / "datasets"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
TABLES_DIR = OUTPUT_DIR / "tables"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")  # escrita atomica: faixas paralelas nunca veem JSON parcial
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True, timeout=30
        )
        return out.stdout.strip()
    except Exception:  # pragma: no cover - ambiente sem git
        return ""


def git_state() -> dict[str, Any]:
    """Commit, ramo e estado da arvore (o manifesto deve citar arvore limpa)."""
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "dirty_files": status.splitlines()[:50],
    }


def environment_state() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for module in ("torch", "lightning", "xgboost", "optuna", "mlflow", "numpy", "pandas", "sklearn"):
        try:
            mod = __import__(module)
            info[module] = getattr(mod, "__version__", "?")
        except Exception:  # pragma: no cover
            info[module] = None
    try:
        import torch

        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # pragma: no cover
        pass
    return info


def run_dir(case_name: str, seed: int) -> Path:
    return RUNS_DIR / case_name / f"seed_{int(seed)}"


def predictions_path(case_name: str, seed: int) -> Path:
    """Previsoes por janela e horizonte, comprimidas (pandas le/escreve .csv.gz de forma transparente)."""
    return run_dir(case_name, seed) / "test_predictions_window_level.csv.gz"


def imputed_predictions_path(case_name: str, seed: int) -> Path:
    """Pares com alvo imputado (sensibilidade); nunca entram nas metricas oficiais."""
    return run_dir(case_name, seed) / "test_predictions_imputed_targets.csv.gz"


def summary_path(case_name: str, seed: int) -> Path:
    return run_dir(case_name, seed) / "summary.json"


def hpo_path(case_name: str) -> Path:
    return HPO_DIR / f"{case_name}.json"


def dataset_path(contract: str) -> Path:
    return DATASETS_DIR / f"{contract}.parquet"


def write_manifest(extra: dict[str, Any] | None = None) -> Path:
    """Registra commit, ambiente e configuracao base para a secao de reproducao."""
    from omegaconf import OmegaConf

    from scripts.thesis import protocol

    cfg = protocol.compose_cfg(protocol.CASES["lstm_direct__huber"], phase="final")
    payload = {
        "git": git_state(),
        "environment": environment_state(),
        "protocol_config": OmegaConf.to_container(
            cfg.protocol, resolve=True
        ),
        "training": OmegaConf.to_container(cfg.training, resolve=True),
        "dataset": OmegaConf.to_container(cfg.dataset, resolve=True),
        "cases": protocol.differences_table(),
        **(extra or {}),
    }
    path = OUTPUT_DIR / "manifest.json"
    write_json(path, payload)
    return path
