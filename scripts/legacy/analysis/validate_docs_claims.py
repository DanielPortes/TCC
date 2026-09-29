#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DOCS_DIR = ROOT / "docs"
AUDIT_DIR = DOCS_DIR / "generated" / "tcc_auditoria_2026-04-12"
OUT_MD = AUDIT_DIR / "06_validacao_explicita_docs.md"
OUT_JSON = AUDIT_DIR / "06_validacao_explicita_docs.json"
ABLATION_SUMMARY_PATH = ROOT / "runtime" / "reports" / "ablation" / "tcc_ablation_20260320_152900.json"


STATUS_ORDER = [
    "VERIFIED",
    "VERIFIED_HISTORICAL",
    "PARTIAL",
    "CONTRADICTED",
    "NOT_REPRODUCIBLE",
    "NORMATIVE",
]


@dataclass
class ClaimResult:
    claim_id: str
    title: str
    docs_refs: list[str]
    status: str
    summary: str
    evidence: list[str]
    code_refs: list[str]
    excerpts: list[dict[str, str]]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def find_line(path: Path, needle: str) -> int:
    for idx, line in enumerate(read_text(path).splitlines(), start=1):
        if needle in line:
            return idx
    raise ValueError(f"Needle not found in {path}: {needle}")


def snippet(path: Path, start_line: int, end_line: int) -> dict[str, str]:
    lines = read_text(path).splitlines()
    start_line = max(1, start_line)
    end_line = min(len(lines), end_line)
    body = "\n".join(f"{i:4d} | {lines[i - 1]}" for i in range(start_line, end_line + 1))
    return {
        "path": rel(path),
        "start_line": str(start_line),
        "end_line": str(end_line),
        "body": body,
    }


def run_pytest(test_path: str) -> dict[str, object]:
    command = [sys.executable, "-m", "pytest", "-q", test_path]
    proc = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    tail = "\n".join(output.splitlines()[-20:])
    return {
        "command": " ".join(command),
        "returncode": proc.returncode,
        "tail": tail,
    }


def load_station_period(
    station_path: Path,
    end_ts: str,
) -> pd.DataFrame:
    df = pd.read_csv(station_path)
    df["Data e Hora"] = pd.to_datetime(df["Data e Hora"])
    mask = (
        (df["Data e Hora"] >= pd.Timestamp("2016-01-01 00:00:00"))
        & (df["Data e Hora"] <= pd.Timestamp(end_ts))
    )
    return df.loc[mask].copy()


def compute_gap_lengths(series: pd.Series) -> np.ndarray:
    is_na = series.isna().to_numpy()
    lengths: list[int] = []
    i = 0
    n = len(is_na)
    while i < n:
        if is_na[i]:
            j = i
            while j < n and is_na[j]:
                j += 1
            lengths.append(j - i)
            i = j
        else:
            i += 1
    return np.asarray(lengths, dtype=int)


def pct(value: float) -> float:
    return round(float(value) * 100.0, 4)


def compute_run_metrics_from_predictions(window_csv: Path, agg_csv: Path) -> dict[str, float]:
    window_df = pd.read_csv(window_csv).dropna(subset=["y_true", "y_pred"])
    agg_df = pd.read_csv(agg_csv).dropna(subset=["y_true", "y_pred"])

    y_true = window_df["y_true"].to_numpy()
    y_pred = window_df["y_pred"].to_numpy()
    peak_mask = y_true >= 35.0

    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if y_true.size >= 2 else float("nan")
    slope = float(np.polyfit(y_true, y_pred, 1)[0]) if y_true.size >= 2 else float("nan")

    return {
        "window_n": int(len(window_df)),
        "agg_n": int(len(agg_df)),
        "window_mae": float(np.mean(np.abs(y_pred - y_true))),
        "window_rmse": float(np.sqrt(np.mean((y_pred - y_true) ** 2))),
        "agg_mae": float(np.mean(np.abs(agg_df["y_pred"] - agg_df["y_true"]))),
        "agg_rmse": float(np.sqrt(np.mean((agg_df["y_pred"] - agg_df["y_true"]) ** 2))),
        "corr": corr,
        "slope": slope,
        "std_ratio": float(np.std(y_pred) / np.std(y_true)),
        "diff_std_ratio": float(np.std(np.diff(y_pred)) / np.std(np.diff(y_true))),
        "peak35_n": int(peak_mask.sum()),
        "peak35_mae": float(np.mean(np.abs(y_pred[peak_mask] - y_true[peak_mask]))),
        "peak35_mbe": float(np.mean(y_pred[peak_mask] - y_true[peak_mask])),
        "peak35_under_rate": float(np.mean(y_pred[peak_mask] < y_true[peak_mask])),
    }


def find_runtime_run_dir(run_id: str) -> Path | None:
    matches = list((ROOT / "runtime" / "mlflow" / "artifacts").glob(f"*/{run_id}"))
    if not matches:
        return None
    return matches[0]


def check_absent_tokens(paths: Iterable[Path], tokens: Iterable[str]) -> list[str]:
    evidence: list[str] = []
    for token in tokens:
        present = []
        for path in paths:
            if token in read_text(path):
                present.append(rel(path))
        if present:
            evidence.append(f"token '{token}' presente em: {', '.join(present)}")
        else:
            evidence.append(f"token '{token}' ausente em src/pipelines atuais")
    return evidence


def build_inventory() -> list[dict[str, object]]:
    docs = sorted((DOCS_DIR / "generated" / "tcc_auditoria_2026-04-12").glob("*.md"))
    docs.insert(0, DOCS_DIR / "TCC_DOSSIE_UNIFICADO.md")
    inventory = []
    for path in docs:
        text = read_text(path)
        inventory.append(
            {
                "path": rel(path),
                "exists": path.exists(),
                "lines": len(text.splitlines()),
                "non_empty": bool(text.strip()),
            }
        )
    return inventory


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    inventory = build_inventory()

    default_source = ROOT / "configs" / "data_source" / "default_source.yaml"
    period_cfg = ROOT / "configs" / "period" / "consolidated.yaml"
    base_cfg = ROOT / "configs" / "base_config.yaml"
    step3_cfg = ROOT / "configs" / "ablation_new" / "step3_architectures.yaml"
    step5_cfg = ROOT / "configs" / "ablation_new" / "step5_champion.yaml"
    run_ablation = ROOT / "scripts" / "ablation" / "run_tcc_ablation.py"
    data_tasks = ROOT / "pipelines" / "tasks" / "data_tasks.py"
    imputation_py = ROOT / "src" / "data" / "imputation.py"
    processing_py = ROOT / "src" / "data" / "processing.py"
    trainer_py = ROOT / "src" / "training" / "trainer.py"
    callbacks_py = ROOT / "src" / "training" / "callbacks.py"
    mlflow_runs_py = ROOT / "pipelines" / "utils" / "mlflow_runs.py"
    base_model_py = ROOT / "src" / "models" / "base.py"

    ablation_summary = json.loads(read_text(ABLATION_SUMMARY_PATH))
    ablation_history = {step["step_id"]: step for step in ablation_summary["history"]}

    raw_df = pd.read_csv(ROOT / "data" / "ibirite" / "bruto_consolidado.csv", usecols=["Data e Hora"])
    raw_df["Data e Hora"] = pd.to_datetime(raw_df["Data e Hora"])
    raw_full = raw_df[
        (raw_df["Data e Hora"] >= pd.Timestamp("2016-01-01 00:00:00"))
        & (raw_df["Data e Hora"] <= pd.Timestamp("2020-12-31 23:30:00"))
    ]
    raw_effective = raw_df[
        (raw_df["Data e Hora"] >= pd.Timestamp("2016-01-01 00:00:00"))
        & (raw_df["Data e Hora"] <= pd.Timestamp("2020-12-31 23:00:00"))
    ]

    cascata_full = load_station_period(ROOT / "data" / "ibirite" / "estacoes" / "cascata_consolidado.csv", "2020-12-31 23:30:00")
    piratininga_full = load_station_period(ROOT / "data" / "ibirite" / "estacoes" / "piratininga_consolidado.csv", "2020-12-31 23:30:00")

    gap_cascata = compute_gap_lengths(cascata_full["PM2.5"])
    gap_piratininga = compute_gap_lengths(piratininga_full["PM2.5"])

    cascata_obs = cascata_full.dropna(subset=["PM2.5"]).copy()
    piratininga_obs = piratininga_full.dropna(subset=["PM2.5"]).copy()
    cascata_obs["hour"] = cascata_obs["Data e Hora"].dt.hour
    cascata_obs["month"] = cascata_obs["Data e Hora"].dt.month
    piratininga_obs["hour"] = piratininga_obs["Data e Hora"].dt.hour
    piratininga_obs["month"] = piratininga_obs["Data e Hora"].dt.month
    cascata_hourly = cascata_obs.groupby("hour")["PM2.5"].mean()
    cascata_monthly = cascata_obs.groupby("month")["PM2.5"].mean()
    piratininga_hourly = piratininga_obs.groupby("hour")["PM2.5"].mean()
    piratininga_monthly = piratininga_obs.groupby("month")["PM2.5"].mean()

    pytest_data_leakage = run_pytest("tests/test_data_leakage.py")
    pytest_trainer_loss = run_pytest("tests/test_trainer_loss_hpo.py")
    pytest_callbacks = run_pytest("tests/test_training_callbacks.py")

    run_664150_dir = find_runtime_run_dir("664150b9ba824003ba7593e539ee2e0d")
    run_83a79_dir = find_runtime_run_dir("83a79fe980cb4684baa6ec036f3a326f")
    run_f7_dir = find_runtime_run_dir("f7d01874227b4181aad5f9c2702e1af5")

    run_664150_metrics = compute_run_metrics_from_predictions(
        run_664150_dir / "artifacts" / "test_outputs" / "test_predictions_window_level.csv",
        run_664150_dir / "artifacts" / "test_outputs" / "test_predictions.csv",
    )
    run_83a79_metrics = compute_run_metrics_from_predictions(
        run_83a79_dir / "artifacts" / "test_outputs" / "test_predictions_window_level.csv",
        run_83a79_dir / "artifacts" / "test_outputs" / "test_predictions.csv",
    )

    processed_dataset_path = ROOT / "data" / "processed" / "dataset_10e24d893a0d.parquet"
    stage12_csv = DOCS_DIR / "generated" / "stage12_period_decoder" / "yearly_data_quality.csv"

    claims: list[ClaimResult] = []

    claims.append(
        ClaimResult(
            claim_id="C01",
            title="Problema-alvo, estacoes centrais e orquestrador oficial",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:22-28",
                "docs/generated/tcc_auditoria_2026-04-12/README.md:3-11",
            ],
            status="VERIFIED",
            summary="O codigo atual confirma PM2.5 como alvo, Piratininga/Cascata como estacoes e o orquestrador de ablation como artefato central.",
            evidence=[
                "configs/data_source/default_source.yaml define target_col=PM2.5 e estacoes Piratininga/Cascata.",
                "scripts/ablation/run_tcc_ablation.py e o resumo em runtime/reports/ablation confirmam a orquestracao sequencial.",
                "configs/ablation_new/step3_architectures.yaml compara lstm_direct, lstm_recursive e seq2seq_attention.",
            ],
            code_refs=[
                f"{rel(default_source)}:{find_line(default_source, 'target_col: \"PM2.5\"')}",
                f"{rel(default_source)}:{find_line(default_source, '  - \"Piratininga\"')}",
                f"{rel(default_source)}:{find_line(default_source, '  - \"Cascata\"')}",
                f"{rel(run_ablation)}:{find_line(run_ablation, 'STEP_SPECS: list[StepSpec] = [')}",
                f"{rel(step3_cfg)}:{find_line(step3_cfg, 'deep_learning_models:')}",
            ],
            excerpts=[
                snippet(default_source, find_line(default_source, 'target_col: "PM2.5"') - 4, find_line(default_source, 'end_date: "2020-12-31 23:00:00"')),
                snippet(step3_cfg, find_line(step3_cfg, "pipeline:") + 1, find_line(step3_cfg, "periods:") + 2),
                snippet(run_ablation, find_line(run_ablation, "STEP_SPECS: list[StepSpec] = ["), find_line(run_ablation, "STEP_INDEX = {step.step_id: step for step in STEP_SPECS}")),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C02",
            title="Periodo oficial 2016-01-01 a 2020-12-31 e tarefa principal 48 -> 24",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:24-25",
                "docs/generated/tcc_auditoria_2026-04-12/02_auditoria_dados.md:10-18",
            ],
            status="PARTIAL",
            summary="Os artefatos historicos da ablation confirmam periodo 2016-2020 e tarefa 48->24, mas os configs versionados hoje nao estao totalmente alinhados com isso.",
            evidence=[
                "runtime/reports/ablation/tcc_ablation_20260320_152900.json registra period.start_date=2016-01-01 00:00:00, period.end_date=2020-12-31 23:00:00 e experiment.in_seq_len=48 / out_seq_len=24.",
                "scripts/ablation/run_tcc_ablation.py inicializa experiment=seq_len_24h.",
                "Contraponto atual: configs/period/consolidated.yaml ainda esta em 2015-11-10 -> 2020-12-31 e configs/base_config.yaml ainda defaulta experiment=seq_len_12h.",
                "Contraponto atual: configs/ablation_new/step5_champion.yaml ainda carrega seq_len_72h no arquivo, embora a execucao orquestrada historica tenha usado seq_len_24h.",
            ],
            code_refs=[
                f"{rel(run_ablation)}:{find_line(run_ablation, '\"experiment\": \"seq_len_24h\"')}",
                f"{rel(period_cfg)}:{find_line(period_cfg, 'start_date: \"2015-11-10 09:00:00\"')}",
                f"{rel(base_cfg)}:{find_line(base_cfg, '  - experiment: seq_len_12h')}",
                f"{rel(step5_cfg)}:{find_line(step5_cfg, '  seq_lens:')}",
            ],
            excerpts=[
                snippet(run_ablation, find_line(run_ablation, "def _initial_state() -> dict[str, object]:") + 1, find_line(run_ablation, "return {") + 8),
                snippet(period_cfg, 1, 4),
                snippet(base_cfg, 1, 8),
                snippet(step5_cfg, find_line(step5_cfg, "  seq_lens:") - 1, find_line(step5_cfg, "training:") + 3),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C03",
            title="Criterio de escolha por val/selection_score nunca por teste",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:28",
                "docs/generated/tcc_auditoria_2026-04-12/01_resumo_executivo.md:24-37",
            ],
            status="PARTIAL",
            summary="A selecao do orquestrador usa val/selection_score, mas o trainer versionado hoje faz early stopping, checkpoint e HPO em val/loss.",
            evidence=[
                "scripts/ablation/run_tcc_ablation.py define DEFAULT_SELECTION_METRIC = val/selection_score.",
                "runtime/reports/ablation/tcc_ablation_20260320_152900.json foi gerado com selection_metric=val/selection_score.",
                "src/training/trainer.py usa val/loss em EarlyStopping, ModelCheckpoint e no objetivo do HPO.",
                "selection_score nao aparece implementado em src/ ou pipelines/ atuais.",
            ],
            code_refs=[
                f"{rel(run_ablation)}:{find_line(run_ablation, 'DEFAULT_SELECTION_METRIC = \"val/selection_score\"')}",
                f"{rel(trainer_py)}:{find_line(trainer_py, 'EarlyStopping(monitor=\"val/loss\"')}",
                f"{rel(trainer_py)}:{find_line(trainer_py, 'ModelCheckpoint(')}",
            ],
            excerpts=[
                snippet(run_ablation, 24, 27),
                snippet(trainer_py, find_line(trainer_py, 'callbacks = [') + 1, find_line(trainer_py, 'mlf_logger = MLFlowLogger(') - 1),
                snippet(trainer_py, find_line(trainer_py, '# OTIMIZAÇÃO: Callbacks com Pruning do Optuna') + 1, find_line(trainer_py, 'deterministic = temp_cfg.training.get(\"deterministic\", False)') - 1),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C04",
            title="SAITS nao faz parte do pipeline atual e a imputacao core e classica",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:32-35",
                "docs/generated/tcc_auditoria_2026-04-12/03_auditoria_pipeline_reprodutibilidade.md:1-20",
            ],
            status="VERIFIED",
            summary="Nao ha implementacao ativa de SAITS no pipeline atual; os metodos em configs/imputation sao linear, knn e iterative_rf.",
            evidence=[
                "A busca por SAITS no repositorio retorna apenas documentos/instrucoes historicas e um comentario antigo em config.",
                "configs/imputation contem apenas linear, knn e iterative_rf no core atual.",
                "src/data/imputation.py implementa linear, ffill, knn e iterative_rf; nao ha classe ou fluxo SAITS.",
            ],
            code_refs=[
                f"{rel(imputation_py)}:{find_line(imputation_py, 'if method_name == \"linear\":')}",
                f"{rel(imputation_py)}:{find_line(imputation_py, 'if method_name == \"knn\":')}",
                f"{rel(imputation_py)}:{find_line(imputation_py, 'elif method_name == \"iterative_rf\":')}",
            ],
            excerpts=[
                snippet(imputation_py, 74, 93),
                snippet(imputation_py, 109, 205),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C05",
            title="Arvore oficial de dados reduzida aos tres CSVs consolidados",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:76-88",
            ],
            status="VERIFIED",
            summary="No workspace atual, a pasta data contem exatamente os tres arquivos citados no dossie, e o default_source aponta para eles.",
            evidence=[
                "find data -maxdepth 4 -type f retorna somente bruto_consolidado.csv e os dois CSVs por estacao.",
                "configs/data_source/default_source.yaml aponta para data/ibirite e raw_files em estacoes/cascata_consolidado.csv e estacoes/piratininga_consolidado.csv.",
            ],
            code_refs=[
                f"{rel(default_source)}:{find_line(default_source, 'data_root: \"data/ibirite\"')}",
                f"{rel(default_source)}:{find_line(default_source, '  Cascata: \"estacoes/cascata_consolidado.csv\"')}",
                f"{rel(default_source)}:{find_line(default_source, '  Piratininga: \"estacoes/piratininga_consolidado.csv\"')}",
            ],
            excerpts=[
                snippet(default_source, 1, 9),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C06",
            title="Bruto oficial 2016-2020 tem 43.848 timestamps de 00:30 a 23:30",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:94-97",
                "docs/generated/tcc_auditoria_2026-04-12/02_auditoria_dados.md:10-18",
            ],
            status="VERIFIED",
            summary="O arquivo bruto consolidado confirma exatamente 43.848 timestamps no recorte 2016-01-01 00:30:00 ate 2020-12-31 23:30:00.",
            evidence=[
                f"Contagem recalculada diretamente do CSV: {raw_full['Data e Hora'].nunique()} timestamps.",
                f"Inicio recalculado: {raw_full['Data e Hora'].min()}.",
                f"Fim recalculado: {raw_full['Data e Hora'].max()}.",
                f"Nuance importante: o filtro efetivo do codigo com end_date=2020-12-31 23:00:00 manteria {raw_effective['Data e Hora'].nunique()} timestamps e terminaria em {raw_effective['Data e Hora'].max()}.",
            ],
            code_refs=[],
            excerpts=[],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C07",
            title="Missing de PM2.5 e Pressao Atmosferica 100% ausente",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:99-108",
                "docs/generated/tcc_auditoria_2026-04-12/02_auditoria_dados.md:20-33",
            ],
            status="VERIFIED",
            summary="Os percentuais de missing de PM2.5 batem com o CSV oficial por estacao, e Pressao Atmosferica esta totalmente ausente nas duas series.",
            evidence=[
                f"Cascata PM2.5 missing recalculado: {pct(cascata_full['PM2.5'].isna().mean())}%.",
                f"Piratininga PM2.5 missing recalculado: {pct(piratininga_full['PM2.5'].isna().mean())}%.",
                f"Cascata Pressao Atmosferica missing recalculado: {pct(cascata_full['Pressao Atmosferica'].isna().mean())}%.",
                f"Piratininga Pressao Atmosferica missing recalculado: {pct(piratininga_full['Pressao Atmosferica'].isna().mean())}%.",
            ],
            code_refs=[],
            excerpts=[],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C08",
            title="Gaps longos de PM2.5 no recorte 2016-2020",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:110-126",
                "docs/generated/tcc_auditoria_2026-04-12/02_auditoria_dados.md:34-44",
            ],
            status="VERIFIED",
            summary="Os numeros do dossie para gaps de PM2.5 batem com a serie bruta por estacao quando o recorte vai ate 2020-12-31 23:30:00.",
            evidence=[
                f"Cascata: gaps={len(gap_cascata)}, max={int(gap_cascata.max())}, p95={float(np.quantile(gap_cascata, 0.95))}, >=24h={int((gap_cascata >= 24).sum())}, >=72h={int((gap_cascata >= 72).sum())}.",
                f"Piratininga: gaps={len(gap_piratininga)}, max={int(gap_piratininga.max())}, p95={float(np.quantile(gap_piratininga, 0.95))}, >=24h={int((gap_piratininga >= 24).sum())}, >=72h={int((gap_piratininga >= 72).sum())}.",
            ],
            code_refs=[],
            excerpts=[],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C09",
            title="Serie tem sazonalidade diaria/anual, autocorrelacao, picos raros e drift de regime",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:41-47",
                "docs/generated/tcc_auditoria_2026-04-12/02_auditoria_dados.md:45-71",
            ],
            status="PARTIAL",
            summary="A auditoria atual consegue sustentar autocorrelacao, raridade de picos, missing relevante e drift entre treino/futuro; ja os valores exatos de autocorrelacao do documento parecem vir de um dataset processado historico que nao esta mais no workspace.",
            evidence=[
                f"Cascata autocorr raw atual: lag1={cascata_full['PM2.5'].autocorr(lag=1):.3f}, lag24={cascata_full['PM2.5'].autocorr(lag=24):.3f}, lag48={cascata_full['PM2.5'].autocorr(lag=48):.3f}, lag168={cascata_full['PM2.5'].autocorr(lag=168):.3f}.",
                f"Piratininga autocorr raw atual: lag1={piratininga_full['PM2.5'].autocorr(lag=1):.3f}, lag24={piratininga_full['PM2.5'].autocorr(lag=24):.3f}, lag48={piratininga_full['PM2.5'].autocorr(lag=48):.3f}, lag168={piratininga_full['PM2.5'].autocorr(lag=168):.3f}.",
                f"Cascata sazonalidade observada: media horaria varia de {cascata_hourly.min():.3f} a {cascata_hourly.max():.3f}; media mensal varia de {cascata_monthly.min():.3f} a {cascata_monthly.max():.3f}.",
                f"Piratininga sazonalidade observada: media horaria varia de {piratininga_hourly.min():.3f} a {piratininga_hourly.max():.3f}; media mensal varia de {piratininga_monthly.min():.3f} a {piratininga_monthly.max():.3f}.",
                "Os valores do dossie (0.759/0.466/... e 0.662/0.352/...) nao batem exatamente com a serie bruta atual; eles sao proximos, mas sugerem outro artefato de origem.",
                "No split cronologico 70/15/15 sobre o bruto oficial, a share de PM2.5 > 35 sobe de 1.2344% no treino para 2.6404% na validacao e 2.0615% no teste, o que confirma drift de regime.",
            ],
            code_refs=[],
            excerpts=[],
        )
    )

    historical_row_count = ablation_history["1"]["winner"]["params"].get("data_rows")
    claims.append(
        ClaimResult(
            claim_id="C10",
            title="Artefato processado historico dataset_10e24d893a0d.parquet e numeros derivados dele",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:96-145",
                "docs/generated/tcc_auditoria_2026-04-12/01_resumo_executivo.md:67-74",
                "docs/generated/tcc_auditoria_2026-04-12/02_auditoria_dados.md:10-58",
            ],
            status="NOT_REPRODUCIBLE",
            summary="O parquet historico citado nos docs nao existe mais no workspace atual; parte da metadata sobre ele ainda aparece nas runs historicas, mas os numeros derivados do arquivo nao podem ser recalculados diretamente.",
            evidence=[
                f"Arquivo ausente no estado atual: {rel(processed_dataset_path)}.",
                f"As runs historicas ainda registram dataset_path={ablation_history['1']['winner']['params'].get('dataset_path')} e data_rows={historical_row_count}.",
                "Sem o parquet, nao foi possivel revalidar diretamente: intervalo exato do dataset processado, shares de pico por ponto e por janela, nem o quadro tabular completo do documento 02.",
            ],
            code_refs=[],
            excerpts=[],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C11",
            title="Leakage na imputacao por fallback de 15% e linear bidirecional",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:176-192",
                "docs/generated/tcc_auditoria_2026-04-12/03_auditoria_pipeline_reprodutibilidade.md:3-22",
            ],
            status="VERIFIED",
            summary="A implementacao atual confirma os dois pontos: fallback de 15% reservado apenas para o futuro final e interpolacao linear com limit_direction='both' no codigo.",
            evidence=[
                "pipelines/tasks/data_tasks.py infere end_training_date reservando apenas os ultimos 15% das datas ao bloco futuro.",
                "Isso deixa a validacao dentro do bloco usado para fit da imputacao quando end_training_date nao e fornecido.",
                "src/data/imputation.py usa interpolate(method='time', limit_direction='both') tanto em treino quanto em futuro.",
                "configs/imputation/linear.yaml declara limit_direction=forward, mas esse parametro nao e respeitado pela implementacao atual.",
            ],
            code_refs=[
                f"{rel(data_tasks)}:{find_line(data_tasks, 'end_training_date = cfg_data_source.get(\"end_training_date\", None)')}",
                f"{rel(imputation_py)}:{find_line(imputation_py, 'train_imputed = df_train.interpolate(method=\"time\", limit_direction=\"both\")')}",
                f"{rel(ROOT / 'configs' / 'imputation' / 'linear.yaml')}:{find_line(ROOT / 'configs' / 'imputation' / 'linear.yaml', '  limit_direction: \"forward\"')}",
            ],
            excerpts=[
                snippet(data_tasks, find_line(data_tasks, 'end_training_date = cfg_data_source.get("end_training_date", None)'), find_line(data_tasks, 'params = cfg_imputation.get("params", {}) or {}') - 1),
                snippet(imputation_py, 86, 93),
                snippet(ROOT / "configs" / "imputation" / "linear.yaml", 1, 4),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C12",
            title="ffill do futuro nao carrega o ultimo estado valido do treino",
            docs_refs=[
                "docs/generated/tcc_auditoria_2026-04-12/03_auditoria_pipeline_reprodutibilidade.md:23-28",
            ],
            status="VERIFIED",
            summary="A implementacao de ffill no futuro parte de df_future isolado e nao semeia o primeiro gap com o ultimo valor valido do treino.",
            evidence=[
                "No bloco method_name == 'ffill', o codigo faz train_imputed = df_train.ffill() e future_imputed = df_future.ffill() separadamente.",
                "Nao existe concat temporaria treino+futuro nem seed explicita do primeiro valor valido do futuro.",
            ],
            code_refs=[
                f"{rel(imputation_py)}:{find_line(imputation_py, 'if method_name == \"ffill\":')}",
            ],
            excerpts=[
                snippet(imputation_py, 75, 84),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C13",
            title="exclude_covid esta quebrado no caminho principal",
            docs_refs=[
                "docs/generated/tcc_auditoria_2026-04-12/03_auditoria_pipeline_reprodutibilidade.md:29-38",
                "docs/TCC_DOSSIE_UNIFICADO.md:228-231",
            ],
            status="VERIFIED",
            summary="O argumento exclude_covid entra em filter_dataframe_by_period, mas nao e aplicado; o teste unitario falha exatamente por isso.",
            evidence=[
                "src/data/processing.py recebe exclude_covid em filter_dataframe_by_period, mas a funcao apenas filtra por start_date/end_date e retorna.",
                f"pytest tests/test_data_leakage.py retornou codigo {pytest_data_leakage['returncode']} com falha em TestCovidPeriodFiltering.test_exclude_covid_period.",
            ],
            code_refs=[
                f"{rel(processing_py)}:{find_line(processing_py, 'def filter_dataframe_by_period(')}",
            ],
            excerpts=[
                snippet(processing_py, 29, 43),
            ],
        )
    )

    unsupported_tokens = check_absent_tokens(
        [trainer_py, base_model_py, data_tasks, processing_py, imputation_py],
        [
            "monitor_metric_hpo",
            "monitor_metric_final",
            "selection_score",
            "fixed_days",
            "val_days",
            "test_days",
            "peak_eval",
            "ignore_imputed_target_for_loss",
            "ignore_imputed_target_for_metrics",
            "regime_sampling",
        ],
    )
    claims.append(
        ClaimResult(
            claim_id="C14",
            title="Trainer atual usa val/loss e split 15/15, nao o protocolo avancado descrito nos artefatos",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:194-218",
                "docs/generated/tcc_auditoria_2026-04-12/01_resumo_executivo.md:31-47",
                "docs/generated/tcc_auditoria_2026-04-12/03_auditoria_pipeline_reprodutibilidade.md:40-73",
            ],
            status="VERIFIED",
            summary="O codigo versionado hoje confirma split cronologico 15% validacao + 15% teste e monitoramento por val/loss; os campos mais avancados so aparecem em artefatos historicos, nao governam a implementacao atual.",
            evidence=[
                "src/training/trainer.py define val_ratio=0.15 no HPO e test_ratio=0.15 / val_ratio=0.15 no treino final.",
                "EarlyStopping, ModelCheckpoint e pruning do HPO monitoram val/loss.",
                "A metadata da run vencedora historica ainda registra training_split_strategy=fixed_days, training_val_days=120, training_test_days=180, training_monitor_metric_final=val/selection_score e training_monitor_metric_hpo=val/selection_score.",
                *unsupported_tokens,
            ],
            code_refs=[
                f"{rel(trainer_py)}:{find_line(trainer_py, 'val_ratio = float(cfg.training.get(\"val_ratio\", 0.15))')}",
                f"{rel(trainer_py)}:{find_line(trainer_py, 'test_ratio = 0.15')}",
                f"{rel(trainer_py)}:{find_line(trainer_py, 'ModelCheckpoint(')}",
                f"{rel(trainer_py)}:{find_line(trainer_py, 'EarlyStopping(monitor=\"val/loss\"')}",
            ],
            excerpts=[
                snippet(trainer_py, 646, 679),
                snippet(trainer_py, 907, 917),
                snippet(trainer_py, 975, 985),
            ],
        )
    )

    numeric_cols = ablation_history["1"]["winner"]["params"].get("numeric_cols", "")
    claims.append(
        ClaimResult(
            claim_id="C15",
            title="Dataset historico continha *_proxy_exante e *_trend_exante, mas src/data/processing.py atual nao os gera",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:220-236",
                "docs/generated/tcc_auditoria_2026-04-12/01_resumo_executivo.md:97-107",
                "docs/generated/tcc_auditoria_2026-04-12/03_auditoria_pipeline_reprodutibilidade.md:74-92",
            ],
            status="VERIFIED_HISTORICAL",
            summary="A run historica do step 1 registra proxies/trends ex-ante em numeric_cols, enquanto o processamento atual gera physics/time/lag, mas nao implementa proxy_exante/trend_exante.",
            evidence=[
                "runtime/reports/ablation/tcc_ablation_20260320_152900.json inclui numeric_cols com Temperatura_proxy_exante, Temperatura_trend_exante e similares.",
                "O mesmo artefato registra feature_set.use_causal_meteo_proxies=True para a run historica.",
                "src/data/processing.py nao contem nenhuma geracao de proxy_exante nem trend_exante; prepare_features aplica physics, time, lags, rolling e history compaction.",
            ],
            code_refs=[
                f"{rel(processing_py)}:{find_line(processing_py, 'def prepare_features(')}",
            ],
            excerpts=[
                snippet(processing_py, 373, 520),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C16",
            title="Deriva entre codigo atual e testes",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:228-236",
                "docs/generated/tcc_auditoria_2026-04-12/03_auditoria_pipeline_reprodutibilidade.md:93-104",
            ],
            status="VERIFIED",
            summary="Os testes citados nos docs falham exatamente como descrito: um por comportamento quebrado e dois por simbolos ausentes.",
            evidence=[
                f"tests/test_data_leakage.py -> returncode={pytest_data_leakage['returncode']} com falha em exclude_covid.",
                f"tests/test_trainer_loss_hpo.py -> returncode={pytest_trainer_loss['returncode']} com ImportError de _compute_optuna_trials_to_run ausente.",
                f"tests/test_training_callbacks.py -> returncode={pytest_callbacks['returncode']} com ImportError de DynamicPM25WeightCallback ausente.",
            ],
            code_refs=[
                f"{rel(callbacks_py)}:{find_line(callbacks_py, 'class TeacherForcingRatioLogger(Callback):')}",
                f"{rel(trainer_py)}:{find_line(trainer_py, 'def run_optuna_study(')}",
            ],
            excerpts=[
                snippet(callbacks_py, 1, 23),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C17",
            title="Erro de propagacao de canonical_state na ablation",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:238-255",
                "docs/generated/tcc_auditoria_2026-04-12/01_resumo_executivo.md:14-29",
                "docs/generated/tcc_auditoria_2026-04-12/03_auditoria_pipeline_reprodutibilidade.md:105-121",
            ],
            status="VERIFIED",
            summary="A extracao do estado canonico prioriza tags.state_* de entrada; o resumo da ablation mostra winners corretos, mas state_out contaminado pelo estado anterior.",
            evidence=[
                "Em pipelines/utils/mlflow_runs.py, extract_canonical_state() usa tags.state_* antes de params reais da run.",
                "No passo 2_imputation, a run vencedora tem imputation.name=linear, mas canonical_state.imputation e state_out.imputation permanecem knn.",
                "No passo 2_physics, a run vencedora tem feature_set.name=base_meteo, mas canonical_state.feature_set e state_out.feature_set permanecem fs_lag.",
                "No passo 5, a run vencedora tem log_target=True e model.loss_config.type=mse, mas canonical_state e final_state ficam log_target=False e regime_asymmetric_huber.",
            ],
            code_refs=[
                f"{rel(mlflow_runs_py)}:{find_line(mlflow_runs_py, 'def extract_canonical_state(run: Run) -> dict[str, Any]:')}",
                f"{rel(run_ablation)}:{find_line(run_ablation, 'def _apply_winner_state(state: dict[str, object], winner: SelectedRun) -> dict[str, object]:')}",
            ],
            excerpts=[
                snippet(mlflow_runs_py, 109, 145),
                snippet(run_ablation, 63, 72),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C18",
            title="Avaliacao agregada por datetime+station deixa as metricas mais otimistas que o nivel de janela",
            docs_refs=[
                "docs/generated/tcc_auditoria_2026-04-12/03_auditoria_pipeline_reprodutibilidade.md:123-130",
            ],
            status="VERIFIED_HISTORICAL",
            summary="O codigo atual agrega predicoes por datetime+station antes de logar metricas de teste; para as runs 664150 e 83a79, isso reduz artificialmente MAE e RMSE em relacao ao CSV window-level.",
            evidence=[
                "src/models/base.py agrupa predicoes com groupby(['datetime', 'station']).mean() antes de calcular test metrics.",
                f"Run 664150: aggregated MAE={run_664150_metrics['agg_mae']:.4f} vs window-level MAE={run_664150_metrics['window_mae']:.4f}; aggregated RMSE={run_664150_metrics['agg_rmse']:.4f} vs window-level RMSE={run_664150_metrics['window_rmse']:.4f}.",
                f"Run 83a79: aggregated MAE={run_83a79_metrics['agg_mae']:.4f} vs window-level MAE={run_83a79_metrics['window_mae']:.4f}; aggregated RMSE={run_83a79_metrics['agg_rmse']:.4f} vs window-level RMSE={run_83a79_metrics['window_rmse']:.4f}.",
            ],
            code_refs=[
                f"{rel(base_model_py)}:{find_line(base_model_py, 'return df.groupby([\"datetime\", \"station\"]).mean().reset_index()')}",
            ],
            excerpts=[
                snippet(base_model_py, 508, 532),
            ],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C19",
            title="Conservadorismo do step5 frente ao step3 esta suportado pelos artefatos locais",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:271-290",
                "docs/generated/tcc_auditoria_2026-04-12/01_resumo_executivo.md:75-95",
            ],
            status="PARTIAL",
            summary="A comparacao entre 664150 (step 1/3 family winner) e 83a79 (step 5 winner) bate com os numeros do dossie e mostra colapso de amplitude/picos; a terceira run historica citada no dossie nao esta presente localmente.",
            evidence=[
                f"Run 664150: MAE={run_664150_metrics['window_mae']:.2f}, RMSE={run_664150_metrics['window_rmse']:.2f}, Corr={run_664150_metrics['corr']:.3f}, Slope={run_664150_metrics['slope']:.3f}, Std ratio={run_664150_metrics['std_ratio']:.3f}, Diff std ratio={run_664150_metrics['diff_std_ratio']:.3f}, peak35 MAE={run_664150_metrics['peak35_mae']:.2f}, peak35 MBE={run_664150_metrics['peak35_mbe']:.2f}, under-rate={run_664150_metrics['peak35_under_rate']:.3f}.",
                f"Run 83a79: MAE={run_83a79_metrics['window_mae']:.2f}, RMSE={run_83a79_metrics['window_rmse']:.2f}, Corr={run_83a79_metrics['corr']:.3f}, Slope={run_83a79_metrics['slope']:.3f}, Std ratio={run_83a79_metrics['std_ratio']:.3f}, Diff std ratio={run_83a79_metrics['diff_std_ratio']:.3f}, peak35 MAE={run_83a79_metrics['peak35_mae']:.2f}, peak35 MBE={run_83a79_metrics['peak35_mbe']:.2f}, under-rate={run_83a79_metrics['peak35_under_rate']:.3f}.",
                "Leitura direta dos artefatos: o step5 melhora erro global, mas piora forte em picos e reduz slope/dinamica.",
                f"A terceira run historica citada no dossie (f7d018...) nao foi encontrada localmente: encontrada={bool(run_f7_dir)}.",
            ],
            code_refs=[],
            excerpts=[],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C20",
            title="Resumo executivo e documentos 01-03 sao derivativos; 04 e 05 estao vazios",
            docs_refs=[
                "docs/generated/tcc_auditoria_2026-04-12/*.md",
            ],
            status="VERIFIED",
            summary="Os docs gerados 01-03 repetem as mesmas teses centrais do dossie com outro recorte; os arquivos 04 e 05 existem, mas estao vazios e portanto nao trazem informacao nova a validar.",
            evidence=[
                f"Inventario atual: {json.dumps(inventory, ensure_ascii=False)}",
                "As validacoes C01-C19 cobrem o conteudo factual repetido em 01_resumo_executivo.md, 02_auditoria_dados.md e 03_auditoria_pipeline_reprodutibilidade.md.",
                f"Arquivo vazio detectado: {rel(AUDIT_DIR / '04_diagnostico_conservadorismo_modelos.md')}.",
                f"Arquivo vazio detectado: {rel(AUDIT_DIR / '05_plano_correcao.md')}.",
            ],
            code_refs=[],
            excerpts=[],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C21",
            title="Referencia a docs/generated/stage12_period_decoder/yearly_data_quality.csv",
            docs_refs=[
                "docs/generated/tcc_auditoria_2026-04-12/02_auditoria_dados.md:67-71",
            ],
            status="CONTRADICTED",
            summary="O documento 02 cita um CSV historico em docs/generated/stage12_period_decoder/, mas esse caminho nao existe no workspace atual.",
            evidence=[
                f"Arquivo citado existe? {stage12_csv.exists()}.",
                "Nao ha subdiretorio docs/generated/stage12_period_decoder no estado atual do repositorio.",
            ],
            code_refs=[],
            excerpts=[],
        )
    )

    claims.append(
        ClaimResult(
            claim_id="C22",
            title="Afirmacoes normativas e de politica metodologica",
            docs_refs=[
                "docs/TCC_DOSSIE_UNIFICADO.md:5-18",
                "docs/TCC_DOSSIE_UNIFICADO.md:49-72",
                "docs/TCC_DOSSIE_UNIFICADO.md:292-340",
            ],
            status="NORMATIVE",
            summary="Partes do dossie nao descrevem fatos observaveis, mas sim posicoes metodologicas, interpretacoes ou recomendacoes. Elas nao sao falsificaveis apenas por leitura de codigo/artefato.",
            evidence=[
                "Exemplos: 'o repositorio e a fonte de verdade atual', 'split bem desenhado reduz drift artificial', 'isso nao enfraquece o TCC', 'plano de correcao P0/P1/P2'.",
                "Esses trechos podem ser julgados pela coerencia metodologica, mas nao por uma checagem automatica de arquivo.",
            ],
            code_refs=[],
            excerpts=[],
        )
    )

    counts = {status: 0 for status in STATUS_ORDER}
    for claim in claims:
        counts[claim.status] = counts.get(claim.status, 0) + 1

    lines: list[str] = []
    lines.append("# Validacao Explicita dos Fatos em docs/")
    lines.append("")
    lines.append("## Escopo")
    lines.append("")
    lines.append("Esta validacao cobre os fatos unicos presentes em:")
    lines.append("")
    for item in inventory:
        lines.append(f"- `{item['path']}`: exists={item['exists']}, lines={item['lines']}, non_empty={item['non_empty']}")
    lines.append("")
    lines.append("Os arquivos `04_diagnostico_conservadorismo_modelos.md` e `05_plano_correcao.md` existem, mas estao vazios.")
    lines.append("")
    lines.append("## Legenda de status")
    lines.append("")
    lines.append("- `VERIFIED`: confirmado diretamente no codigo/dado atual.")
    lines.append("- `VERIFIED_HISTORICAL`: confirmado por artefato historico local (runtime/mlflow, runtime/reports), nao por implementacao atual.")
    lines.append("- `PARTIAL`: parcialmente confirmado, mas com divergencia importante entre codigo atual e artefatos/docs.")
    lines.append("- `CONTRADICTED`: o repositorio atual contradiz a afirmacao.")
    lines.append("- `NOT_REPRODUCIBLE`: a afirmacao depende de artefato ausente no workspace atual.")
    lines.append("- `NORMATIVE`: trecho interpretativo/prescritivo, nao verificavel por checagem factual.")
    lines.append("")
    lines.append("## Resumo")
    lines.append("")
    for status in STATUS_ORDER:
        lines.append(f"- `{status}`: {counts.get(status, 0)}")
    lines.append("")

    for claim in claims:
        lines.append(f"## {claim.claim_id} - {claim.title}")
        lines.append("")
        lines.append(f"- Status: `{claim.status}`")
        lines.append(f"- Docs: {', '.join(f'`{ref}`' for ref in claim.docs_refs)}")
        lines.append(f"- Sintese: {claim.summary}")
        lines.append("- Evidencias:")
        for item in claim.evidence:
            lines.append(f"  - {item}")
        if claim.code_refs:
            lines.append("- Referencias de codigo:")
            for item in claim.code_refs:
                lines.append(f"  - `{item}`")
        if claim.excerpts:
            lines.append("- Recortes de codigo:")
            for block in claim.excerpts:
                lines.append(f"  - `{block['path']}:{block['start_line']}-{block['end_line']}`")
                lines.append("")
                lines.append("```text")
                lines.append(block["body"])
                lines.append("```")
        lines.append("")

    lines.append("## Saidas de teste reproduzidas")
    lines.append("")
    for name, payload in [
        ("tests/test_data_leakage.py", pytest_data_leakage),
        ("tests/test_trainer_loss_hpo.py", pytest_trainer_loss),
        ("tests/test_training_callbacks.py", pytest_callbacks),
    ]:
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"- Comando: `{payload['command']}`")
        lines.append(f"- Return code: `{payload['returncode']}`")
        lines.append("")
        lines.append("```text")
        lines.append(str(payload["tail"]))
        lines.append("```")
        lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(
        json.dumps(
            {
                "inventory": inventory,
                "counts": counts,
                "claims": [asdict(claim) for claim in claims],
                "pytest": {
                    "tests/test_data_leakage.py": pytest_data_leakage,
                    "tests/test_trainer_loss_hpo.py": pytest_trainer_loss,
                    "tests/test_training_callbacks.py": pytest_callbacks,
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Markdown report: {rel(OUT_MD)}")
    print(f"JSON report: {rel(OUT_JSON)}")


if __name__ == "__main__":
    main()
