#!/usr/bin/env python3
"""
Gera pacote final de evidencias para escrita/defesa do TCC.

Saida padrao:
  docs/generated/tcc_evidence_package/
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_FILES = [
    "docs/generated/stage1_escopo_modelos_tcc.md",
    "docs/generated/stage3_pipeline_execucao_avaliacao.md",
    "docs/generated/stage4_data_leakage_auditoria.md",
    "docs/generated/stage6_eda_modelos_baseline_comparabilidade.md",
    "docs/generated/stage7_checklist_correcao_pre_implementacao.md",
    "docs/generated/stage8_otimizacao_split_temporal.md",
    "docs/generated/politica_exogenas_futuras_tcc.md",
]

REQUIRED_DIRS = [
    "docs/generated/stage2_eda",
]

OPTIONAL_PATHS = [
    "analysis/outputs",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(src: Path, dst_root: Path, repo_root: Path) -> tuple[str, str, int]:
    rel = src.relative_to(repo_root)
    dst = dst_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return (str(rel), sha256_file(dst), dst.stat().st_size)


def copy_tree(src: Path, dst_root: Path, repo_root: Path) -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    rel_dir = src.relative_to(repo_root)
    for file_path in sorted(src.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(repo_root)
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file_path, dst)
        rows.append((str(rel), sha256_file(dst), dst.stat().st_size))
    if not rows:
        (dst_root / rel_dir).mkdir(parents=True, exist_ok=True)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TCC evidence package.")
    parser.add_argument(
        "--output-dir",
        default="docs/generated/tcc_evidence_package",
        help="Diretorio de saida do pacote final.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[3]
    output_dir = (repo_root / args.output_dir).resolve()

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[tuple[str, str, int]] = []

    missing_required: list[str] = []
    for rel in REQUIRED_FILES:
        src = repo_root / rel
        if not src.exists():
            missing_required.append(rel)
            continue
        manifest_rows.append(copy_file(src, output_dir, repo_root))

    for rel in REQUIRED_DIRS:
        src = repo_root / rel
        if not src.exists():
            missing_required.append(rel)
            continue
        manifest_rows.extend(copy_tree(src, output_dir, repo_root))

    optional_included: list[str] = []
    for rel in OPTIONAL_PATHS:
        src = repo_root / rel
        if src.exists():
            optional_included.append(rel)
            if src.is_file():
                manifest_rows.append(copy_file(src, output_dir, repo_root))
            else:
                manifest_rows.extend(copy_tree(src, output_dir, repo_root))

    manifest_path = output_dir / "MANIFEST.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["relative_path", "sha256", "size_bytes"])
        writer.writerows(sorted(manifest_rows, key=lambda r: r[0]))

    summary_path = output_dir / "README.md"
    generated_at = datetime.now(timezone.utc).isoformat()
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("# Pacote Final de Evidencias (TCC)\n\n")
        handle.write("Este diretorio consolida arquivos usados na escrita e defesa.\n\n")
        handle.write("## Conteudo\n")
        handle.write(f"- Arquivos copiados: `{len(manifest_rows)}`\n")
        handle.write(f"- Gerado em (UTC): `{generated_at}`\n")
        handle.write(f"- Manifest: `MANIFEST.csv`\n")
        if optional_included:
            handle.write("- Caminhos opcionais incluidos:\n")
            for rel in optional_included:
                handle.write(f"  - `{rel}`\n")
        if missing_required:
            handle.write("- Caminhos obrigatorios ausentes:\n")
            for rel in missing_required:
                handle.write(f"  - `{rel}`\n")
            handle.write("\n")
            handle.write("## Observacao\n")
            handle.write("Alguns arquivos obrigatorios nao existiam no momento da geracao.\n")
        else:
            handle.write("\nTodos os caminhos obrigatorios foram incluidos.\n")

    print(f"[ok] pacote criado em: {output_dir}")
    print(f"[ok] manifest: {manifest_path}")
    if missing_required:
        print("[warn] caminhos obrigatorios ausentes:")
        for rel in missing_required:
            print(f"  - {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
