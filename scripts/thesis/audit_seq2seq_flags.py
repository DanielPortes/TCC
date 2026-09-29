"""Auditoria de opcoes do Seq2Seq com atencao: quais estao ativas no protocolo?

Compara, para cada caso do protocolo que usa ``seq2seq_attention``, o valor efetivo de cada
opcao de ``configs/model/seq2seq_attention.yaml`` com o valor padrao e lista:

* opcoes definidas (nao padrao) em pelo menos um caso: as pecas realmente exercitadas;
* opcoes sempre no valor padrao: candidatas a codigo nao exercitado (o padrao pode ser um
  valor ativo, por exemplo ``use_input_attention_encoder``; a decisao de remover exige ler o codigo).

Uso: ``python -m scripts.thesis.audit_seq2seq_flags [--out docs/AUDITORIA_SEQ2SEQ.md]``
"""
from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from scripts.thesis import protocol as P

DEFAULTS_PATH = P.CONFIGS_DIR / "model" / "seq2seq_attention.yaml"
IGNORED = {"name", "compile_model", "compile_mode", "scheduled_sampling_params"}


def _flat(node, prefix=""):
    out = {}
    for key, value in node.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flat(value, name + "."))
        else:
            out[name] = value if not isinstance(value, list) else tuple(value)
    return out


def audit() -> tuple[dict[str, dict[str, object]], list[str], list[str]]:
    defaults = _flat(OmegaConf.to_container(OmegaConf.load(DEFAULTS_PATH), resolve=True))
    per_case: dict[str, dict[str, object]] = {}
    for case in P.CASES.values():
        if case.family != "dl" or not case.arch.startswith("seq2seq_attention"):
            continue
        cfg = P.compose_cfg(case, phase="final")
        effective = _flat(OmegaConf.to_container(cfg.model, resolve=True))
        per_case[case.name] = {
            key: value for key, value in effective.items()
            if key not in IGNORED and key in defaults and value != defaults[key]
        }
    touched = sorted({key for changes in per_case.values() for key in changes})
    untouched = sorted(key for key in defaults if key not in touched and key.split(".")[0] not in IGNORED)
    return per_case, touched, untouched


def render() -> str:
    per_case, touched, untouched = audit()
    lines = ["# Auditoria das opcoes do Seq2Seq com atencao", "",
             "Gerado por `python -m scripts.thesis.audit_seq2seq_flags`. Valores comparados com "
             "`configs/model/seq2seq_attention.yaml`.", "",
             "## Opcoes alteradas em pelo menos um caso do protocolo", ""]
    if touched:
        header = "| opcao | " + " | ".join(per_case) + " |"
        lines += [header, "|" + "---|" * (len(per_case) + 1)]
        for key in touched:
            row = [str(per_case[c].get(key, "padrao")) for c in per_case]
            lines.append(f"| `{key}` | " + " | ".join(row) + " |")
    lines += ["", "## Opcoes sempre no valor padrao (nao exercitadas alem do padrao)", "",
              ", ".join(f"`{key}`" for key in untouched), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    text = render()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
