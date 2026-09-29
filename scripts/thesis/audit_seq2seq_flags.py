"""Auditoria de opcoes do Seq2Seq com atencao: quais estao ativas no protocolo?

Compara, para cada caso do protocolo que usa ``seq2seq_attention``, o valor efetivo de cada
opcao de ``configs/model/seq2seq_attention.yaml`` com o valor padrao e lista:

* opcoes definidas (nao padrao) em pelo menos um caso: as pecas realmente exercitadas;
* opcoes sempre no valor padrao: NAO sao "desligadas" por isso (o padrao pode ser um valor ativo, por
  exemplo ``use_wide_connection=true``); a tabela de configuracao efetiva mostra o valor de cada uma;
* opcoes removidas do codigo (``REMOVED_OPTIONS``): configura-las levanta erro.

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


def effective_configuration() -> dict[str, dict[str, object]]:
    """Valor efetivo de cada opcao do yaml por caso (so os casos com pelo menos uma diferenca sao repetidos)."""
    defaults = _flat(OmegaConf.to_container(OmegaConf.load(DEFAULTS_PATH), resolve=True))
    out: dict[str, dict[str, object]] = {}
    for case in P.CASES.values():
        if case.family != "dl" or not case.arch.startswith("seq2seq_attention"):
            continue
        cfg = P.compose_cfg(case, phase="final")
        flat = _flat(OmegaConf.to_container(cfg.model, resolve=True))
        out[case.name] = {k: v for k, v in flat.items()
                          if k in defaults and k not in IGNORED and not k.startswith(("decoder_exog_allowlist", "loss_config", "aux_event"))
                          and not k.startswith(("known_future", "decoder_exog_mode", "return_full", "full_target"))}
    return out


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
    effective = effective_configuration()
    lines += ["", "## Configuracao efetiva (valor usado em cada caso)", "",
              "Inclui as opcoes que ficam no valor padrao do yaml, algumas delas ATIVAS "
              "(por exemplo `use_wide_connection`).", ""]
    names = list(effective)
    lines += ["| opcao | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    for key in sorted({k for values in effective.values() for k in values}):
        lines.append(f"| `{key}` | " + " | ".join(str(effective[c].get(key, "-")) for c in names) + " |")
    from src.models.seq2seq_attention import REMOVED_OPTIONS

    lines += ["", "## Opcoes removidas do codigo (erro se configuradas)", "",
              ", ".join(f"`{key}`" for key in sorted(REMOVED_OPTIONS)) + ", `multi_target_aux.enabled`",
              "", "Codigo antigo na tag Git `legacy-exploratory-campaigns`.", ""]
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
