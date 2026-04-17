import re
from pathlib import Path

def generate_toc():
    repo_root = Path(__file__).resolve().parents[2]
    preferred = repo_root / "docs" / "generated" / "RELATORIO_DISPONIBILIDADE.md"
    legacy = repo_root / "data" / "new_data" / "RELATORIO_DISPONIBILIDADE.md"
    file_path = preferred if preferred.exists() else legacy

    with open(file_path, 'r') as f:
        lines = f.readlines()

    toc = "\n## ⚡ Acesso Rápido (Sumário)\n\n"
    toc += "- [🏆 Análise Especial: Cluster Congonhas (Candidato GNN)](#-análise-especial-cluster-congonhas-candidato-gnn)\n"
    toc += "- [📊 Análise Profissional de Deep Learning e GNN (Todos os Clusters)](#-análise-profissional-de-deep-learning-e-gnn-todos-os-clusters)\n"
    toc += "  - *Estações Detalhadas (Auditoria):*\n"

    for line in lines:
        match = re.search(r'^## 🏭 Estação: (.*)', line)
        if match:
            name = match.group(1).strip()
            # Simple anchor logic for GitHub: lowercase, remove non-alphanumeric (except hyphens/underscores), replace space with hyphen
            safe_anchor = name.lower().replace(' ', '-').replace('.', '')
            toc += f"    - [{name}](#-estação-{safe_anchor})\n"

    toc += "\n---\n"

    new_lines = []
    inserted = False
    for line in lines:
        new_lines.append(line)
        if not inserted and line.strip().startswith('Este documento detalha'):
            new_lines.append(toc)
            inserted = True

    with open(file_path, 'w') as f:
        f.writelines(new_lines)

if __name__ == "__main__":
    generate_toc()
