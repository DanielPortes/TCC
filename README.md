# TCC — Previsão horária de PM2,5 (estação Sapo, Conceição do Mato Dentro)

Estudo experimental comparativo de modelos (LSTM direta e recursiva, Seq2Seq com e sem atenção,
XGBoost por horizonte) para prever 24 h de PM2,5 a partir de 48 h de histórico, com dados da FEAM/MG.

## Mapa do repositório

| Pasta | Conteúdo |
| --- | --- |
| `src/data/` | Construção do dataset (`thesis_dataset.py`), imputação causal, janelas |
| `src/models/` | LSTM direta/recursiva, Seq2Seq (básico e com atenção, versão enxuta), linha de base sazonal |
| `src/training/` | Treino final e HPO walk-forward (Optuna) |
| `src/evaluation/` | Métricas (WAPE, sMAPE, cauda) e inferência estatística (bootstrap em blocos, Diebold-Mariano, eventos) |
| `configs/thesis_protocol.yaml` | **Protocolo único de treino** (igual para todos os modelos) |
| `scripts/thesis/` | Orquestração do protocolo, baselines, análise, contraprova de atenção |
| (removido) | Campanhas exploratórias antigas: recuperáveis pela tag `legacy-exploratory-campaigns` |
| `docs/PROTOCOLO_EXPERIMENTAL.md` | Descrição do protocolo, do que é igual e do que muda |
| `tests/` | Vazamento, imputação, protocolo, alinhamento de janelas, paridade de entradas, métricas/estatística, comparação com implementações de referência e saídas de referência (golden) do Seq2Seq |

## Reprodução resumida

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q                                            # deve passar integralmente
python -m scripts.thesis.run_protocol plan                     # plano e validação
python -m scripts.thesis.run_protocol all --group primary      # dataset + HPO + treino final
python -m scripts.thesis.run_protocol baselines                # ingênuos e Ridge
python -m scripts.thesis.analyze                               # tabelas, testes e LaTeX
```

Os dados brutos (`data/OUTRAS_USINAS/*.csv`) não são versionados. Detalhes, comandos completos
e limitações: `docs/PROTOCOLO_EXPERIMENTAL.md`.
