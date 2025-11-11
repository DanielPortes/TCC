# CLAUDE.md — TCC PM2.5 (Pipeline DL + MLOps)

## Contexto do Projeto
- Previsão de PM2.5 com LSTM/Seq2Seq(+Atenção) em PyTorch Lightning; orquestração com Prefect; rastreamento com MLflow; tuning com Optuna.
- Estrutura principal:
  - `configs/` (Hydra: modelos, features, imputação, períodos, janelas)
  - `pipelines/flows/` (ex.: `main_experiment.py`, `model_training.py`)
  - `pipelines/tasks/` (pré-processamento, treino, análise)
  - `src/` (datasets, processamento, modelos, treino)
  - `tests/` (unit tests, validação de data leakage)
  - `Makefile` (atalhos: setup, mlflow-up, run-experiment, quick-runs)
- Ambiente: WSL (Ubuntu), GPU local RTX 3070, Python 3.9+, CUDA 12.x, 24GB DDR4, R5 5700x

## ⚠️ CORREÇÕES APLICADAS (2025-01-11)
**CRÍTICO**: Correção de data leakage em métodos de imputação. Ver `CHANGELOG_FIXES.md` para detalhes completos.
- ✅ Métodos de imputação seguros: `linear`, `ffill`, `median`, `mean`
- ⚠️ Métodos descartados: `knn`, `rf`, `iterative` (causam data leakage)
- ✅ Optuna: n_trials aumentado de 7→30
- ✅ Novas métricas: MBE (viés) e métricas por estação
- ✅ Ablation COVID: períodos com/sem COVID
- ✅ Testes automatizados: `tests/test_data_leakage.py`

## Regras e Restrições
1) Não edite dados brutos. Automatize transformações via tarefas Prefect.
2) Qualquer criação/alteração de experimento deve versionar configs em `configs/*` e logar no MLflow.
3) Respeite reproducibilidade (semente em `configs/base_config.yaml`).
4) Priorize PRs pequenos com testes e relatório curto (artefato Markdown com resultados).

## Tarefas Frequentes
- Rodar experimentos:
  - **Seco**: `make dry-run`
  - **Campanha**: `make run-experiment`
  - **Modelo rápido**: `make quick-run-lstm-direct` / `make quick-run-seq2seq-attention`

- Analisar resultados:
  - Abrir MLflow em `http://127.0.0.1:5000` e comparar runs
  - Gerar relatório com `analysis/compare_runs.py` se necessário

## Diretrizes para o Agente
- Use “Explorar → Planejar → Executar → Commit”:
  - Explorar: localizar arquivos relevantes e impactos.
  - Planejar: listar alterações, APIs afetadas e testes.
  - Executar: aplicar edições multi-arquivo + diffs claros.
  - Commit: mensagem padrão `feat|fix(scope): resumo curto` + apontar artefatos/logs.

- Segurança:
  - Solicite permissão antes de executar comandos destrutivos.
  - Nunca apagar arquivos sem backup ou confirmação.

## Pontos de entrada
- Dados e features: `src/data/processing.py`, `src/data/datasets.py`
- Modelos: `src/models/*`
- Treino/callbacks: `src/training/*`
- Flows: `pipelines/flows/*`
- Configs: `configs/*`
