# Scripts

- `thesis/`: **protocolo experimental oficial** (orquestração, baselines, análise estatística, contraprova de
  atenção). Ver `docs/PROTOCOLO_EXPERIMENTAL.md`.
- Campanhas exploratórias antigas foram removidas; ficam na tag Git `legacy-exploratory-campaigns` (não usar como fonte de resultados).
- `analysis/`: apenas EDA ainda usada no texto (`eda_outras_usinas/`, `current_split_eda.py`,
  `analyze_sapo_input_window.py`).
- `ablation/`: orquestrador sequencial antigo (mantido por compatibilidade de testes e Makefile).
- `data/`: utilitários de organização/inspeção de dados.
- `utils/`: manutenção e suporte.

Na raiz de `scripts/` permanecem `run_quick_experiment.py`, `run_config_flow.py`,
`run_locked_scope_baseline.py`, `train_seq2seq_attention_full.py` e `run_smoke_test.sh`.
