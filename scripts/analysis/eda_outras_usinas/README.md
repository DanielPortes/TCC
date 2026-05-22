# EDA de OUTRAS_USINAS

Suites de analise exploratoria para os CSVs em `data/OUTRAS_USINAS`.
Por padrao, a suite processa somente arquivos com valores validos de `PM2.5`,
limpa artefatos antigos dessa EDA e grava CSVs + um dashboard Plotly em
`docs/generated/eda_outras_usinas/`.

## Scripts

- `auditar_cobertura_temporal_e_lacunas.py`: periodo disponivel, cobertura por variavel e lacunas longas de PM2.5.
- `descrever_distribuicao_poluentes.py`: estatisticas descritivas e histogramas de PM2.5/PM10.
- `analisar_padroes_temporais_pm25.py`: perfis horario, semanal e mensal de PM2.5.
- `rastrear_correlacoes_pm25.py`: correlacoes de PM2.5 com as demais variaveis numericas disponiveis.
- `gerar_dashboard_metricas_pm25.py`: ranking por previsibilidade no dataset completo, picos, equilibrio das secoes temporais e contexto multivariavel, com dashboard Plotly.
- `run_all.py`: executa todos os scripts acima para todos os arquivos de `data/OUTRAS_USINAS`.

## Execucao

```bash
.venv/bin/python scripts/analysis/eda_outras_usinas/run_all.py
```

Os PNGs por estacao ficam desativados para evitar dezenas de graficos soltos.
Se precisar regenerar esses arquivos estaticos:

```bash
.venv/bin/python scripts/analysis/eda_outras_usinas/run_all.py --make-static-plots
```

Para testar em poucos arquivos:

```bash
.venv/bin/python scripts/analysis/eda_outras_usinas/run_all.py --max-stations 3
```

## Artefatos

- `docs/generated/eda_outras_usinas/EDA_OUTRAS_USINAS_SUMMARY.md`
- `docs/generated/eda_outras_usinas/execucao_manifesto.csv`
- `docs/generated/eda_outras_usinas/cobertura_temporal_e_lacunas/`
- `docs/generated/eda_outras_usinas/distribuicao_poluentes/`
- `docs/generated/eda_outras_usinas/padroes_temporais_pm25/`
- `docs/generated/eda_outras_usinas/correlacoes_pm25/`
- `docs/generated/eda_outras_usinas/metricas/usina_pm25_resumo_ranking.csv`
- `docs/generated/eda_outras_usinas/metricas/usina_pm25_metricas_gerais.csv`
- `docs/generated/eda_outras_usinas/metricas/usina_pm25_metricas_por_split.csv`
- `docs/generated/eda_outras_usinas/metricas/usina_pm25_equilibrio_splits.csv`
- `docs/generated/eda_outras_usinas/metricas/usina_contexto_variaveis.csv`
- `docs/generated/eda_outras_usinas/metricas/usina_contexto_variaveis_detalhado.csv`
- `docs/generated/eda_outras_usinas/metricas/usina_pm25_top_picos.csv`
- `docs/generated/eda_outras_usinas/metricas/usina_pm25_continuidade_dataset.csv`
- `docs/generated/eda_outras_usinas/dashboard/eda_pm25_outras_usinas.html`

O ranking composto combina cobertura, continuidade, variabilidade, pressao de
picos, erro de persistencia, sinal temporal e equilibrio entre secoes temporais
do proprio dataset. Tambem sao gerados scores auxiliares PM2.5+PM10 e
multivariavel, com pesos limitados por cobertura pareada e correlacao com
PM2.5. O ranking usa todo o periodo disponivel de cada arquivo consolidado; os
splits `train`, `val` e `test` nos CSVs representam blocos temporais relativos
60/20/20 dentro de cada dataset. As colunas brutas permanecem nos CSVs para
inspecao textual.
O dashboard tambem inclui uma linha temporal de continuidade por usina,
destacando apenas lacunas relevantes por padrao de 7 dias ou mais.
