# EDA do Split Atual

## Configuracao
- Periodo: `2016-01-01 00:00:00` ate `2020-12-31 23:00:00`
- Split: train `2016-01-01 00:30:00` -> `2018-12-31 23:30:00`, val `2019-01-01 00:30:00` -> `2019-12-31 23:30:00`, test `2020-01-01 00:30:00` -> `2020-12-31 22:30:00`
- Imputacao para features: `linear` fitada ate `2018-12-31 23:30:00`
- Janela do modelo: `48 -> 24` horas

## Ciclo completo
- train: 26304 timestamps, 12 meses completos: sim.
- val: 8760 timestamps, 12 meses completos: sim.
- test: 8783 timestamps, 12 meses completos: sim.

## Principais achados
- Maior lacuna bruta de PM2.5: 163h em Piratininga (train), de `2016-12-13 23:30:00` a `2016-12-20 17:30:00`.
- Maior prevalencia de eventos PM2.5 >= 35: 3.07% em Cascata (val).
- Maior drift de distribuicao vs treino por KS: Piratininga (test), KS=0.133, delta p95=2.00.
- Pior cobertura de alvo observado nas janelas: Cascata (train), media=80.1%.
- Autocorrelacao de 24h no treino: Cascata=0.457, Piratininga=0.337.
- Melhor correlacao causal entre estacoes: Piratininga -> Cascata com lag 1h, corr=0.468.
- Baseline de persistencia em validacao fica entre MAE=3.65 (Cascata, h=1) e MAE=6.57 (Piratininga, h=12).
- Fourier isolado sugere ordem parcimoniosa dentro de 2% do melhor: Cascata: ordem 1, Piratininga: ordem 1.

## Implicacoes para treinamento
- Mantenha `calendar_year` para a avaliacao final, mas faca HPO com folds que tambem respeitem blocos anuais ou avalie explicitamente a estabilidade por ano; walk-forward fracionado dentro de 2016-2019 ainda pode misturar ciclos incompletos.
- Como `ignore_imputed_target_for_loss/metrics` esta ativo, a cobertura observada por janela deve entrar no relatorio e na interpretacao das metricas, principalmente quando houver lacunas longas em validacao/teste.
- Use as tabelas de baselines ingenuos como piso obrigatorio por horizonte; modelo neural que nao ganha de `last_available_at_issue` ou `same_hour_previous_day` no mesmo horizonte precisa ser revisado.
- Correlacoes causais de meteorologia e entre estacoes devem virar features com lag/proxy. Evite usar variaveis do mesmo timestamp futuro no decoder, exceto harmonicos temporais e proxies ex-ante.
- Se eventos >=35 forem raros em algum split, prefira selecao por metricas estratificadas e sampler `station_future_regime_balanced`/`station_peak_balanced` em vez de otimizar apenas MAE medio.

## Artefatos
- CSVs: `docs/generated/current_split_eda/*.csv`
- Graficos: `docs/generated/current_split_eda/plots/*.png`
- Auditoria de features: `processed_feature_audit.csv`
