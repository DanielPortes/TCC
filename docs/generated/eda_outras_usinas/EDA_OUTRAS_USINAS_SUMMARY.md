# EDA OUTRAS_USINAS

- Gerado em: 2026-04-30T20:42:42
- Entrada: `/home/portes/DEV/TCC/TCC-wsl/data/OUTRAS_USINAS`
- Estacoes/usinas processadas com PM2.5: 38
- CSVs ignorados por falta de PM2.5 valido: 0
- Saida raiz: `/home/portes/DEV/TCC/TCC-wsl/docs/generated/eda_outras_usinas`
- PNGs estaticos por estacao: desativados por padrao; use `--make-static-plots` se precisar deles.

## Scripts executados

- `cobertura_temporal_e_lacunas`: Audita periodo, cobertura por variavel e lacunas longas de PM2.5.
- `distribuicao_poluentes`: Calcula estatisticas descritivas e histogramas de PM2.5/PM10.
- `padroes_temporais_pm25`: Resume perfis horario, semanal e mensal de PM2.5.
- `correlacoes_pm25`: Rastreia correlacoes de Pearson/Spearman entre PM2.5 e variaveis disponiveis.
- `dashboard_metricas_pm25`: Gera CSVs de ranking/previsibilidade por split e dashboard Plotly consolidado.

## Leitura rapida de PM2.5

- Com algum PM2.5 observado: 38/38
- Cobertura PM2.5 >= 80%: 13/38
- Cobertura PM2.5 >= 50%: 25/38
- Sem PM2.5 observado: 0/38

### Maiores coberturas de PM2.5

| usina_slug | municipio | estacao | pm25_cobertura_pct | pm25_horas_observadas |
| --- | --- | --- | --- | --- |
| sao-jose-da-lapa-centro | São José da Lapa | Centro | 96.6% | 8466 |
| sao-jose-da-lapa-celvia | São José da Lapa | Celvia | 92.5% | 8105 |
| barra-longa-centro | Barra Longa | Centro | 87.7% | 68208 |
| belo-horizonte-cidade-administrativa-minas-gerais | Belo Horizonte | Cidade Administrativa Minas Gerais | 87.2% | 15283 |
| rio-doce-estacao-principal | Rio Doce | Estacao Principal | 85.5% | 29965 |
| belo-horizonte-puc-sao-gabriel | Belo Horizonte | Puc Sao Gabriel | 85.2% | 44834 |
| brumadinho-parque-da-cachoeira | Brumadinho | Parque Da Cachoeira | 83.5% | 32378 |
| conceicao-do-mato-dentro-sapo | Conceição do Mato Dentro | Sapo | 83.5% | 51205 |
| congonhas-matriz | Congonhas | Matriz | 83.3% | 47511 |
| conceicao-do-mato-dentro-aeroporto-cmd | Conceição do Mato Dentro | Aeroporto Cmd | 83.2% | 51037 |
| congonhas-lobo-leite | Congonhas | Lobo Leite | 81.4% | 47565 |
| ipatinga-cariru | Ipatinga | Cariru | 81.4% | 85604 |
| brumadinho-e-m-pe-vicente-assuncao | Brumadinho | E M Pe Vicente Assuncao | 80.5% | 31363 |
| belo-horizonte-puc-barreiro | Belo Horizonte | Puc Barreiro | 78.6% | 48217 |
| conceicao-do-mato-dentro-corregos | Conceição do Mato Dentro | Corregos | 78.5% | 48089 |

### Maiores lacunas de PM2.5

| usina_slug | municipio | estacao | inicio_lacuna | fim_lacuna | duracao_dias |
| --- | --- | --- | --- | --- | --- |
| timoteo-hospital-vital-brazil | Timóteo | Hospital Vital Brazil | 2015-01-01 00:00:00 | 2022-12-31 23:00:00 | 2922.00 |
| ipatinga-cidade-nobre | Ipatinga | Cidade Nobre | 2013-01-01 00:00:00 | 2020-10-30 08:00:00 | 2859.38 |
| ibirite-cascata | Ibirité | Cascata | 2009-01-01 00:00:00 | 2015-11-10 08:00:00 | 2504.38 |
| betim-alterosa | Betim | Alterosa | 2009-01-01 00:00:00 | 2015-11-04 09:00:00 | 2498.42 |
| ibirite-piratininga | Ibirité | Piratininga | 2009-01-01 00:00:00 | 2015-11-04 09:00:00 | 2498.42 |
| belo-horizonte-centro-av-contorno | Belo Horizonte | Centro Av Contorno | 2009-01-01 00:00:00 | 2015-11-04 08:00:00 | 2498.38 |
| coronel-fabriciano-senac | Coronel Fabriciano | Senac | 2014-01-01 00:00:00 | 2020-03-03 16:00:00 | 2253.71 |
| betim-centro-administrativo | Betim | Centro Administrativo | 2010-01-01 00:00:00 | 2015-11-04 09:00:00 | 2133.42 |
| barra-longa-volta-da-capela | Barra Longa | Volta Da Capela | 2015-05-24 10:00:00 | 2020-03-18 15:00:00 | 1760.25 |
| brumadinho-comunidade-do-feijao | Brumadinho | Comunidade Do Feijao | 2015-01-01 00:00:00 | 2019-07-19 17:00:00 | 1660.75 |
| sao-jose-da-lapa-jardim-encantado | São José da Lapa | Jardim Encantado | 2020-01-01 00:00:00 | 2024-01-23 11:00:00 | 1483.50 |
| ipatinga-veneza | Ipatinga | Veneza | 2013-01-01 00:00:00 | 2015-11-13 16:00:00 | 1046.71 |
| ipatinga-bom-retiro | Ipatinga | Bom Retiro | 2013-01-01 00:00:00 | 2015-11-09 09:00:00 | 1042.42 |
| ipatinga-veneza | Ipatinga | Veneza | 2016-03-26 13:00:00 | 2018-10-25 16:00:00 | 943.17 |
| mariana-paracatu-baixo | Mariana | Paracatu Baixo | 2018-01-01 00:00:00 | 2020-03-11 09:00:00 | 800.42 |

### Maiores p95 de PM2.5

| usina_slug | municipio | estacao | horas_observadas | p95 |
| --- | --- | --- | --- | --- |
| betim-alterosa | Betim | Alterosa | 43527 | 44.00 |
| betim-centro-administrativo | Betim | Centro Administrativo | 56246 | 44.00 |
| sao-jose-da-lapa-jardim-encantado | São José da Lapa | Jardim Encantado | 12133 | 41.00 |
| paracatu-sergio-ulhoa | Paracatu | Sergio Ulhoa | 67903 | 41.00 |
| contagem-cidade-industrial-vallourec | Contagem | Cidade Industrial Vallourec | 34127 | 38.00 |
| congonhas-matriz | Congonhas | Matriz | 47511 | 36.00 |
| sao-jose-da-lapa-centro | São José da Lapa | Centro | 8466 | 35.00 |
| sao-jose-da-lapa-filhinha-gama | São José da Lapa | Filhinha Gama | 6607 | 34.00 |
| belo-horizonte-puc-barreiro | Belo Horizonte | Puc Barreiro | 48217 | 32.00 |
| coronel-fabriciano-senac | Coronel Fabriciano | Senac | 32165 | 32.00 |
| congonhas-lobo-leite | Congonhas | Lobo Leite | 47565 | 31.00 |
| belo-horizonte-cidade-administrativa-minas-gerais | Belo Horizonte | Cidade Administrativa Minas Gerais | 15283 | 30.00 |
| belo-horizonte-delegacia-amazonas-vallourec | Belo Horizonte | Delegacia Amazonas Vallourec | 35014 | 30.00 |
| ibirite-cascata | Ibirité | Cascata | 53411 | 28.00 |
| paracatu-clube-do-uniao | Paracatu | Clube Do Uniao | 70304 | 28.00 |

### Correlacoes absolutas mais fortes com PM2.5

| usina_slug | variavel | pares_validos | correlacao_pearson | correlacao_spearman |
| --- | --- | --- | --- | --- |
| belo-horizonte-puc-sao-gabriel | PM10 | 42263 | 0.82 | 0.75 |
| belo-horizonte-delegacia-amazonas-vallourec | PM10 | 28742 | 0.81 | 0.73 |
| contagem-cidade-industrial-vallourec | PM10 | 24842 | 0.77 | 0.67 |
| belo-horizonte-puc-barreiro | PM10 | 44334 | 0.76 | 0.60 |
| congonhas-novo-plataforma | PM10 | 33872 | 0.76 | 0.74 |
| belo-horizonte-cidade-administrativa-minas-gerais | PM10 | 12370 | 0.75 | 0.64 |
| ipatinga-cidade-nobre | PM10 | 29433 | 0.75 | 0.69 |
| betim-centro-administrativo | PM10 | 54834 | 0.74 | 0.69 |
| paracatu-sergio-ulhoa | PM10 | 62241 | 0.74 | 0.69 |
| ipatinga-veneza | PM10 | 38758 | 0.74 | 0.67 |
| brumadinho-e-m-pe-vicente-assuncao | PM10 | 28538 | 0.74 | 0.71 |
| congonhas-lobo-leite | PM10 | 44310 | 0.73 | 0.73 |
| sao-jose-da-lapa-celvia | PM10 | 7890 | 0.73 | 0.72 |
| coronel-fabriciano-senac | PM10 | 28176 | 0.72 | 0.70 |
| congonhas-basilica | PM10 | 38602 | 0.71 | 0.68 |

## Ranking consolidado para escolha de usina

| rank_previsibilidade_pm25 | usina_slug | score_previsibilidade_pm25 | classe_analise | cobertura_pct | picos_ge_threshold_pct | split_balance_penalty |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | conceicao-do-mato-dentro-sapo | 79.22 | candidata forte | 64.56 | 1.45 | 146.32 |
| 2 | barra-longa-centro | 76.76 | candidata forte | 79.53 | 0.35 | 41.28 |
| 3 | conceicao-do-mato-dentro-aeroporto-cmd | 74.79 | candidata intermediaria | 65.31 | 1.00 | 85.61 |
| 4 | belo-horizonte-centro-av-contorno | 70.41 | candidata intermediaria | 86.82 | 1.37 | 53.13 |
| 5 | ipatinga-cariru | 70.00 | candidata intermediaria | 81.44 | 0.59 | 35.98 |
| 6 | ipatinga-bom-retiro | 68.38 | candidata intermediaria | 85.51 | 0.35 | 30.54 |
| 7 | paracatu-sergio-ulhoa | 66.35 | candidata intermediaria | 81.95 | 10.06 | 50.65 |
| 8 | belo-horizonte-delegacia-amazonas-vallourec | 65.43 | candidata intermediaria | 67.67 | 3.00 | 28.70 |
| 9 | ibirite-cascata | 60.54 | candidata intermediaria | 83.28 | 2.41 | 19.71 |
| 10 | paracatu-clube-do-uniao | 59.22 | instavel ou com picos | 67.46 | 2.67 | 37.79 |
| 11 | ibirite-piratininga | 58.85 | instavel ou com picos | 85.94 | 1.17 | 41.94 |
| 12 | congonhas-matriz | 56.89 | instavel ou com picos | 53.43 | 4.53 | 71.18 |
| 13 | contagem-cidade-industrial-vallourec | 51.41 | instavel ou com picos | 57.54 | 7.01 | 68.29 |
| 14 | conceicao-do-mato-dentro-corregos | 50.32 | instavel ou com picos | 59.71 | 1.78 | 75.31 |
| 15 | betim-centro-administrativo | 49.46 | instavel ou com picos | 78.93 | 8.33 | 41.82 |

## Artefatos principais

- `cobertura_temporal_e_lacunas/estacao_cobertura_temporal_resumo.csv`
- `cobertura_temporal_e_lacunas/estacao_variavel_cobertura.csv`
- `cobertura_temporal_e_lacunas/estacao_pm25_lacunas_maiores_24h.csv`
- `distribuicao_poluentes/estacao_poluente_estatisticas.csv`
- `padroes_temporais_pm25/estacao_pm25_perfil_horario.csv`
- `padroes_temporais_pm25/estacao_pm25_perfil_semanal.csv`
- `padroes_temporais_pm25/estacao_pm25_perfil_mensal.csv`
- `correlacoes_pm25/estacao_pm25_correlacoes.csv`
- `metricas/usina_pm25_resumo_ranking.csv`
- `metricas/usina_pm25_metricas_por_split.csv`
- `metricas/usina_pm25_equilibrio_splits.csv`
- `metricas/usina_pm25_top_picos.csv`
- `dashboard/eda_pm25_outras_usinas.html`
