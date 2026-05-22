# EDA OUTRAS_USINAS

- Gerado em: 2026-05-09T02:27:04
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
- `dashboard_metricas_pm25`: Gera CSVs de ranking/previsibilidade no dataset completo, contexto multivariavel e dashboard Plotly consolidado.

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

## Analise compacta com outras variaveis

- O score PM2.5 puro continua sendo a referencia principal.
- `score_previsibilidade_pm25_pm10` aplica 10% de ajuste pelo contexto PM10.
- `score_previsibilidade_multivariavel` aplica 15% de ajuste por PM10, outros poluentes e meteorologia.
- A utilidade de cada variavel combina cobertura pareada com PM2.5 e correlacao absoluta com PM2.5 no dataset completo de cada usina.

### Variaveis auxiliares com maior utilidade mediana

| categoria_variavel | variavel | usinas_com_pares | cobertura_pares_mediana_pct | abs_correlacao_mediana | score_utilidade_mediano |
| --- | --- | --- | --- | --- | --- |
| poluente_auxiliar | PM10 | 37 | 64.54 | 0.68 | 83.13 |
| poluente_auxiliar | PTS | 18 | 66.78 | 0.51 | 72.40 |
| poluente_auxiliar | Óxidos de Nitrogênio | 1 | 84.57 | 0.40 | 72.24 |
| poluente_auxiliar | Monóxido de Nitrogênio | 1 | 84.56 | 0.26 | 58.97 |
| poluente_auxiliar | Monóxido de Carbono | 15 | 43.38 | 0.41 | 49.13 |
| poluente_auxiliar | Dióxido de Nitrogênio | 17 | 47.68 | 0.34 | 42.73 |
| meteorologia | Direção do Vento | 29 | 49.64 | 0.05 | 34.23 |
| meteorologia | Velocidade do Vento | 29 | 49.18 | 0.14 | 34.12 |
| meteorologia | Precipitação | 23 | 59.51 | 0.04 | 33.02 |
| meteorologia | Umidade Relativa | 26 | 47.23 | 0.15 | 32.91 |
| poluente_auxiliar | Ozônio | 18 | 47.97 | 0.07 | 32.39 |
| meteorologia | Temperatura | 26 | 47.26 | 0.09 | 31.32 |

### Top por PM2.5 + PM10

| rank_previsibilidade_pm25_pm10 | usina_slug | score_previsibilidade_pm25_pm10 | score_previsibilidade_pm25 | score_pm10_contexto | pm10_cobertura_pares_pct | pm10_abs_correlacao_pm25 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | rio-doce-estacao-principal | 84.37 | 84.46 | 83.55 | 78.69 | 0.52 |
| 2 | conceicao-do-mato-dentro-sapo | 83.94 | 83.38 | 89.03 | 74.27 | 0.58 |
| 3 | brumadinho-e-m-pe-vicente-assuncao | 78.35 | 75.95 | 100.00 | 73.24 | 0.74 |
| 4 | conceicao-do-mato-dentro-aeroporto-cmd | 77.94 | 77.36 | 83.13 | 78.39 | 0.52 |
| 5 | belo-horizonte-puc-sao-gabriel | 77.50 | 75.00 | 100.00 | 80.34 | 0.82 |
| 6 | barra-longa-centro | 76.59 | 74.86 | 92.15 | 83.98 | 0.62 |
| 7 | sao-jose-da-lapa-centro | 75.03 | 72.43 | 98.37 | 93.52 | 0.68 |
| 8 | rio-doce-santana-do-deserto | 69.67 | 68.38 | 81.25 | 65.84 | 0.55 |
| 9 | congonhas-matriz | 65.95 | 62.16 | 100.00 | 76.25 | 0.70 |
| 10 | conceicao-do-mato-dentro-corregos | 62.88 | 59.05 | 97.32 | 68.12 | 0.71 |
| 11 | brumadinho-parque-da-cachoeira | 62.12 | 58.11 | 98.19 | 75.60 | 0.68 |
| 12 | ipatinga-bom-retiro | 57.63 | 55.38 | 77.92 | 57.40 | 0.65 |

### Top por score multivariavel

| rank_previsibilidade_multivariavel | usina_slug | score_previsibilidade_multivariavel | score_previsibilidade_pm25 | score_contexto_variaveis | variaveis_auxiliares_cobertura_ge50 | media_abs_correlacao_auxiliar_ponderada |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | rio-doce-estacao-principal | 79.42 | 84.46 | 50.84 | 4 | 0.21 |
| 2 | conceicao-do-mato-dentro-sapo | 78.63 | 83.38 | 51.73 | 2 | 0.49 |
| 3 | brumadinho-e-m-pe-vicente-assuncao | 75.26 | 75.95 | 71.34 | 9 | 0.20 |
| 4 | belo-horizonte-puc-sao-gabriel | 75.12 | 75.00 | 75.79 | 11 | 0.20 |
| 5 | conceicao-do-mato-dentro-aeroporto-cmd | 74.89 | 77.36 | 60.85 | 10 | 0.14 |
| 6 | barra-longa-centro | 73.08 | 74.86 | 62.96 | 7 | 0.21 |
| 7 | sao-jose-da-lapa-centro | 68.95 | 72.43 | 49.19 | 1 | 0.68 |
| 8 | rio-doce-santana-do-deserto | 64.22 | 68.38 | 40.63 | 1 | 0.55 |
| 9 | congonhas-matriz | 61.45 | 62.16 | 57.40 | 2 | 0.61 |
| 10 | brumadinho-parque-da-cachoeira | 59.69 | 58.11 | 68.65 | 9 | 0.20 |
| 11 | conceicao-do-mato-dentro-corregos | 59.35 | 59.05 | 61.06 | 3 | 0.38 |
| 12 | ipatinga-bom-retiro | 57.18 | 55.38 | 67.38 | 13 | 0.22 |

## Ranking consolidado para escolha de usina

| rank_previsibilidade_pm25 | usina_slug | score_previsibilidade_pm25 | classe_analise | cobertura_pct | picos_ge_threshold_pct | split_balance_penalty |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | rio-doce-estacao-principal | 84.46 | candidata forte | 85.46 | 0.19 | 19.29 |
| 2 | conceicao-do-mato-dentro-sapo | 83.38 | candidata forte | 83.47 | 1.16 | 75.77 |
| 3 | conceicao-do-mato-dentro-aeroporto-cmd | 77.36 | candidata forte | 83.20 | 0.81 | 19.45 |
| 4 | brumadinho-e-m-pe-vicente-assuncao | 75.95 | candidata forte | 80.49 | 1.42 | 27.17 |
| 5 | belo-horizonte-puc-sao-gabriel | 75.00 | candidata forte | 85.22 | 2.37 | 37.64 |
| 6 | barra-longa-centro | 74.86 | candidata intermediaria | 87.73 | 0.46 | 45.34 |
| 7 | sao-jose-da-lapa-centro | 72.43 | candidata intermediaria | 96.64 | 5.45 | 46.99 |
| 8 | rio-doce-santana-do-deserto | 68.38 | candidata intermediaria | 72.45 | 0.15 | 35.26 |
| 9 | congonhas-matriz | 62.16 | candidata intermediaria | 83.27 | 6.02 | 60.26 |
| 10 | conceicao-do-mato-dentro-corregos | 59.05 | instavel ou com picos | 78.51 | 1.56 | 28.15 |
| 11 | brumadinho-parque-da-cachoeira | 58.11 | instavel ou com picos | 83.51 | 1.88 | 41.09 |
| 12 | ipatinga-bom-retiro | 55.38 | instavel ou com picos | 64.78 | 0.33 | 34.81 |
| 13 | ipatinga-cariru | 53.11 | instavel ou com picos | 81.38 | 0.63 | 31.35 |
| 14 | belo-horizonte-puc-barreiro | 51.76 | instavel ou com picos | 78.57 | 3.92 | 30.61 |
| 15 | congonhas-basilica | 51.08 | instavel ou com picos | 70.14 | 1.36 | 51.23 |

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
- `metricas/usina_contexto_variaveis.csv`
- `metricas/usina_contexto_variaveis_detalhado.csv`
- `metricas/usina_pm25_top_picos.csv`
- `metricas/usina_pm25_continuidade_dataset.csv`
- `dashboard/eda_pm25_outras_usinas.html`
