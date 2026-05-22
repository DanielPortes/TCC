# Ranking PM2.5 - OUTRAS_USINAS

- Escopo analisado: dataset completo de cada arquivo consolidado.
- Janela global coberta pelos datasets: `2009-01-01 00:00:00 ate 2024-12-31 23:00:00`
- Split temporal relativo: train `60%`, val `20%`, test `20%` de cada dataset.
- Score PM2.5+PM10: `0.90*score_pm25 + 0.10*score_pm10_contexto`.
- Score multivariavel: `0.85*score_pm25 + 0.15*score_contexto_variaveis`.
- O contexto de variaveis combina PM10 (50%), outros poluentes (30%) e meteorologia (20%); cada variavel ganha utilidade por cobertura pareada com PM2.5 e correlacao absoluta.

## Top candidatas por score PM2.5 puro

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

## Top por score PM2.5 + PM10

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

## Top por score multivariavel compacto

| rank_previsibilidade_multivariavel | usina_slug | score_previsibilidade_multivariavel | score_previsibilidade_pm25 | score_contexto_variaveis | variaveis_auxiliares_cobertura_ge50 | media_abs_correlacao_auxiliar_ponderada | top_variavel_correlacionada_pm25 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | rio-doce-estacao-principal | 79.42 | 84.46 | 50.84 | 4 | 0.21 | PM10 |
| 2 | conceicao-do-mato-dentro-sapo | 78.63 | 83.38 | 51.73 | 2 | 0.49 | PM10 |
| 3 | brumadinho-e-m-pe-vicente-assuncao | 75.26 | 75.95 | 71.34 | 9 | 0.20 | PM10 |
| 4 | belo-horizonte-puc-sao-gabriel | 75.12 | 75.00 | 75.79 | 11 | 0.20 | PM10 |
| 5 | conceicao-do-mato-dentro-aeroporto-cmd | 74.89 | 77.36 | 60.85 | 10 | 0.14 | PM10 |
| 6 | barra-longa-centro | 73.08 | 74.86 | 62.96 | 7 | 0.21 | PM10 |
| 7 | sao-jose-da-lapa-centro | 68.95 | 72.43 | 49.19 | 1 | 0.68 | PM10 |
| 8 | rio-doce-santana-do-deserto | 64.22 | 68.38 | 40.63 | 1 | 0.55 | PM10 |
| 9 | congonhas-matriz | 61.45 | 62.16 | 57.40 | 2 | 0.61 | PM10 |
| 10 | brumadinho-parque-da-cachoeira | 59.69 | 58.11 | 68.65 | 9 | 0.20 | PM10 |
| 11 | conceicao-do-mato-dentro-corregos | 59.35 | 59.05 | 61.06 | 3 | 0.38 | PM10 |
| 12 | ipatinga-bom-retiro | 57.18 | 55.38 | 67.38 | 13 | 0.22 | PM10 |

## Menos picos PM2.5 >= limiar

| usina_slug | cobertura_pct | picos_ge_threshold_pct | score_menos_picos |
| --- | --- | --- | --- |
| rio-doce-santana-do-deserto | 72.45 | 0.15 | 100.00 |
| rio-doce-estacao-principal | 85.46 | 0.19 | 91.89 |
| ipatinga-bom-retiro | 64.78 | 0.33 | 94.59 |
| barra-longa-volta-da-capela | 24.52 | 0.43 | 97.30 |
| barra-longa-gesteira | 63.74 | 0.44 | 89.19 |
| barra-longa-centro | 87.73 | 0.46 | 86.49 |
| ipatinga-cariru | 81.38 | 0.63 | 56.76 |
| conceicao-do-mato-dentro-aeroporto-cmd | 83.20 | 0.81 | 78.38 |
| sao-jose-da-lapa-celvia | 92.52 | 1.12 | 64.86 |
| conceicao-do-mato-dentro-sapo | 83.47 | 1.16 | 81.08 |
| ipatinga-cidade-nobre | 31.46 | 1.23 | 67.57 |
| ibirite-piratininga | 45.98 | 1.28 | 51.35 |
| congonhas-novo-plataforma | 60.17 | 1.28 | 62.16 |
| timoteo-hospital-vital-brazil | 10.54 | 1.30 | 48.65 |
| congonhas-basilica | 70.14 | 1.36 | 72.97 |

## Secoes temporais mais equilibradas

| usina_slug | min_cobertura_pct_split | split_balance_penalty | score_equilibrio_splits |
| --- | --- | --- | --- |
| rio-doce-estacao-principal | 80.41 | 19.29 | 100.00 |
| conceicao-do-mato-dentro-aeroporto-cmd | 81.47 | 19.45 | 97.30 |
| brumadinho-e-m-pe-vicente-assuncao | 75.14 | 27.17 | 94.59 |
| conceicao-do-mato-dentro-corregos | 74.96 | 28.15 | 91.89 |
| belo-horizonte-puc-barreiro | 68.71 | 30.61 | 89.19 |
| ipatinga-cariru | 78.73 | 31.35 | 86.49 |
| ipatinga-bom-retiro | 51.11 | 34.81 | 83.78 |
| rio-doce-santana-do-deserto | 58.08 | 35.26 | 81.08 |
| belo-horizonte-puc-sao-gabriel | 79.48 | 37.64 | 78.38 |
| congonhas-lobo-leite | 74.88 | 39.13 | 75.68 |
| belo-horizonte-delegacia-amazonas-vallourec | 38.84 | 40.12 | 72.97 |
| brumadinho-parque-da-cachoeira | 73.87 | 41.09 | 70.27 |
| mariana-paracatu-baixo | 39.43 | 44.60 | 67.57 |
| barra-longa-centro | 81.95 | 45.34 | 64.86 |
| sao-jose-da-lapa-centro | 91.15 | 46.99 | 62.16 |
