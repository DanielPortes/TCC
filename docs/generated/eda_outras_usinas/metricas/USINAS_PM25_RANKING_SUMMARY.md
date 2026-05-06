# Ranking PM2.5 - OUTRAS_USINAS

- Periodo analisado: `2016-01-01 00:00:00` ate `2020-12-31 23:00:00`
- Treino: `2016,2017,2018`
- Validacao: `2019`
- Teste: `2020`

## Top candidatas por score composto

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

## Menos picos PM2.5 >= limiar

| usina_slug | cobertura_pct | picos_ge_threshold_pct | score_menos_picos |
| --- | --- | --- | --- |
| ipatinga-cidade-nobre | 2.75 | 0.00 | 97.30 |
| rio-doce-estacao-principal | 12.07 | 0.09 | 100.00 |
| barra-longa-volta-da-capela | 8.49 | 0.11 | 94.59 |
| barra-longa-gesteira | 12.32 | 0.17 | 89.19 |
| rio-doce-santana-do-deserto | 11.76 | 0.31 | 91.89 |
| ipatinga-bom-retiro | 85.51 | 0.35 | 86.49 |
| barra-longa-centro | 79.53 | 0.35 | 83.78 |
| ipatinga-cariru | 81.44 | 0.59 | 70.27 |
| conceicao-do-mato-dentro-aeroporto-cmd | 65.31 | 1.00 | 78.38 |
| ipatinga-veneza | 28.79 | 1.09 | 62.16 |
| ibirite-piratininga | 85.94 | 1.17 | 64.86 |
| brumadinho-e-m-pe-vicente-assuncao | 23.22 | 1.25 | 81.08 |
| belo-horizonte-centro-av-contorno | 86.82 | 1.37 | 72.97 |
| mariana-paracatu-baixo | 11.16 | 1.43 | 43.24 |
| conceicao-do-mato-dentro-sapo | 64.56 | 1.45 | 75.68 |

## Splits mais equilibrados

| usina_slug | min_cobertura_pct_split | split_balance_penalty | score_equilibrio_splits |
| --- | --- | --- | --- |
| ibirite-cascata | 79.97 | 19.71 | 100.00 |
| belo-horizonte-delegacia-amazonas-vallourec | 64.59 | 28.70 | 97.30 |
| ipatinga-bom-retiro | 81.15 | 30.54 | 94.59 |
| ipatinga-cariru | 79.90 | 35.98 | 91.89 |
| paracatu-clube-do-uniao | 54.62 | 37.79 | 89.19 |
| barra-longa-centro | 73.52 | 41.28 | 86.49 |
| betim-centro-administrativo | 73.60 | 41.82 | 83.78 |
| ibirite-piratininga | 84.98 | 41.94 | 81.08 |
| paracatu-sergio-ulhoa | 73.72 | 50.65 | 78.38 |
| belo-horizonte-centro-av-contorno | 80.04 | 53.13 | 75.68 |
| contagem-cidade-industrial-vallourec | 37.31 | 68.29 | 72.97 |
| betim-alterosa | 53.79 | 70.51 | 70.27 |
| congonhas-matriz | 36.66 | 71.18 | 67.57 |
| conceicao-do-mato-dentro-corregos | 45.63 | 75.31 | 64.86 |
| conceicao-do-mato-dentro-aeroporto-cmd | 47.58 | 85.61 | 62.16 |
