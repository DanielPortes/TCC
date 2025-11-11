# Configurações de Ablation Study

Este diretório contém as configurações para o ablation study focado em 4 passos.

## Arquivos

### Passo 1: `step1_find_base.yaml`
- **Objetivo:** Encontrar melhor (imputação, feature_set)
- **Experimentos:** 48 (4×4×3)
- **Tempo:** ~6-8h
- **Executar:** `bash scripts/ablation/run_step1_find_base.sh`

### Passo 2: `step2_vary_architectures.yaml`
- **Objetivo:** Comparar 7 modelos
- **Experimentos:** 7
- **Tempo:** ~14-20h
- **⚠️ ATENÇÃO:** Atualizar `imputation` e `feature_set` com resultados do Passo 1

### Passo 3: `step3_vary_windows.yaml`
- **Objetivo:** Testar 4 janelas temporais
- **Experimentos:** 4
- **Tempo:** ~8-12h
- **⚠️ ATENÇÃO:** Atualizar `model` com resultado do Passo 2

### Passo 4: `step4_vary_periods.yaml`
- **Objetivo:** Ablation COVID (3 períodos)
- **Experimentos:** 3
- **Tempo:** ~6-9h
- **⚠️ ATENÇÃO:** Atualizar `experiment` com resultado do Passo 3

## Fluxo de Atualização

```
Passo 1 → analyze_step1 → Atualizar step2 com:
                            - imputation
                            - feature_set

Passo 2 → analyze_step2 → Atualizar step3 com:
                            - model

Passo 3 → analyze_step3 → Atualizar step4 com:
                            - experiment

Passo 4 → analyze_step4 → generate_final_report
```

## Documentação Completa

Ver: `/home/user/TCC/ABLATION_STUDY.md`
