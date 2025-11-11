# Guia Completo: Ablation Study Focado

## 📋 Visão Geral

Este documento explica como executar o **Ablation Study Focado** para identificar a melhor configuração de modelo, features e hiperparâmetros para previsão de PM2.5.

### Por que "Focado"?

Ao invés de executar um produto cartesiano completo:
- ❌ **Matriz Completa**: 4 imputações × 4 features × 7 modelos × 2 janelas × 2 períodos = **448 experimentos** (~2-3 semanas)
- ✅ **Ablation Focado**: 4 passos sequenciais = **62 experimentos** (~2-3 dias)

**Economia:** ~86% de tempo computacional mantendo rigor científico!

---

## 🎯 Estratégia dos 4 Passos

```
Passo 1: Encontrar Base             Passo 2: Variar Arquiteturas
(imputação + feature_set)           (7 modelos)
       │                                   │
       │  48 experimentos                  │  7 experimentos
       │  Tempo: ~6-8h                     │  Tempo: ~14-20h
       ▼                                   ▼
  MELHOR BASE ──────────────────────> MELHOR MODELO
                                            │
                                            │
       ┌────────────────────────────────────┘
       │
       ▼
Passo 3: Variar Janelas             Passo 4: Variar Períodos
(4 janelas temporais)               (3 períodos COVID)
       │                                   │
       │  4 experimentos                   │  3 experimentos
       │  Tempo: ~8-12h                    │  Tempo: ~6-9h
       ▼                                   ▼
  MELHOR JANELA ──────────────────> CONFIGURAÇÃO CHAMPION
```

---

## 🚀 Como Executar

### Pré-requisitos

1. **Serviços rodando:**
   ```bash
   make start-services  # Inicia MLflow + Prefect
   ```

2. **Worker Prefect ativo (em outro terminal):**
   ```bash
   make start-worker
   ```

3. **GPU disponível:** RTX 3070 (ou similar) com 8GB VRAM

---

### PASSO 1: Encontrar Melhor Base

**Objetivo:** Identificar melhor combinação de (imputação, feature_set)

**Fixado:** 3 modelos principais, 1 janela, 1 período
**Variando:** 4 imputações × 4 feature_sets = 16 combinações (×3 modelos = 48 experimentos)

#### 1.1 Executar Experimentos

```bash
bash scripts/ablation/run_step1_find_base.sh
```

**Tempo estimado:** 6-8 horas
**Progresso:** Acompanhe em `http://127.0.0.1:5000` (MLflow UI)

#### 1.2 Analisar Resultados

Após conclusão:

```bash
python analysis/ablation/analyze_step1_find_base.py
```

**Saídas geradas:**
- `results/ablation/step1_best_config.yaml` ← **IMPORTANTE!**
- `results/ablation/step1_heatmap_mae.png`
- `results/ablation/step1_comparison_table.csv`

#### 1.3 Atualizar Configuração para Passo 2

Abra `results/ablation/step1_best_config.yaml` e copie:
```yaml
best_imputation: linear      # Exemplo
best_feature_set: fs_lag     # Exemplo
```

Edite `configs/ablation/step2_vary_architectures.yaml`:
```yaml
pipeline:
  dimensions:
    imputation:
      - linear  # ← Cole aqui o best_imputation
    feature_set:
      - fs_lag  # ← Cole aqui o best_feature_set
```

---

### PASSO 2: Variar Arquiteturas

**Objetivo:** Comparar todos os 7 modelos usando a melhor base

**Fixado:** best_imputation, best_feature_set (do Passo 1)
**Variando:** 7 modelos

#### 2.1 Executar Experimentos

```bash
bash scripts/ablation/run_step2_vary_architectures.sh
```

**Tempo estimado:** 14-20 horas
**Modelos testados:**
- lstm_direct
- lstm_recursive
- seq2seq_basic
- seq2seq_attention ← **Provável champion**
- seq2seq_attention_no_ss (ablation: sem scheduled sampling)
- seq2seq_attention_bilstm (ablation: encoder bidirecional)
- seq2seq_attention_residual (ablation: conexões residuais)

#### 2.2 Analisar Resultados

```bash
python analysis/ablation/analyze_step2_vary_architectures.py
```

**Saídas:**
- `results/ablation/step2_best_config.yaml`
- `results/ablation/step2_model_comparison.png`
- `results/ablation/step2_temporal_degradation.png` ← **Importante para a banca!**
- `results/ablation/step2_models_metrics.csv`

#### 2.3 Atualizar Configuração para Passo 3

De `step2_best_config.yaml`, copie `best_model` para `configs/ablation/step3_vary_windows.yaml`:

```yaml
pipeline:
  dimensions:
    model:
      - seq2seq_attention  # ← Cole aqui o best_model
```

---

### PASSO 3: Variar Janelas Temporais

**Objetivo:** Avaliar impacto do horizonte de previsão

**Fixado:** best_imputation, best_feature_set, best_model
**Variando:** 4 janelas (6h, 12h, 24h, 168h)

#### 3.1 Executar Experimentos

```bash
bash scripts/ablation/run_step3_vary_windows.sh
```

**Tempo estimado:** 8-12 horas
**Janelas testadas:**
- 24h → 6h (curto prazo)
- 24h → 12h (médio prazo)
- 48h → 24h (longo prazo)
- 168h → 168h (1 semana completa)

#### 3.2 Analisar Resultados

```bash
python analysis/ablation/analyze_step3_vary_windows.py
```

**Saídas:**
- `results/ablation/step3_best_config.yaml`
- `results/ablation/step3_window_comparison.png`
- `results/ablation/step3_windows_metrics.csv`

#### 3.3 Atualizar Configuração para Passo 4

De `step3_best_config.yaml`, copie `best_window` para `configs/ablation/step4_vary_periods.yaml`:

```yaml
pipeline:
  dimensions:
    experiment:
      - seq_len_24h  # ← Cole aqui o best_window
```

---

### PASSO 4: Variar Períodos (COVID Ablation)

**Objetivo:** Avaliar impacto de treinar com/sem dados de COVID

**Fixado:** Toda a configuração otimizada
**Variando:** 3 períodos

#### 4.1 Executar Experimentos

```bash
bash scripts/ablation/run_step4_vary_periods.sh
```

**Tempo estimado:** 6-9 horas
**Períodos testados:**
- `full_period_with_covid`: 2016-2022 completo
- `full_period_no_covid`: Exclui COVID (2020-03 a 2021-06)
- `pre_covid_only`: Apenas pré-COVID (2016 a 2020-02)

#### 4.2 Analisar Resultados

```bash
python analysis/ablation/analyze_step4_vary_periods.py
```

**Saídas:**
- `results/ablation/step4_best_config.yaml`
- `results/ablation/step4_period_comparison.png`
- `results/ablation/step4_periods_metrics.csv`

**Análise de Viés (MBE):**
- MBE > 0: Modelo **superestima** PM2.5
- MBE < 0: Modelo **subestima** PM2.5
- MBE ≈ 0: Modelo **neutro**

---

### RELATÓRIO FINAL

Após concluir todos os 4 passos:

```bash
python analysis/ablation/generate_final_report.py
```

**Gera:**
- `results/ablation/ABLATION_FINAL_REPORT.md` ← **Documento principal!**

Este relatório contém:
- ✅ Melhor configuração de cada passo
- ✅ Configuração champion final
- ✅ Insights e descobertas
- ✅ Métricas consolidadas
- ✅ Referências para gráficos e tabelas

---

## 📊 Resultados Gerados

Todos os resultados ficam em: `results/ablation/`

### Arquivos de Configuração:
```
step1_best_config.yaml
step2_best_config.yaml
step3_best_config.yaml
step4_best_config.yaml
```

### Tabelas CSV:
```
step1_comparison_table.csv
step2_models_metrics.csv
step3_windows_metrics.csv
step4_periods_metrics.csv
```

### Gráficos PNG:
```
step1_heatmap_mae.png
step2_model_comparison.png
step2_temporal_degradation.png
step3_window_comparison.png
step4_period_comparison.png
```

---

## 🎓 Para a Defesa da Banca

### Slides Recomendados:

1. **Slide: Estratégia de Ablation Focado**
   - Mostre diagrama dos 4 passos
   - Destaque: 62 experimentos vs 448 (86% economia)
   - Justifique: "Ablation focado mantém rigor científico"

2. **Slide: Passo 1 - Melhor Base**
   - Mostre `step1_heatmap_mae.png`
   - Destaque melhor (imputação, feature_set)
   - Insight: "Features de Fourier + Lag são cruciais"

3. **Slide: Passo 2 - Comparação de Arquiteturas**
   - Mostre `step2_model_comparison.png`
   - Ranking de modelos
   - Insight: "Atenção melhora X% vs baseline"

4. **Slide: Degradação Temporal**
   - Mostre `step2_temporal_degradation.png`
   - Explique: "Performance degrada ao longo do horizonte"
   - Insight: "Atenção mantém melhor performance em horizontes longos"

5. **Slide: Passo 3 - Janelas Temporais**
   - Mostre `step3_window_comparison.png`
   - Trade-off: horizonte longo vs acurácia

6. **Slide: Passo 4 - Ablation COVID**
   - Mostre `step4_period_comparison.png`
   - Insight: "Excluir COVID melhora/piora generalização?"
   - Análise de MBE (viés)

7. **Slide: Configuração Champion**
   - Mostre YAML final
   - Métricas finais (MAE, RMSE, R²)
   - Comparação com baselines da literatura

### Possíveis Perguntas da Banca:

**Q: "Por que não fazer produto cartesiano completo?"**
- R: "Ablation focado é padrão em ML research (citar papers). Economiza 86% de tempo mantendo rigor. Cada passo usa melhor configuração anterior."

**Q: "Como garantir que ablation focado não perde melhor configuração global?"**
- R: "Testamos 3 modelos no Passo 1 para validar base. Se melhor modelo do Passo 2 fosse ruim com outra base, teríamos visto no Passo 1."

**Q: "Por que Seq2Seq Attention foi melhor que LSTM?"**
- R: "Atenção resolve bottleneck do encoder-decoder. Visualizações de atenção (mostrar heatmaps) mostram que modelo foca nos timesteps mais relevantes."

**Q: "Scheduled Sampling realmente ajudou?"**
- R: "Comparamos seq2seq_attention vs seq2seq_attention_no_ss (Passo 2). Diferença de X% no MAE."

**Q: "Como interpretam o MBE do melhor modelo?"**
- R: "MBE = +X indica superestimação de Y μg/m³ em média. Isso pode ser útil para sistemas de alerta (melhor superestimar que subestimar)."

---

## ⏱️ Cronograma Realista

| Passo | Execução | Análise | Total |
|-------|----------|---------|-------|
| Passo 1 | 6-8h | 30min | 6-8.5h |
| Passo 2 | 14-20h | 30min | 14-20.5h |
| Passo 3 | 8-12h | 30min | 8-12.5h |
| Passo 4 | 6-9h | 30min | 6-9.5h |
| Relatório | - | 1h | 1h |
| **TOTAL** | **34-49h** | **2.5h** | **35-51h** |

**Recomendação:** Execute em lotes noturnos/finais de semana:
- Sexta à noite: Passo 1
- Sábado manhã: Análise Passo 1 + Inicia Passo 2
- Domingo tarde: Análise Passo 2 + Inicia Passo 3
- Segunda à noite: Análise Passo 3 + Inicia Passo 4
- Terça tarde: Análise Passo 4 + Relatório final

---

## 🛠️ Troubleshooting

### Problema: "Experimento não encontrado no MLflow"

**Solução:**
```bash
# Verificar se MLflow está rodando
pgrep -f mlflow

# Verificar experimentos criados
mlflow experiments search --view all
```

### Problema: "Worker Prefect não pega jobs"

**Solução:**
```bash
# Verificar status do worker
ps aux | grep prefect

# Re-iniciar worker
pkill -f "prefect.*worker"
make start-worker
```

### Problema: "GPU Out of Memory"

**Solução:**
```bash
# Reduzir batch size em configs/ablation/step*.yaml
training:
  batch_size_train: 64  # De 128 para 64
```

### Problema: "Script de análise falha"

**Solução:**
```bash
# Verificar se experimento foi concluído
mlflow experiments search | grep "Ablation_Step"

# Verificar logs
tail -f logs/ablation/step*_*.log
```

---

## 📚 Referências Científicas

Para justificar ablation focado na defesa, cite:

1. **Ablation Studies:**
   - "Ablation Studies in Artificial Intelligence" (2021)
   - Papers de NLP/CV que usam ablation sequencial

2. **Scheduled Sampling:**
   - Bengio et al., "Scheduled Sampling for Sequence Prediction" (2015)

3. **Attention Mechanisms:**
   - Bahdanau et al., "Neural Machine Translation by Jointly Learning to Align and Translate" (2014)

4. **Uncertainty Quantification:**
   - Kendall & Gal, "What Uncertainties Do We Need in Bayesian Deep Learning?" (2017)

---

## ✅ Checklist Final

Antes da defesa, certifique-se:

- [ ] Todos os 4 passos executados com sucesso
- [ ] Todas as análises rodadas
- [ ] `ABLATION_FINAL_REPORT.md` gerado
- [ ] Gráficos PNG verificados (resolução 300 DPI)
- [ ] Tabelas CSV revisadas
- [ ] Configuração champion testada (re-treinar com seed diferente)
- [ ] Heatmaps de atenção gerados (do melhor modelo)
- [ ] Slides preparados com gráficos
- [ ] Possíveis perguntas da banca preparadas

---

## 🎉 Boa Sorte!

Se tudo correr bem, você terá:
- ✅ Melhor configuração identificada cientificamente
- ✅ Gráficos e tabelas para apresentação
- ✅ Insights interpretáveis para discussão
- ✅ Material suficiente para seção de resultados do TCC
- ✅ Base sólida para defender escolhas na banca

**Qualquer dúvida:** Consulte os logs em `logs/ablation/` ou abra issue no repositório.

---

**Documentação gerada em:** 2025-01-11
**Versão:** 1.0
**Autor:** Sistema de Ablation Study Automatizado
