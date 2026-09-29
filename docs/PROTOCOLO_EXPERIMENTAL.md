# Protocolo experimental do TCC (Sapo, PM2,5 horário, 48 h → 24 h)

Este é o **único** protocolo oficial. Tudo o que veio das campanhas antigas (tag `legacy-exploratory-campaigns`) ou de
`runtime/reports/` anteriores a este protocolo é histórico exploratório.

## 1. Princípios

1. **Treino idêntico para todos os modelos.** Split, lote, épocas, paciência, agenda de LR,
   critério de seleção, passo das janelas, imputação e orçamento de HPO vêm de um único arquivo
   (`configs/thesis_protocol.yaml`). `tests/test_thesis_protocol.py` falha se algum caso divergir.
2. **Cada caso muda uma coisa por vez** (arquitetura, perda, aprendizado residual, perda de
   evento, contrato de atributos) e declara a diferença em `scripts/thesis/protocol.py`.
3. **Sem vazamento na HPO.** Cada dobra walk-forward reconstrói imputação, defasagens causais de
   PM10 e atributos a partir do CSV bruto usando **só** dados até o fim do treino da dobra
   (`src/data/thesis_dataset.py`, `training.hpo_fold_specific_imputation=true`).
4. **Holdout confirmatório.** O split é por datas: treino até 2019-10-21 14:30, validação até
   2020-05-27 06:30 (idênticos às campanhas anteriores) e teste a partir daí, **incluindo
   2021–2023**. Os resultados são reportados por período: *teste histórico* (jun–dez/2020, já
   consultado durante o desenvolvimento) e *holdout* (2021–2023, nunca consultado pelo modelo
   novo).
5. **Tudo rastreável.** `manifest.json` registra commit (e se a árvore estava suja), versões e
   configuração; cada execução grava `summary.json` com sementes, hiperparâmetros, hash do
   dataset e do CSV bruto.

## 2. O que é igual para todos e o que muda

Igual (ver `IDENTICAL_FOR_ALL` em `scripts/thesis/protocol.py`):

| Item | Definição |
| --- | --- |
| Tarefa | 48 h de histórico → 24 h de horizonte, estação Sapo |
| Imputação | Linear no treino; propagação do último estado depois do corte; refeita por dobra na HPO |
| Normalização | z-score com estatísticas do treino |
| Alvo em perda e métricas | Somente medições observadas de PM2,5 |
| HPO | 24 tentativas × 3 dobras walk-forward × até 18 épocas (redes) / 24 tentativas × 3 dobras (XGBoost) |
| Passo das janelas | 4 na HPO, 2 no treino final, 1 na avaliação |
| Treino final | AdamW, 3 épocas de aquecimento + cosseno, até 40 épocas, paciência 8, seleção por MAE de validação |
| Sementes | 42, 7, 21, 123 na comparação principal; 42, 7, 21 nas ablações e fatores |

Muda por caso (`differences_table()`):

| Eixo | Valores |
| --- | --- |
| Arquitetura | LSTM direta, LSTM recursiva, Seq2Seq básico, Seq2Seq com atenção (canônico), Seq2Seq com atenção (novo), XGBoost |
| Perda (fator) | Huber (padrão) × L1 ponderada por regime — aplicada a **todas** as redes |
| Aprendizado residual sazonal | desligado (padrão); ligado como fator em LSTM direta e Seq2Seq novo |
| Perda auxiliar de evento | desligada (padrão); ligada como fator no Seq2Seq novo |
| Peças do Seq2Seq novo | reinício por horizonte, sem input feeding, consulta ao horizonte, faixas de defasagem: ablação uma a uma |
| Contrato de atributos | completo × PM10 só no histórico × só PM2,5 e tempo (HPO próprio por contrato) |

Diferenças que **não** podem ser igualadas (e por quê):

* **XGBoost** não tem épocas, agenda de LR nem paciência por época; usa parada antecipada
  nativa. Sua perda é `reg:absoluteerror` (consistente com o MAE). Não aceita a perda
  ponderada por regime. É treinado como 24 modelos (um por horizonte, estratégia direta de Taieb et al.,
  2012), cada um com todas as janelas cujo alvo naquele horizonte foi observado (mesma regra de máscara
  das redes; o multi-saída anterior descartava ~70% das janelas e estourava a GPU). Ridge idem.
* **LSTM recursiva** realimenta a própria previsão; por isso não tem a versão com resíduo.
* Os hiperparâmetros dos casos `__wl1`, `__huber_res` e demais fatores **reaproveitam** os da HPO
  do caso Huber da mesma arquitetura (mudam só o fator estudado); isso isola o efeito do fator,
  mas pode subestimar o potencial de cada variante.

## 3. Como executar

```bash
# 0) plano e validação (sem treinar)
python -m scripts.thesis.run_protocol plan

# 1) datasets por contrato (hash e período registrados)
python -m scripts.thesis.run_protocol datasets

# 2) HPO walk-forward (orçamento igual) e treino final com 4 sementes
python -m scripts.thesis.run_protocol hpo   --group primary
python -m scripts.thesis.run_protocol final --group primary
python -m scripts.thesis.run_protocol final --group loss extras design_ablation
python -m scripts.thesis.run_protocol all   --group pm10_ablation      # HPO próprio por contrato

# 3) referências: previsores ingênuos e Ridge
python -m scripts.thesis.run_protocol baselines

# 4) tabelas, testes estatísticos e LaTeX
python -m scripts.thesis.analyze
python -m scripts.thesis.attention_counterfactual --case seq2seq_attention_new__huber
```

Teste rápido de fumaça (não mistura com os resultados oficiais):

```bash
THESIS_OUTPUT_DIR=/tmp/thesis_smoke python -m scripts.thesis.run_protocol all --group primary --smoke
```

Tudo é idempotente: reexecutar retoma de onde parou (`--no-skip-existing` força refazer).
A saída fica em `runtime/reports/thesis_protocol/` (`hpo/`, `runs/`, `checkpoints/`, `tables/`,
`manifest.json`). Congele o commit (árvore limpa) antes da execução oficial e cite o hash no texto.

## 4. Métricas e inferência

* Pontuais: MAE, RMSE, R², MBE, **WAPE**, **sMAPE** e MAPE (esta última só como referência,
  pois o alvo é baixo e inteiro), por horizonte (H1, H6, H12, H24) e em cauda (≥25, ≥35, ≥50).
* Amplitude: razão de desvios e percentis previstos.
* Eventos: corridas de horas consecutivas com PM2,5 ≥ limiar (35 e 25), MAE/viés/subestimação por
  evento e erro no pico.
* Dinâmica horária: correlação do nível, correlação das primeiras diferenças, acerto de direção.
* Inferência: bootstrap circular pareado em blocos de 168 h sobre estatísticas por origem
  (Politis e Romano, 1992), teste de Diebold-Mariano (Diebold e Mariano, 1995; Harvey et al., 1997),
  bootstrap sobre eventos, ensemble de sementes (Lakshminarayanan et al., 2017).
* Referências pré-especificadas: `lstm_direct__huber` (vencedor da campanha anterior) e a média
  móvel de 24 h (melhor previsor ingênuo).

## 5. Limitações conhecidas

* Estação única; 2023 quase não tem eventos ≥ 35 (poucos eventos no holdout).
* O teste histórico (jun–dez/2020) foi consultado nas campanhas anteriores; só o holdout é confirmatório.
* A validação (2019-10 a 2020-05) tem ~32% de PM2,5 ausente e uma lacuna de 48 dias preenchida
  por propagação; o script `analyze` reporta a fração de horas com entrada "velha".
* Os pesos da perda ponderada e o limiar de 35 µg/m³ são decisões de projeto (a Resolução
  CONAMA nº 491/2018 fixava o padrão intermediário PI-3 em 37 µg/m³ para 24 h; ela foi
  revogada pela Resolução CONAMA nº 506/2024 — confirmar os valores vigentes antes de citar).
