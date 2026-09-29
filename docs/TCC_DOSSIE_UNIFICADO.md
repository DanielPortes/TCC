# Dossiê do TCC PM2,5

Atualizado em 2026-09-28. Este arquivo resume o estado **atual** do projeto e preserva, ao final,
o histórico das auditorias anteriores. O protocolo oficial está em `docs/PROTOCOLO_EXPERIMENTAL.md`.

## A. Escopo oficial atual

- problema: previsão pontual horária de `PM2.5` na estação **Sapo** (Conceição do Mato Dentro, MG), dados FEAM
- tarefa: 48 h de histórico → 24 h de horizonte
- dados brutos: 2017-01-01 a 2023-12-31 (o pipeline antigo cortava em 2020-12-31 por configuração)
- split por datas: treino até 2019-10-21 14:30, validação até 2020-05-27 06:30, teste depois
  (teste histórico jun–dez/2020 + **holdout 2021–2023**)
- modelos: LSTM direta, LSTM recursiva, Seq2Seq básico, Seq2Seq com atenção (canônico e novo), XGBoost;
  referências: previsores ingênuos e Ridge
- execução: `scripts/thesis/` (ver README e `docs/PROTOCOLO_EXPERIMENTAL.md`)

## B. O que mudou em relação às campanhas anteriores (auditoria de 2026-09-28)

| Problema encontrado | Correção |
| --- | --- |
| Modelos treinados com protocolos diferentes (passo 4 × 2, 36 × 48 épocas, Huber × L1 ponderada, resíduo sazonal só no Seq2Seq, XGBoost com 4 tentativas de HPO) | Protocolo único (`configs/thesis_protocol.yaml`) + casos que mudam um fator por vez + fatorial perda × arquitetura |
| Variante do Seq2Seq escolhida olhando o teste | Holdout 2021–2023 e relato por período; ablação de cada peça do desenho |
| HPO imputava a série inteira antes das dobras | Dataset reconstruído do CSV bruto dentro de cada dobra (`src/data/thesis_dataset.py`) |
| Sem testes de significância no código | Bootstrap circular pareado em blocos, Diebold-Mariano, bootstrap por evento (`src/evaluation/stats.py`) |
| Resultados citados sem script reprodutível | `scripts/thesis/analyze.py` gera todas as tabelas (CSV e LaTeX) |
| Somente MAPE percentual | WAPE e sMAPE adicionados (`src/evaluation/metrics.py`, treino DL e XGBoost) |
| Amostrador TPE sem semente | `TPESampler(seed=...)` |
| Cabeça de desvio-padrão nunca treinada (`gaussian_nll_weight=0`) | Documentada como não usada; não entra nas conclusões |
| Ridge fora da tabela principal | Ridge e ingênuos avaliados nos mesmos pares e testados estatisticamente |
| Documentação desatualizada (`AGENTS.md`, este dossiê) | Atualizados |

## C. Fatos de dados úteis

- PM2,5 do Sapo: média ~11 µg/m³, valores inteiros (mínimo 1), ~19% ausentes no recorte 2017–2020.
- A média anual varia muito (6,9 em 2018; 16,5 em 2019; 6,0 em 2023) — cautela ao falar em "regime" estável.
- 2023 quase não tem eventos ≥ 35: a análise de cauda no holdout tem poucos eventos.
- A validação tem ~32% de PM2,5 ausente e uma lacuna de 48 dias preenchida por propagação.

---

# Histórico (escopo anterior: Ibirité — Piratininga e Cascata)

As seções abaixo documentam a auditoria de abril/2026 sobre o escopo antigo. Não descrevem o
trabalho atual e são mantidas apenas por rastreabilidade.

## 1. Como ler este documento

Este TCC hoje tem duas camadas que precisam ficar separadas:

- camada historica: estudos, intuicoes, probes e aprendizados acumulados ao longo do projeto
- camada oficial atual: aquilo que o codigo reproduz hoje e que pode sustentar a conclusao final

O erro mais comum no repositorio era misturar essas duas camadas. Este dossie unifica as duas, mas sempre deixando explicito o que e historico e o que e oficial.

## 2. Escopo oficial atual do TCC

O repositorio `TCC-wsl` e a fonte de verdade atual. O relatorio em `../TCC-RELATORIO` preserva uma fase anterior do trabalho, mas nao define mais, sozinho, o estado metodologico oficial.

### 2.1 Nucleo oficial atual

- problema: previsao probabilistica horaria de `PM2.5`
- estacoes centrais: `Piratininga` e `Cascata`
- periodo oficial: `2016-01-01 00:00:00` ate `2020-12-31 23:00:00`
- tarefa principal: `48 -> 24`
- modelos centrais: `lstm_direct`, `lstm_recursive`, `seq2seq_attention`
- comparacao oficial: ablation sequencial em `scripts/ablation/run_tcc_ablation.py`
- criterio teorico de escolha: `val/selection_score`, nunca metricas de teste

### 2.2 O que nao define mais o escopo

- narrativa antiga M0-M4 como eixo principal
- SAITS como imputacao central do trabalho
- comparacoes amplas com modelos hoje fora do core
- campanhas auxiliares, probes e experimentos laterais usados como se fossem a linha oficial

## 3. O que foi estudado antes e continua valido

Mesmo que o escopo oficial tenha mudado, os aprendizados abaixo continuam corretos e precisam permanecer no texto final do TCC.

### 3.1 Dados e regime do problema

- a serie tem sazonalidade diaria e anual
- o alvo tem autocorrelacao relevante
- picos existem, mas sao raros
- ha lacunas suficientes para tornar imputacao inevitavel
- o regime futuro nao replica perfeitamente o regime visto no treino

### 3.2 Split temporal

- split sozinho nao resolve o problema central
- mesmo assim, split bem desenhado reduz drift artificial
- abordagens com janelas fixas de validacao e teste foram historicamente mais defensaveis que corte percentual cego

### 3.3 Gargalo de modelagem

- o gargalo dominante nao era ausencia de sinal no dado
- o gargalo dominante era compressao de amplitude
- o modelo tende a suavizar demais a serie
- aumentar complexidade da rede sozinho nao resolve esse problema

### 3.4 Trade-off estrutural

- configuracoes mais suaves costumam melhorar erro global
- configuracoes mais agressivas para pico costumam piorar MAE/RMSE globais
- nao apareceu um modelo estavel dominante em todas as metricas ao mesmo tempo

### 3.5 Probes com decoder mais informado

- quando o decoder recebe mais informacao futura relevante, a amplitude melhora
- isso mostra que o problema nao e incapacidade absoluta de aprender
- mas esse ganho so pode sustentar resultado principal se as variaveis forem defensaveis em inferencia causal

## 4. Base oficial de dados apos a limpeza

`data/` foi reduzido para manter apenas a fonte consolidada do nucleo atual:

- `data/ibirite/bruto_consolidado.csv`
- `data/ibirite/estacoes/cascata_consolidado.csv`
- `data/ibirite/estacoes/piratininga_consolidado.csv`

O `default_source` oficial esta em `configs/data_source/default_source.yaml` e aponta para essa arvore.

Consequencia metodologica:

- o repositorio agora guarda a fonte oficial
- datasets processados precisam ser regenerados de forma rastreavel
- isso reduz ambiguidade sobre qual dado e o dado "real" do TCC

## 5. Auditoria quantitativa consolidada dos dados

Os numeros abaixo vieram da auditoria local sobre os dados oficiais e sobre o dataset processado historicamente usado nas runs centrais.

### 5.1 Janela oficial 2016-2020

- bruto oficial amplo: `43.848` timestamps horarios no recorte `2016-01-01 00:30:00` ate `2020-12-31 23:30:00`
- o artefato processado historico central das runs tinha `87.646` linhas, ou `43.823` por estacao, no recorte `2016-01-02 00:30:00` ate `2020-12-31 22:30:00`

### 5.2 Missing e qualidade basica

`PM2.5` no recorte 2016-2020:

- `Cascata`: `16,7%` missing
- `Piratininga`: `14,1%` missing

Observacao critica:

- `Pressao Atmosferica` esta `100%` ausente nas duas estacoes no periodo oficial

### 5.3 Gaps longos de PM2.5

`Cascata`:

- `2.625` gaps
- gap maximo: `149h`
- percentil 95 dos gaps: `7h`
- gaps `>= 24h`: `38`
- gaps `>= 72h`: `4`

`Piratininga`:

- `2.448` gaps
- gap maximo: `163h`
- percentil 95 dos gaps: `5h`
- gaps `>= 24h`: `26`
- gaps `>= 72h`: `10`

### 5.4 Raridade de pico

No dataset processado historico auditado:

- `PM2.5 > 35`: `1.184 / 87.646`, ou `1,35%` dos pontos
- `Cascata`: `796` picos `> 35`
- `Piratininga`: `388` picos `> 35`

Isso explica parte da tendencia do modelo a aprender a media e errar os extremos.

### 5.5 Exposicao a picos por janela `48 -> 24`

No mesmo dataset processado historico:

- treino: `61.212` janelas, `11,72%` com algum pico `> 35`
- validacao: `13.004` janelas, `14,38%` com algum pico `> 35`
- teste: `13.004` janelas, `20,16%` com algum pico `> 35`

Interpretacao:

- o futuro usado para avaliar o modelo e mais hostil para picos do que o treino
- isso e realista, mas tambem aumenta a chance de o modelo parecer excessivamente conservador

### 5.6 Autocorrelacao

`Cascata`:

- `acf1 = 0,759`
- `acf24 = 0,466`
- `acf48 = 0,348`
- `acf168 = 0,251`

`Piratininga`:

- `acf1 = 0,662`
- `acf24 = 0,352`
- `acf48 = 0,253`
- `acf168 = 0,176`

Conclusao:

- existe persistencia temporal relevante
- nao ha justificativa para concluir que o problema "nao tem sinal"

## 6. Auditoria atual do codigo e da pipeline

Esta secao registra o estado do codigo apos a limpeza aplicada em `2026-04-12`.

### 6.1 Imputacao e fronteira temporal

Status atual verificado:

- `pipelines/tasks/data_tasks.py` agora exige ou infere `end_training_date` antes da imputacao
- o bloco futuro e transformado sem entrar no `fit` do imputador
- em `src/data/imputation.py`, o futuro de `linear` e `ffill` e seeded pelo ultimo estado do treino e segue apenas para frente
- os testes de integridade de imputacao e leakage passaram

Leitura metodologica:

- o problema antigo de leakage entre treino e futuro nao descreve mais o codigo atual
- para o nucleo oficial do TCC, a comparacao entre `linear`, `knn` e `iterative_rf` voltou a ser defensavel

### 6.2 Selecao do campeao

Status atual verificado:

- o trainer passou a calcular `val/peak35_mae`, `val/peak35_mbe` e `val/selection_score` no proprio `BaseLightningModule`
- HPO, early stopping e checkpoint final agora podem monitorar `val/selection_score` de ponta a ponta
- `configs/base_config.yaml` foi alinhado para usar `monitor_metric_hpo` e `monitor_metric_final` com `val/selection_score`

Leitura metodologica:

- o criterio teorico do TCC agora esta refletido no treino e na selecao
- a escolha do campeao deixa de depender apenas de `val/loss`

### 6.3 Propagacao de estado na ablation

Status atual verificado:

- `pipelines/utils/mlflow_runs.py` passou a priorizar os parametros reais da run vencedora ao extrair `canonical_state`
- os testes de MLflow e da ablation cobrem esse comportamento

Leitura metodologica:

- o orquestrador volta a carregar o estado vencedor real entre as etapas
- o resumo salvo em `runtime/reports/ablation/<run_id>.json` volta a ser interpretavel como cadeia sequencial de vencedores

### 6.4 Alinhamento do escopo oficial

Correcoes aplicadas no codigo/config:

- `configs/base_config.yaml` agora usa `seq_len_24h` por padrao
- `configs/period/consolidated.yaml` e `configs/data_source/default_source.yaml` foram realinhados para `2016-01-01 00:00:00` ate `2020-12-31 23:00:00`
- `configs/ablation_new/step5_champion.yaml` foi corrigido para `seq_len_24h`
- os wrappers em `scripts/ablation/` passaram a chamar o orquestrador oficial, em vez de disparar configs isoladas

Leitura metodologica:

- o repositorio reduz a chance de voltar acidentalmente para o escopo antigo (`12h`, `72h`, ou execucao por config solta)

### 6.5 Testes locais

Resultado da auditoria local:

- suite completa: `48 passed`
- leakage e imputacao: aprovados
- guardrails de ablation: aprovados
- trainer/HPO/callbacks/MLflow: aprovados

## 7. O que permanece valido sobre os modelos

Mesmo com os reparos estruturais, a leitura substantiva do problema nao mudou:

- picos continuam raros
- o trade-off entre erro global e fidelidade de pico continua sendo o gargalo central
- `seq2seq_attention` continua a familia central do trabalho
- a comparacao oficial entre `lstm_direct`, `lstm_recursive` e `seq2seq_attention` permanece o nucleo do argumento

## 8. Conclusao tecnica apos a limpeza

### 8.1 O que pode ser afirmado com seguranca

- o nucleo metodologico atual do TCC esta coerente no codigo versionado
- o recorte oficial `2016-2020` e a tarefa `48 -> 24` estao novamente refletidos nas configs principais
- o criterio `val/selection_score` agora faz parte do treino e da selecao, nao apenas do discurso
- nao encontrei, nesta auditoria local, outro problema persistente no core do pipeline com o mesmo peso metodologico dos defeitos antigos

### 8.2 Limites honestos desta verificacao

- esta auditoria validou codigo, configs e testes locais
- eu nao rerodei uma campanha longa completa no MLflow para substituir os resultados historicos
- portanto, a afirmacao correta e: o metodo atual esta travado de forma muito mais limpa, mas o campeao factual ainda deve ser lido das runs/summary quando a campanha oficial final for executada

## 9. Estrutura oficial minimizada

### 9.1 `docs/`

- apenas este arquivo deve permanecer como memoria ativa
- auditorias geradas automaticamente e markdowns intermediarios devem ser tratados como descartaveis quando ja estiverem incorporados aqui

### 9.2 `data/`

- `data/ibirite/bruto_consolidado.csv`
- `data/ibirite/estacoes/cascata_consolidado.csv`
- `data/ibirite/estacoes/piratininga_consolidado.csv`

### 9.3 `configs/`

- o conjunto minimo que sustenta o nucleo oficial atual do TCC

## 10. Fechamento

O argumento final do TCC deve se apoiar em tres coisas:

- um recorte oficial travado e realmente executado
- uma ablacao sequencial coerente de ponta a ponta
- uma separacao explicita entre historico do projeto e pipeline oficial atual

Esse passa a ser o estado defensavel do repositorio depois da limpeza.
