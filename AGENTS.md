# AGENTS.md

## Fonte de verdade do TCC
- Este diretório, `TCC-wsl`, é o pipeline experimental do TCC de previsão de PM2.5.
- A monografia está no diretório irmão `../TCC-RELATORIO`, mas o estado atual do TCC deve ser inferido primeiro do código.
- As fontes primárias para entender o TCC atual são:
  - `scripts/ablation/run_tcc_ablation.py`
  - `scripts/ablation/README.md`
  - `configs/ablation_new/*.yaml`
  - `configs/model/*.yaml`
  - `src/models/*.py`
  - `src/training/trainer.py`
  - `src/data/datasets.py`
  - `src/data/imputation.py`
- O relatório em LaTeX não representa mais, por si só, o escopo vigente, os objetivos operacionais nem o pipeline reproduzível do TCC.
- O relatório preserva uma fase anterior do trabalho. Ele pode ser usado como registro histórico e apoio narrativo, mas não como definição do escopo atual.

## Escopo antigo vs escopo atual
- Escopo antigo, ainda refletido em partes do relatório:
  - narrativa de estudo comparativo mais amplo entre modelos recorrentes e encoder-decoder
  - ênfase em imputação com SAITS
  - progressão textual M0-M4 como eixo principal da tese
  - trechos ainda alinhados a formulações e horizontes antigos, incluindo passagens em torno de 12h
- Escopo atual, que deve ser tratado como oficial no código:
  - ablação automatizada sequencial em `scripts/ablation/run_tcc_ablation.py`
  - tarefa principal fixa `48 -> 24` em `seq_len_24h`
  - período oficial `2016-01-01` até `2020-12-31`
  - seleção de campeão por `val/selection_score`
  - foco no núcleo de comparação entre `lstm_direct`, `lstm_recursive` e `seq2seq_attention`
  - refinamento final do campeão via `step5_champion`
- Em qualquer documentação futura, revisão de texto, apresentação ou resposta técnica, deixe explícito quando algo pertencer ao escopo antigo do relatório e quando pertencer ao escopo atual do pipeline.

## Objetivo antigo vs objetivo atual
- Objetivo antigo, inferido do relatório:
  - demonstrar uma progressão metodológica ampla de modelos para previsão probabilística de PM2.5, começando em LSTMs de base e chegando a encoder-decoder com atenção e scheduled sampling
- Objetivo atual, inferido do código:
  - justificar, por ablação reproduzível, a configuração campeã do pipeline atual
  - isolar o impacto de aprendizado residual, imputação, conjunto de features e arquitetura
  - escolher o campeão por validação com critério alinhado a erro global e comportamento em picos

## Escopo técnico do TCC atual
- Problema central: previsão probabilística horária de concentração de PM2.5.
- Estações padrão do core do TCC: `Piratininga` e `Cascata`, em Ibirité/MG.
- Fonte de dados padrão: `configs/data_source/default_source.yaml`, apontando para `data/new_data/organized/Ibirité_*/*_consolidated.csv`.
- Variável alvo: `PM2.5`.
- Recorte temporal oficial do core automatizado:
  - `period=consolidated` em `configs/period/consolidated.yaml`
  - intervalo: `2016-01-01 00:00:00` até `2020-12-31 23:00:00`
- Tarefa principal fixada na ablação:
  - `experiment=seq_len_24h`
  - `in_seq_len=48`
  - `out_seq_len=24`

## O que realmente define o TCC hoje
- O coração metodológico do TCC atual é a ablação automatizada em `scripts/ablation/run_tcc_ablation.py`.
- O orquestrador executa as etapas em sequência e carrega o estado vencedor de uma etapa para a seguinte.
- A seleção do vencedor é feita por `val/selection_score`, nunca por métricas de teste.
- As runs são rastreadas com tags como `ablation_run_id`, `ablation_batch_id` e `ablation_step`.
- O resumo consolidado da rodada fica em `runtime/reports/ablation/<run_id>.json`.

## Estado inicial e passos da ablação
- Estado inicial do orquestrador:
  - `model=seq2seq_attention`
  - `imputation=knn`
  - `feature_set=fs_lag`
  - `experiment=seq_len_24h`
  - `period=consolidated`
  - `loss_type=regime_asymmetric_huber`
  - `log_target=false`
  - `residual_learning=true`
- Passos do core atual:
  1. `step1_delta_impact`: compara `residual_learning=true/false`.
  2. `step2_imputation_impact`: compara `linear`, `knn` e `iterative_rf`.
  3. `step2_physics_impact`: compara `fs_base_meteo` vs `fs_physics`.
  4. `step3_architectures`: compara `lstm_direct`, `lstm_recursive` e `seq2seq_attention`.
  5. `step5_champion`: refina o campeão com combinações de `feature_set`, `log_target` e `loss`.
- `step0_min_lookback` e `step4_temporal_dynamics` existem, mas ficaram fora do fluxo principal da tese.

## Critério de seleção e treino
- `val/selection_score` é calculado em `src/models/base.py`.
- No `base_config`, o score usa por padrão:
  - `0.4 * val/loss`
  - `0.4 * peak35_mae`
  - `0.2 * abs(peak35_mbe)`
- O limiar principal de pico é `35.0`.
- O treino base também usa:
  - `ignore_imputed_target_for_loss=true`
  - `ignore_imputed_target_for_metrics=true`
  - `regime_sampling` para dar mais peso a janelas `moderate`, `peak` e `pre_peak`
  - `monitor_metric_hpo=val/selection_score`
  - `monitor_metric_final=val/selection_score`
- Existe baseline XGBoost, mas ele funciona como comparador externo. No core da ablação, etapas como delta e arquitetura podem desativá-lo.

## Imputação e cuidado com leakage
- A imputação atual do pipeline não usa SAITS.
- Os métodos implementados e usados na ablação são:
  - `linear`
  - `knn`
  - `iterative_rf`
- A lógica de imputação em `src/data/imputation.py` é causal:
  - faz `fit` apenas no bloco de treino
  - aplica `transform` no futuro
  - adiciona colunas de missingness `__miss`
- Portanto, quando falar do pipeline atual do TCC, trate a imputação clássica causal como a implementação reproduzível.

## Modelos realmente relevantes para o TCC
- `src/models/lstm_recursive.py`
  - baseline autoregressivo que prevê um passo por vez
  - reaproveita o último vetor de entrada e substitui o canal do alvo pela própria previsão anterior
- `src/models/lstm_direct.py`
  - baseline direto que resume a janela histórica e prevê o horizonte completo de uma vez
  - retorna média e desvio padrão por passo futuro
- `src/models/seq2seq_basic.py`
  - encoder-decoder sem atenção
  - suporta `residual_learning`
  - é importante para a narrativa clássica do relatório, mas não é o foco do `ablation_new` principal
- `src/models/seq2seq_attention.py`
  - é a família central do TCC atual
  - usa atenção aditiva estilo Bahdanau
  - suporta `scheduled_sampling`
  - suporta `residual_learning`
  - suporta encoder bidirecional
  - usa allowlists para controlar quais variáveis exógenas futuras entram no decoder
  - contém caminhos opcionais como `MoE` e `wide connection`, mas isso não define o core da ablação
- `src/models/seq2seq_attention_residual.py`
  - variante experimental com conexões residuais explícitas no encoder/decoder
  - existe em campanhas e quick-runs, mas não é o núcleo do `ablation_new`

## Modelos fora do escopo atual
- `autoformer`, `koslm`, `p_slstm` e quaisquer modelos equivalentes fora do núcleo acima não fazem mais parte do escopo vigente do TCC.
- Esses modelos representam testes antigos, tentativas temporárias ou experimentos laterais que não entram:
  - na ablação principal
  - na definição do campeão
  - no argumento metodológico central da tese atual
- Se esses nomes ainda aparecerem em arquivos antigos, trate-os como legado técnico e não como parte ativa do trabalho.
- Os diretórios externos `KOSLM/` e `P-sLSTM/`, quando presentes no worktree, também devem ser tratados como material legado fora do escopo do TCC atual.

## Observação importante sobre os feature sets
- `fs_lag` é mais rico do que o nome sugere.
- Em `configs/feature_set/fs_lag.yaml`, ele ativa:
  - features temporais
  - Fourier
  - lag de 24h
  - missingness features
  - physics features
  - causal meteorological proxies
- `fs_base_meteo` é um baseline bem mais simples.
- `fs_physics` também usa tempo, lag e físicas, mas sem o mesmo perfil de proxies causais de `fs_lag`.
- Logo, não trate `fs_lag` como "só lag".

## Divergências entre relatório e código
- O relatório em `../TCC-RELATORIO` ainda fala em:
  - imputação com SAITS
  - algumas passagens com horizonte de 12h
  - progressão M0-M4 com `seq2seq_basic` e `attention + scheduled sampling` como degraus explícitos
- O pipeline reproduzível atual em `TCC-wsl` está centrado em:
  - imputação causal `linear`/`knn`/`iterative_rf`
  - tarefa fixa `48 -> 24`
  - seleção por `val/selection_score`
  - ablação sequencial `step1`, `step2_imputation`, `step2_physics`, `step3`, `step5`
- Portanto, o relatório não deve mais ser tratado como definição vigente de escopo, objetivo experimental ou lista oficial de modelos do TCC.
- Quando escrever, revisar ou explicar o TCC, sempre diga se você está falando da monografia histórica ou do pipeline atual versionado.

## Regras práticas para futuros agentes
- Se a pergunta for "qual é o modelo campeão?", não assuma apenas pela config.
- O código indica que `seq2seq_attention` é a família principal candidata, mas o campeão factual deve ser lido no MLflow ou no JSON de resumo da ablação.
- Se a pergunta for sobre "o que embasa o TCC", priorize `scripts/ablation` e `configs/ablation_new`.
- Use `../TCC-RELATORIO` como apoio narrativo, não como única fonte do estado real do pipeline.
- Não use campanhas antigas ou experimentos de `impact_after_*` para resumir a tese principal sem avisar que são ramificações posteriores.

## Comandos úteis
- Subir a stack local: `make start-stack`
- Rodar uma config específica: `make run-config CONFIG=ablation_new/step3_architectures`
- Rodar a ablação completa: `.venv/bin/python scripts/ablation/run_tcc_ablation.py --step all`
- Validar a automação com versão leve: `.venv/bin/python scripts/ablation/run_tcc_ablation.py --step all --smoke`
- Rodar uma checagem rápida do pipeline: `make run-config CONFIG=smoke_test_config`
