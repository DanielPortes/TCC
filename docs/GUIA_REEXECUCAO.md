# Guia de reexecução do protocolo (passo a passo)

Ordem recomendada para gerar os resultados finais do TCC. Todos os comandos rodam na raiz do
repositório `TCC-wsl`, com o ambiente virtual ativo (`source .venv/bin/activate`).

## 0. Antes de começar

1. **Congele o código.** Faça `git commit` de todas as alterações. O executor recusa rodar com a
   árvore modificada (use `--allow-dirty` só para testes); o commit fica gravado em
   `runtime/reports/thesis_protocol/manifest.json`.
2. Confirme que os dados brutos existem em `data/OUTRAS_USINAS/consolidado-conceicao-do-mato-dentro-sapo.csv`.
3. Rode os testes: `.venv/bin/pytest -q` (tudo deve passar).
4. Valide o plano: `python -m scripts.thesis.run_protocol plan`.
5. (Opcional, ~30 min) teste de fumaça sem tocar nos resultados oficiais:
   `THESIS_OUTPUT_DIR=/tmp/thesis_smoke python -m scripts.thesis.run_protocol all --group primary --smoke`.

## 1. Execução (retomável: se cair, rode o mesmo comando de novo)

**Atalho:** `bash scripts/thesis/run_all.sh [--lanes 2]` executa todas as etapas abaixo, na ordem, e pausa depois da
sensibilidade da janela para você ler `tables/janela_validacao.csv`. Opções: `--from N` (retoma na etapa N),
`--no-pause`, `--with-hpo-check`; `LATEX_DIR=../TCC-RELATORIO/tex/tabelas` copia as tabelas ao final;
`RUN_FLAGS=--allow-dirty` só para testes. Ensaio completo com orçamento mínimo (não mistura com o oficial):
`THESIS_OUTPUT_DIR=/tmp/thesis_smoke bash scripts/thesis/run_all.sh --smoke --no-pause --with-hpo-check`.
Os comandos individuais seguem abaixo.

```bash
# 0) ANTES DE TUDO (define se a janela de 48 h fica): HPO só de LSTM direta e XGBoost, treino final
#    desses dois casos e das janelas alternativas. Leia `tables/janela_validacao` (MAE de validação).
python -m scripts.thesis.run_protocol all --case lstm_direct__huber xgboost__absolute
python -m scripts.thesis.run_protocol final --group window
python -m scripts.thesis.analyze          # gera janela_validacao.csv/.tex
#    Se outra janela vencer com folga na validação, mude experiment.in_seq_len em
#    configs/thesis_protocol.yaml, incremente PROTOCOL_VERSION em protocol.py e recomece.

# 1) comparação principal: HPO de cada arquitetura + 4 sementes de cada modelo
python -m scripts.thesis.run_protocol all --group primary

# 3) referências: previsores ingênuos e Ridge
python -m scripts.thesis.run_protocol baselines

# 4) fatores: perda ponderada em todas as arquiteturas, resíduo, perda de evento, ablação do desenho
python -m scripts.thesis.run_protocol final --group loss extras design_ablation

# 5) ablação do contrato de PM10 (HPO próprio por contrato)
python -m scripts.thesis.run_protocol all --group pm10_ablation

# 6) (opcional, por último) HPO própria para a L1 ponderada em duas arquiteturas: mede o viés de
#    reaproveitar os hiperparâmetros do Huber nos casos de fator (tabela `verificacao_hpo_*`)
python -m scripts.thesis.run_protocol all --group hpo_check
```

Cada etapa é idempotente (`--no-skip-existing` força refazer). Use `nohup ... &` para deixar rodando.
A GPU é usada pelas redes e pelo XGBoost; rode uma etapa por vez. Sementes: 4 no grupo `primary`,
3 nos demais (`protocol.seeds_secondary`).

Custo (estimativa; GPU RTX 3070 de 8 GB): a HPO de cada rede leva de 3 a 4 h com poda; o XGBoost por
horizonte (24 modelos por tentativa) leva de 1,5 a 2,5 h; cada treino final de rede leva de 10 a 15 min
por semente. `python -m scripts.thesis.run_protocol plan` lista 10 HPOs e 93 treinos finais, da ordem de
um dia e meio de GPU. Medição de referência (1 semente, 3 épocas, passo 2, com carga e avaliação): LSTM
direta 68 s, Seq2Seq novo 81 s. Não trate estes números como garantia.

XGBoost: nunca cai para a CPU. Uma tentativa que esgote a memória da GPU é podada e contada em
`hpo/xgboost__*.json` (`n_trials_gpu_oom`); no pior caso do espaço de busca o pico medido foi ~1,4 GB
(de 8 GB). Nas redes, `hpo/*.json` registra as tentativas podadas e a época mediana da poda (o Hyperband
só poda depois do aquecimento de 3 épocas: `optimization.pruner_min_resource=4`).

### Paralelismo (medido nesta máquina: RTX 3070 8 GB, 16 CPUs, 19 GB de RAM)

Ensaio com o Seq2Seq (o mais pesado), 4 épocas por treino:

| Processos simultâneos | Tempo de cada um | Ganho de vazão | Pico de GPU |
| --- | --- | --- | --- |
| 1 | 83 s | 1,0× | ~1,5 GB |
| 2 | 89–91 s | 1,85× | 4,5 GB |
| 3 | ~103 s | 2,4× | 7,2 GB de 8 GB (sem folga) |
| 4 | > 10 min (abortado) | — | 7,5 GB, GPU a 100%: memória esgotada |

* Use `--lanes 2` (teto seguro). A maior rede do espaço de busca (Seq2Seq com 3 camadas, 160/192 unidades)
  usa ~2,9 GB de GPU por processo: 2 faixas = ~5,9 GB cabem em 8 GB; 3 faixas = ~8,9 GB não cabem. Por isso
  `--lanes 3` só funciona com `ALLOW_LANES3=1` (o ensaio de 3 faixas usou redes pequenas). Nunca 4 ou mais.
  Se aparecer `CUDA out of memory` ou a velocidade cair muito, reduza as faixas e rode de novo (as etapas retomam).
* O XGBoost usa 14 threads de CPU; junto com uma rede, a rede quase não muda (+3%), mas o XGBoost fica
  ~2,7× mais lento. A soma ainda compensa (1,3×).
* As faixas usam diretórios de trabalho próprios em `<saída>/lanes/` (o código grava temporários relativos
  ao diretório atual; dois processos no mesmo diretório se sobrescrevem) e o mesmo `THESIS_OUTPUT_DIR`. A
  inicialização do MLflow tolera processos simultâneos. O manifesto é gravado só pelo processo principal.
* Só casos independentes rodam juntos; a HPO e o treino final de um caso ficam na mesma faixa. As etapas
  1, 4 e 8 e a construção dos conjuntos de dados rodam em um processo só.
* Ensaio completo com orçamento mínimo (todas as etapas, `--with-hpo-check`): 63 min em 1 processo e 39 min
  com `--lanes 3` (ensaio com redes pequenas), com resultados idênticos caso a caso (37 de 37 MAE iguais até 1e-6).
* Pior caso medido de um processo: Seq2Seq no máximo do espaço de busca 3,2 GB de GPU (86,9 s); LSTM de 320
  unidades e 3 camadas 2,5 GB (63,4 s).

## 2. Análise e texto

```bash
python -m scripts.thesis.analyze --latex-dir ../TCC-RELATORIO/tex/tabelas    # tabelas, testes, figuras
python -m scripts.thesis.attention_counterfactual --case seq2seq_attention_new__huber
python -m scripts.thesis.analyze --latex-dir ../TCC-RELATORIO/tex/tabelas    # de novo, para copiar a tabela de atenção
```

Depois compile o relatório (`latexmk -pdf main.tex`) e procure por `PREENCHER` no PDF: cada marca
vermelha é um trecho do Capítulo 5, do resumo ou da conclusão que deve ser escrito a partir das tabelas
geradas (não antecipe resultados). Atualize também o `MANIFESTO_EVIDENCIAS_TCC.md` (commit e hashes).

## 3. Como ler o que sai

| Arquivo | Conteúdo |
| --- | --- |
| `runtime/reports/thesis_protocol/tables/summary.md` | Todas as tabelas em texto simples |
| `.../tables/pareado_*.csv` | Diferença de MAE contra a referência, IC 95% e Diebold-Mariano |
| `.../tables/fatorial_perda_*.csv` | Efeito da perda por arquitetura |
| `.../tables/vitorias_*.csv` | Melhor modelo por critério e empates estatísticos |
| `.../tables/ablacao_*.csv` | Peças do Seq2Seq novo e contrato de PM10 |
| `.../runs/<caso>/seed_<n>/summary.json` | Métricas, hiperparâmetros e melhor época de cada execução |

Regra de leitura: só afirme que um modelo é melhor quando o veredito for "melhor" (IC sem zero); caso
contrário escreva "empate estatístico". O teste histórico já foi consultado; o holdout 2021–2023 é o
único período confirmatório.
