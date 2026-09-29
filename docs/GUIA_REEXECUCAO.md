# Guia de reexecução do protocolo (passo a passo)

Ordem recomendada para gerar os resultados finais do TCC. Todos os comandos rodam na raiz do
repositório `TCC-wsl`, com o ambiente virtual ativo (`source .venv/bin/activate`).

## 0. Antes de começar

1. **Congele o código.** Faça `git commit` de todas as alterações. O executor recusa rodar com a
   árvore modificada (use `--allow-dirty` só para testes); o commit fica gravado em
   `runtime/reports/thesis_protocol/manifest.json`.
2. Confirme que os dados brutos existem em `data/OUTRAS_USINAS/consolidado-conceicao-do-mato-dentro-sapo.csv`.
3. Rode os testes: `.venv/bin/pytest -q` (tudo deve passar).
4. Valide o plano: `python -m scripts.thesis.run_protocol plan --group primary loss extras design_ablation pm10_ablation`.
5. (Opcional, ~30 min) teste de fumaça sem tocar nos resultados oficiais:
   `THESIS_OUTPUT_DIR=/tmp/thesis_smoke python -m scripts.thesis.run_protocol all --group primary --smoke`.

## 1. Execução (retomável: se cair, rode o mesmo comando de novo)

```bash
# 1) comparação principal: HPO de cada arquitetura + 4 sementes de cada modelo
python -m scripts.thesis.run_protocol all --group primary

# 2) referências: previsores ingênuos e Ridge
python -m scripts.thesis.run_protocol baselines

# 3) fatores: perda ponderada em todas as arquiteturas, resíduo, perda de evento, ablação do desenho
python -m scripts.thesis.run_protocol final --group loss extras design_ablation

# 4) ablação do contrato de PM10 (HPO próprio por contrato)
python -m scripts.thesis.run_protocol all --group pm10_ablation
```

Cada etapa é idempotente (`--no-skip-existing` força refazer). Use `nohup ... &` para deixar rodando.
A GPU é usada pelas redes e pelo XGBoost; rode uma etapa por vez.

Medição de referência (GPU local, 1 semente, 3 épocas, passo 2, incluindo carga de dados e avaliação):
LSTM direta 68 s, Seq2Seq novo 81 s, XGBoost 31 s. Um treino final de até 40 épocas fica, portanto, na
ordem de minutos por semente; o custo dominante é a HPO (24 tentativas × 3 dobras por arquitetura).
Estime o total com `plan` e não trate estes números como garantia.

Observações de custo: o XGBoost multi-saída é o modelo mais lento (roda em GPU com retorno automático
para CPU); `python -m scripts.thesis.run_protocol plan` mostra quantas HPOs e treinos finais existem.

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
