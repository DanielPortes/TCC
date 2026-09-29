#!/usr/bin/env bash
# Executa o protocolo experimental inteiro, na ordem certa e com retomada (cada etapa e idempotente).
#
#   bash scripts/thesis/run_all.sh                       # execucao oficial (exige arvore git limpa)
#   bash scripts/thesis/run_all.sh --from 3              # retoma a partir da etapa 3
#   bash scripts/thesis/run_all.sh --no-pause            # nao para depois da sensibilidade da janela
#   bash scripts/thesis/run_all.sh --with-hpo-check      # inclui a verificacao opcional de HPO propria
#   THESIS_OUTPUT_DIR=/tmp/x bash scripts/thesis/run_all.sh --smoke --no-pause   # teste com orcamento minimo
#
# Etapas (ver docs/GUIA_REEXECUCAO.md):
#   1  HPO + treino final de lstm_direct__huber e xgboost__absolute (bases da janela)
#   2  sensibilidade da janela de entrada + tabela (PAUSA para voce ler `janela_validacao`)
#   3  comparacao principal (HPO das 6 arquiteturas + 4 sementes)
#   4  baselines (ingenuos e Ridge)
#   5  fatores: perda, residuo/evento e ablacao do desenho
#   6  ablacao do contrato de PM10 (HPO por contrato)
#   7  (opcional) HPO propria da L1 ponderada
#   8  contraprova da atencao + tabelas finais (LaTeX se LATEX_DIR estiver definido)
#
# Variaveis: PY (interpretador, padrao python), LATEX_DIR (destino das tabelas .tex), RUN_FLAGS (ex.: --allow-dirty).
set -euo pipefail

PY="${PY:-python}"
FROM=1
PAUSE=1
SMOKE=0
HPO_CHECK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --no-pause) PAUSE=0; shift ;;
    --smoke) SMOKE=1; shift ;;
    --with-hpo-check) HPO_CHECK=1; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "argumento desconhecido: $1" >&2; exit 2 ;;
  esac
done

FLAGS="${RUN_FLAGS:-}"
if [[ $SMOKE -eq 1 ]]; then
  FLAGS="$FLAGS --smoke"
  [[ -n "${THESIS_OUTPUT_DIR:-}" ]] || { echo "--smoke exige THESIS_OUTPUT_DIR (nao misture com os resultados oficiais)" >&2; exit 2; }
fi
OUT="${THESIS_OUTPUT_DIR:-runtime/reports/thesis_protocol}"
LOGS="$OUT/logs"
mkdir -p "$LOGS"

run() {  # run <etapa> <nome> <comando...>
  local stage="$1" name="$2"; shift 2
  if (( stage < FROM )); then echo "[pulada] etapa $stage: $name"; return 0; fi
  local log="$LOGS/etapa${stage}_${name}.log"
  echo "[$(date +%H:%M:%S)] etapa $stage: $name  (log: $log)"
  local start=$SECONDS
  set +e
  "$@" 2>&1 | tee "$log" | grep -E "^\[(hpo|final|baseline)\]|Traceback|Error"
  local status=${PIPESTATUS[0]}
  set -e
  if [[ $status -ne 0 ]]; then echo "FALHOU na etapa $stage ($name); veja $log. Rode de novo com --from $stage." >&2; exit 1; fi
  echo "[ok] etapa $stage em $(( (SECONDS - start) / 60 )) min"
}

P="$PY -m scripts.thesis.run_protocol"
ANALYZE="$PY -m scripts.thesis.analyze"
[[ $SMOKE -eq 1 ]] && ANALYZE="$ANALYZE --quick"
[[ -n "${LATEX_DIR:-}" ]] && ANALYZE="$ANALYZE --latex-dir $LATEX_DIR"

run 1 bases_janela   $P all --case lstm_direct__huber xgboost__absolute $FLAGS
run 2 janela         $P final --group window $FLAGS
run 2 tabela_janela  $ANALYZE
if (( FROM <= 2 && PAUSE == 1 )) && [[ -t 0 ]]; then
  echo
  echo ">>> Leia $OUT/tables/janela_validacao.csv (MAE de VALIDACAO por janela)."
  echo ">>> Se outra janela vencer com folga, PARE: mude experiment.in_seq_len em configs/thesis_protocol.yaml,"
  echo ">>> incremente PROTOCOL_VERSION em scripts/thesis/protocol.py, faca commit e recomece."
  read -r -p "Continuar com a janela de 48 h? [s/N] " answer
  [[ "$answer" =~ ^[sSyY]$ ]] || { echo "Interrompido por voce."; exit 0; }
fi
run 3 principal      $P all --group primary $FLAGS
run 4 baselines      $P baselines $FLAGS
run 5 fatores        $P final --group loss extras design_ablation $FLAGS
run 6 pm10           $P all --group pm10_ablation $FLAGS
if [[ $HPO_CHECK -eq 1 ]]; then run 7 hpo_check $P all --group hpo_check $FLAGS; fi
run 8 atencao        $PY -m scripts.thesis.attention_counterfactual --case seq2seq_attention_new__huber
run 8 analise        $ANALYZE
echo
echo "Concluido. Tabelas: $OUT/tables (resumo em summary.md). Depois: escreva os trechos PREENCHER do relatorio."
