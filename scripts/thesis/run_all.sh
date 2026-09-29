#!/usr/bin/env bash
# Executa o protocolo experimental inteiro, na ordem certa e com retomada (cada etapa e idempotente).
#
#   bash scripts/thesis/run_all.sh                       # execucao oficial (exige arvore git limpa), 1 processo
#   bash scripts/thesis/run_all.sh --lanes 2             # 2 treinos em paralelo (teto seguro nesta GPU de 8 GB)
#   bash scripts/thesis/run_all.sh --from 3              # retoma a partir da etapa 3
#   bash scripts/thesis/run_all.sh --no-pause            # nao para depois da sensibilidade da janela
#   bash scripts/thesis/run_all.sh --with-hpo-check      # inclui a verificacao opcional de HPO propria
#   THESIS_OUTPUT_DIR=/tmp/x bash scripts/thesis/run_all.sh --smoke --no-pause   # ensaio com orcamento minimo
#
# Etapas (ver docs/GUIA_REEXECUCAO.md):
#   1  HPO + treino final de lstm_direct__huber e xgboost__absolute (bases da janela)
#   2  sensibilidade da janela de entrada + tabela (PAUSA para voce ler `janela_validacao`)
#   3  comparacao principal (HPO das arquiteturas restantes + 4 sementes)
#   4  baselines (ingenuos e Ridge)
#   5  fatores: perda, residuo/evento e ablacao do desenho
#   6  ablacao do contrato de PM10 (HPO por contrato)
#   7  (opcional) HPO propria da L1 ponderada
#   8  contraprova da atencao + tabelas finais (LaTeX se LATEX_DIR estiver definido)
#
# Paralelismo (--lanes N, 1 ou 2; 3 com ALLOW_LANES3=1). Medido nesta maquina (RTX 3070 8 GB, 16 CPUs, Seq2Seq, 4 epocas):
#   1 processo 83 s | 2 processos ~90 s cada (1,85x) | 3 processos ~103 s cada (2,4x, 7,2 GB de GPU, sem folga)
#   | 4 processos: memoria da GPU esgotada, >10 min (inutilizavel). A maior rede possivel usa ~2,9 GB por
#   processo, entao o teto seguro e 2 faixas; 3 exige ALLOW_LANES3=1.
#   As faixas usam diretorios de trabalho proprios (o codigo grava arquivos temporarios relativos ao cwd) e
#   compartilham o mesmo THESIS_OUTPUT_DIR. So casos independentes rodam juntos; HPO e treino final de um
#   mesmo caso ficam na mesma faixa. Se as redes tiverem camadas maiores que as do ensaio, prefira --lanes 2.
#
# Sem terminal interativo (execucao em segundo plano) nao ha pausa: uma parada automatica (codigo 3) ocorre se a
# mesma janela alternativa reduzir o MAE de validacao em >= WINDOW_GATE_PCT (padrao 2) nos dois modelos.
# Variaveis: PY (interpretador, padrao python), LATEX_DIR (destino das tabelas .tex), RUN_FLAGS (ex.: --allow-dirty).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PY:-python}"
FROM=1
PAUSE=1
SMOKE=0
HPO_CHECK=0
LANES=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --lanes) LANES="$2"; shift 2 ;;
    --no-pause) PAUSE=0; shift ;;
    --smoke) SMOKE=1; shift ;;
    --with-hpo-check) HPO_CHECK=1; shift ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
    *) echo "argumento desconhecido: $1" >&2; exit 2 ;;
  esac
done
# Pior caso medido (maior rede do espaco de busca): ~2,9 GB de GPU por processo. 2 faixas = ~5,9 GB (cabe em 8 GB);
# 3 faixas = ~8,9 GB (nao cabe). 3 so com ALLOW_LANES3=1, por sua conta (vale para GPU com >= 12 GB ou redes pequenas).
if [[ "${ALLOW_LANES3:-0}" == 1 ]]; then MAXL=3; else MAXL=2; fi
[[ "$LANES" =~ ^[123]$ ]] && (( LANES <= MAXL )) || { echo "--lanes deve ser 1 ou 2 (3 exige ALLOW_LANES3=1; 4 ou mais esgota a GPU de 8 GB)" >&2; exit 2; }

FLAGS="${RUN_FLAGS:-}"
if [[ $SMOKE -eq 1 ]]; then
  FLAGS="$FLAGS --smoke"
  [[ -n "${THESIS_OUTPUT_DIR:-}" ]] || { echo "--smoke exige THESIS_OUTPUT_DIR (nao misture com os resultados oficiais)" >&2; exit 2; }
fi
# caminhos absolutos: as faixas mudam de diretorio de trabalho
if [[ -n "${THESIS_OUTPUT_DIR:-}" ]]; then export THESIS_OUTPUT_DIR="$(realpath -m "$THESIS_OUTPUT_DIR")"; fi
export THESIS_DATA_ROOT="$(realpath -m "${THESIS_DATA_ROOT:-$REPO/data}")"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO"
OUT="${THESIS_OUTPUT_DIR:-$REPO/runtime/reports/thesis_protocol}"
LOGS="$OUT/logs"
mkdir -p "$LOGS"

P="$PY -m scripts.thesis.run_protocol"
ANALYZE="$PY -m scripts.thesis.analyze"
[[ $SMOKE -eq 1 ]] && ANALYZE="$ANALYZE --quick"
[[ -n "${LATEX_DIR:-}" ]] && ANALYZE="$ANALYZE --latex-dir $LATEX_DIR"

FILTER='^\[(hpo|final|baseline)\]|Traceback|Error'

run() {  # run <etapa> <nome> <comando...>   (um processo)
  local stage="$1" name="$2"; shift 2
  if (( stage < FROM )); then echo "[pulada] etapa $stage: $name"; return 0; fi
  local log="$LOGS/etapa${stage}_${name}.log"
  echo "[$(date +%H:%M:%S)] etapa $stage: $name  (log: $log)"
  local start=$SECONDS
  set +e
  "$@" 2>&1 | tee "$log" | grep -E "$FILTER"
  local status=${PIPESTATUS[0]}
  set -e
  if [[ $status -ne 0 ]]; then echo "FALHOU na etapa $stage ($name); veja $log. Rode de novo com --from $stage." >&2; exit 1; fi
  echo "[ok] etapa $stage em $(( (SECONDS - start) / 60 )) min"
}

cases_of() {  # nomes dos casos de grupos do protocolo, sem os ja executados em outra etapa
  $PY -c "
import sys
from scripts.thesis import protocol as P
skip = set(sys.argv[2].split(',')) if len(sys.argv) > 2 and sys.argv[2] else set()
print(' '.join(c.name for c in P.select_cases(groups=sys.argv[1].split(',')) if c.name not in skip))" "$1" "${2:-}"
}

lanes_run() {  # lanes_run <etapa> <nome> <so_final:0|1> <casos...>: distribui os casos entre as faixas
  local stage="$1" name="$2" only_final="$3"; shift 3
  local cases=("$@")
  if (( stage < FROM )); then echo "[pulada] etapa $stage: $name"; return 0; fi
  local n=$LANES; (( n > ${#cases[@]} )) && n=${#cases[@]}
  if (( n <= 1 )); then
    if [[ $only_final -eq 1 ]]; then run "$stage" "$name" $P final --case "${cases[@]}" $FLAGS
    else run "$stage" "$name" bash -c "$P hpo --case ${cases[*]} $FLAGS && $P final --case ${cases[*]} $FLAGS"; fi
    return 0
  fi
  echo "[$(date +%H:%M:%S)] etapa $stage: $name em $n faixas (${#cases[@]} casos)"
  local start=$SECONDS pids=() k
  for ((k = 0; k < n; k++)); do
    local subset=() i
    for ((i = k; i < ${#cases[@]}; i += n)); do subset+=("${cases[$i]}"); done
    local lane_dir="$OUT/lanes/lane$k" log="$LOGS/etapa${stage}_${name}_faixa$k.log"
    mkdir -p "$lane_dir"
    echo "  faixa $k: ${subset[*]}  (log: $log)"
    (
      cd "$lane_dir"
      export THESIS_LANE=$k PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
      if [[ $only_final -eq 0 ]]; then $P hpo --case "${subset[@]}" $FLAGS; fi
      $P final --case "${subset[@]}" $FLAGS
    ) > "$log" 2>&1 &
    pids+=($!)
  done
  local failed=0
  for k in "${!pids[@]}"; do
    wait "${pids[$k]}" || { failed=1; echo "FALHOU a faixa $k da etapa $stage ($name); veja $LOGS/etapa${stage}_${name}_faixa$k.log" >&2; }
  done
  grep -hE "$FILTER" "$LOGS"/etapa${stage}_${name}_faixa*.log || true
  [[ $failed -eq 0 ]] || { echo "Rode de novo com --from $stage (as etapas retomam de onde pararam)." >&2; exit 1; }
  echo "[ok] etapa $stage em $(( (SECONDS - start) / 60 )) min"
}

# conjuntos de dados de todos os contratos, construidos uma vez (as faixas so leem)
if (( FROM <= 6 )); then $P datasets $FLAGS > "$LOGS/datasets.log" 2>&1 || { echo "falha ao construir os datasets; veja $LOGS/datasets.log" >&2; exit 1; }; fi


window_gate() {  # parada automatica (execucao sem supervisao): outra janela bem melhor na VALIDACAO nos dois modelos
  $PY - "$OUT/tables/janela_validacao.csv" "${WINDOW_GATE_PCT:-2}" <<'PYEOF'
import sys
import pandas as pd

table = pd.read_csv(sys.argv[1])
limit = float(sys.argv[2])
best = {}
for model, group in table.groupby("modelo"):
    base = group.loc[group.janela_h == 48, "val_mae"]
    if base.empty:
        continue
    top = group.loc[group.val_mae.idxmin()]
    gain = 100 * (float(base.iloc[0]) - float(top.val_mae)) / float(base.iloc[0])
    best[model] = (int(top.janela_h), gain)
print("melhor janela por modelo (janela, ganho % sobre 48 h):", best)
windows = {w for w, _ in best.values()}
if len(best) >= 2 and len(windows) == 1 and windows != {48} and all(g >= limit for _, g in best.values()):
    sys.exit(3)
PYEOF
}

BASES="lstm_direct__huber xgboost__absolute"
run 1 bases_janela   $P all --case $BASES $FLAGS
WINDOW_CASES=($(cases_of window))
lanes_run 2 janela 1 "${WINDOW_CASES[@]}"
run 2 tabela_janela  $ANALYZE
if (( FROM <= 2 && PAUSE == 1 )) && [[ -t 0 ]]; then
  echo
  echo ">>> Leia $OUT/tables/janela_validacao.csv (MAE de VALIDACAO por janela)."
  echo ">>> Se outra janela vencer com folga, PARE: mude experiment.in_seq_len em configs/thesis_protocol.yaml,"
  echo ">>> incremente PROTOCOL_VERSION em scripts/thesis/protocol.py, faca commit e recomece."
  read -r -p "Continuar com a janela de 48 h? [s/N] " answer
  [[ "$answer" =~ ^[sSyY]$ ]] || { echo "Interrompido por voce."; exit 0; }
elif (( FROM <= 2 )); then
  set +e; window_gate; gate_status=$?; set -e
  if [[ $gate_status -eq 3 ]]; then
    echo "PARADA AUTOMATICA: a mesma janela alternativa reduz o MAE de validacao em >= ${WINDOW_GATE_PCT:-2}% nos dois modelos." >&2
    echo "Decida se troca experiment.in_seq_len (ver docs/GUIA_REEXECUCAO.md); para seguir com 48 h: bash scripts/thesis/run_all.sh --from 3 ..." >&2
    exit 3
  elif [[ $gate_status -ne 0 ]]; then echo "falha ao avaliar a janela" >&2; exit 1; fi
fi
# ordem por custo decrescente para que os casos pesados caiam em faixas diferentes
PRIMARY_CASES=(seq2seq_attention_new__huber seq2seq_attention__huber lstm_recursive__huber seq2seq_basic__huber)
lanes_run 3 principal 0 "${PRIMARY_CASES[@]}"
run 4 baselines      $P baselines $FLAGS
FACTOR_CASES=($(cases_of loss,extras,design_ablation))
lanes_run 5 fatores 1 "${FACTOR_CASES[@]}"
PM10_CASES=(xgboost__absolute__pm10_history_no_decoder_proxy lstm_direct__huber__pm10_history_no_decoder_proxy \
            xgboost__absolute__pm25_time_only lstm_direct__huber__pm25_time_only)
lanes_run 6 pm10 0 "${PM10_CASES[@]}"
if [[ $HPO_CHECK -eq 1 ]]; then lanes_run 7 hpo_check 0 $(cases_of hpo_check); fi
run 8 atencao        $PY -m scripts.thesis.attention_counterfactual --case seq2seq_attention_new__huber
run 8 analise        $ANALYZE
echo
echo "Concluido. Tabelas: $OUT/tables (resumo em summary.md). Depois: escreva os trechos PREENCHER do relatorio."
