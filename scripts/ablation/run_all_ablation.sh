#!/bin/bash
# ABLATION STUDY - MASTER SCRIPT
# Executa o core oficial do TCC via orquestrador sequencial

set -e

echo "============================================"
echo "ABLATION STUDY - EXECUÇÃO COMPLETA OFICIAL"
echo "============================================"
echo ""
echo "Core executado: 1 -> 2_imputation -> 2_physics -> 3 -> 5"
echo "Critério de seleção: val/selection_score"
echo ""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_DIR"

LOGS_DIR="$PROJECT_DIR/runtime/logs/ablation"
mkdir -p "$LOGS_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOGS_DIR/run_all_ablation_${TIMESTAMP}.log"

echo "📝 Log será salvo em: $LOG_FILE"
echo ""

if ! pgrep -f "mlflow" > /dev/null; then
    echo "⚠️  AVISO: MLflow não está rodando!"
    echo "Execute: make start-stack"
    exit 1
fi

export PREFECT_API_URL=http://127.0.0.1:4200/api
.venv/bin/python scripts/ablation/run_tcc_ablation.py --step all \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "🎉 ABLATION STUDY COMPLETO!"
    echo "Resumo em: runtime/reports/ablation/"
else
    echo "❌ Erro na execução da ablation completa!"
    echo "Verifique o log em: $LOG_FILE"
    exit $EXIT_CODE
fi
