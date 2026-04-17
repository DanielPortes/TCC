#!/bin/bash
# ABLATION STUDY - PASSO 3: Arquiteturas de Referência

set -e

echo "============================================"
echo "ABLATION STUDY - PASSO 3: Arquiteturas"
echo "============================================"
echo ""
echo "Orquestrador oficial: scripts/ablation/run_tcc_ablation.py --step 3"
echo ""

if ! pgrep -f "mlflow" > /dev/null; then
    echo "⚠️  AVISO: MLflow não está rodando!"
    echo "Execute: make start-stack"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_DIR"

LOGS_DIR="$PROJECT_DIR/runtime/logs/ablation"
mkdir -p "$LOGS_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOGS_DIR/step3_architectures_${TIMESTAMP}.log"

echo "📝 Log será salvo em: $LOG_FILE"
echo ""

export PREFECT_API_URL=http://127.0.0.1:4200/api
.venv/bin/python scripts/ablation/run_tcc_ablation.py --step 3 \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Passo 3 concluído com sucesso!"
else
    echo "❌ Erro na execução do Passo 3!"
    echo "Verifique o log em: $LOG_FILE"
    exit $EXIT_CODE
fi
