#!/bin/bash
# ABLATION STUDY - PASSO 1: Delta vs Absoluto (Seq2Seq Basic)
# Testa o impacto de prever o delta em vez do valor absoluto

set -e

echo "============================================"
echo "ABLATION STUDY - PASSO 1: Delta vs Absoluto"
echo "============================================"
echo ""
echo "Total de experimentos: 2"
echo "Config: configs/ablation_new/step1_delta_impact.yaml"
echo ""

# Verificar serviços
if ! pgrep -f "mlflow" > /dev/null; then
    echo "⚠️  AVISO: MLflow não está rodando!"
    echo "Execute: make start-services"
    exit 1
fi

if ! pgrep -f "prefect.*worker" > /dev/null; then
    echo "⚠️  AVISO: Prefect worker não está rodando!"
    echo "Execute: make start-worker (em outro terminal)"
    exit 1
fi

PROJECT_DIR="/home/portes/TCC-wsl"
cd "$PROJECT_DIR"

LOGS_DIR="$PROJECT_DIR/logs/ablation"
mkdir -p "$LOGS_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOGS_DIR/step1_delta_impact_${TIMESTAMP}.log"

echo "📝 Log será salvo em: $LOG_FILE"
echo ""

prefect deployment run "Main TCC Experiment Flow/run-single-config" \
    --param config_name="ablation_new/step1_delta_impact" \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Passo 1 concluído com sucesso!"
    echo "Análise: python analysis/ablation_new/analyze_step1_delta.py"
else
    echo "❌ Erro na execução do Passo 1!"
    echo "Verifique o log em: $LOG_FILE"
    exit $EXIT_CODE
fi
