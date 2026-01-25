#!/bin/bash
# ABLATION STUDY - PASSO 4: Dinamica Temporal (Lookback vs Horizon)
# Compara janelas 24h vs 168h

set -e

echo "============================================"
echo "ABLATION STUDY - PASSO 4: Dinamica Temporal"
echo "============================================"
echo ""
echo "Config: configs/ablation_new/step4_temporal_dynamics.yaml"
echo ""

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
LOG_FILE="$LOGS_DIR/step4_temporal_dynamics_${TIMESTAMP}.log"

echo "📝 Log será salvo em: $LOG_FILE"
echo ""

export PREFECT_API_URL=http://127.0.0.1:4200/api
.venv/bin/prefect deployment run "Main TCC Experiment Flow/run-single-config" \
    --param config_name="ablation_new/step4_temporal_dynamics" \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Passo 4 concluído com sucesso!"
else
    echo "❌ Erro na execução do Passo 4!"
    echo "Verifique o log em: $LOG_FILE"
    exit $EXIT_CODE
fi
