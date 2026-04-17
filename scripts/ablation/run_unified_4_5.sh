#!/bin/bash
# SMART ABLATION - UNIFIED STEP 4 & 5
# Executa a varredura completa de Arquitetura, Janela e SOTA Tricks

set -e

echo "============================================"
echo "🚀 INICIANDO SMART SWEEP (PASSOS 4 & 5)"
echo "============================================"
echo "Config: configs/ablation_new/step4_5_unified.yaml"
echo ""

# Garantir que os serviços estão rodando
if ! pgrep -f "mlflow" > /dev/null; then
    echo "❌ Erro: MLflow não detectado. Execute 'make start-services'."
    exit 1
fi

if ! pgrep -f "prefect.*worker" > /dev/null; then
    echo "⚠️  Aviso: Prefect worker não detectado. Tentando iniciar um local..."
    .venv/bin/prefect worker start --pool "default-agent-pool" &
    WORKER_PID=$!
    sleep 5
fi

LOG_FILE="runtime/logs/ablation/unified_step4_5_$(date +%Y%m%d_%H%M%S).log"
mkdir -p runtime/logs/ablation

echo "📝 Log de monitoramento: $LOG_FILE"
echo "📊 Acompanhe em tempo real: tail -f $LOG_FILE"
echo ""

# Executa via Prefect
.venv/bin/prefect deployment run "Main TCC Experiment Flow/run-single-config" \
    --param config_name="ablation_new/step4_5_unified" \
    2>&1 | tee "$LOG_FILE"

# Cleanup worker se iniciado aqui
if [ ! -z "$WORKER_PID" ]; then
    kill $WORKER_PID
fi

echo ""
echo "✅ Varredura Concluída!"
echo "Resultados consolidados no MLflow: TCC_Ablation_Unified_Step4_5"
