#!/bin/bash
# ABLATION STUDY - PASSO 1: Encontrar Melhor Base
# Roda 48 experimentos: 4 imputações × 4 feature_sets × 3 modelos
# Tempo estimado: 6-8 horas na RTX 3070

set -e  # Parar em caso de erro

echo "============================================"
echo "ABLATION STUDY - PASSO 1: Encontrar Base"
echo "============================================"
echo ""
echo "Total de experimentos: 48"
echo "Tempo estimado: 6-8 horas"
echo ""

# Verificar se serviços estão rodando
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

echo "✅ Serviços verificados (MLflow e Prefect worker ativos)"
echo ""

# Diretório base
PROJECT_DIR="/home/portes/TCC-wsl"
cd "$PROJECT_DIR"

# Criar diretório para logs
LOGS_DIR="$PROJECT_DIR/logs/ablation"
mkdir -p "$LOGS_DIR"

# Timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOGS_DIR/step1_find_base_${TIMESTAMP}.log"

echo "📝 Log será salvo em: $LOG_FILE"
echo ""

# Executar experimento
echo "🚀 Iniciando Passo 1..."
echo "Config: configs/ablation/step1_find_base.yaml"
echo ""

prefect deployment run "Main TCC Experiment Flow/main-experiment-flow" \
    --param config_name="ablation/step1_find_base" \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Passo 1 concluído com sucesso!"
    echo ""
    echo "📊 Próximos passos:"
    echo "1. Analise os resultados: python analysis/ablation/analyze_step1_find_base.py"
    echo "2. Atualize configs/ablation/step2_vary_architectures.yaml com os melhores valores"
    echo "3. Execute: bash scripts/ablation/run_step2_vary_architectures.sh"
else
    echo "❌ Erro na execução do Passo 1!"
    echo "Verifique o log em: $LOG_FILE"
    exit $EXIT_CODE
fi

# Salvar informações do experimento
cat > "$LOGS_DIR/step1_info.txt" << EOF
Experimento: Ablation Step 1 - Find Base
Data/Hora: $(date)
Config: configs/ablation/step1_find_base.yaml
Log: $LOG_FILE
Status: Concluído com sucesso

Experimentos executados:
- 4 imputações: linear, ffill, knn, iterative_rf
- 4 feature_sets: fs_base_meteo, fs_time, fs_fourier, fs_lag
- 3 modelos: seq2seq_attention, lstm_direct, seq2seq_basic
- Total: 48 experimentos

Próximo passo: analyze_step1_find_base.py
EOF

echo ""
echo "ℹ️  Informações salvas em: $LOGS_DIR/step1_info.txt"
