#!/bin/bash
# ABLATION STUDY - PASSO 3: Variar Janelas Temporais
# Roda 4 experimentos: 4 janelas com o melhor modelo do Passo 2
# Tempo estimado: 8-12 horas na RTX 3070

set -e

echo "============================================"
echo "ABLATION STUDY - PASSO 3: Variar Janelas"
echo "============================================"
echo ""
echo "Total de experimentos: 4"
echo "Tempo estimado: 8-12 horas"
echo ""

# Verificar se Passos anteriores foram concluídos
if [ ! -f "logs/ablation/step2_info.txt" ]; then
    echo "❌ ERRO: Passo 2 ainda não foi executado!"
    exit 1
fi

if [ ! -f "results/ablation/step2_best_config.yaml" ]; then
    echo "⚠️  AVISO: Análise do Passo 2 ainda não foi feita!"
    echo ""
    echo "Execute:"
    echo "  python analysis/ablation/analyze_step2_vary_architectures.py"
    echo ""
    read -p "Você já fez isso e atualizou step3_vary_windows.yaml? (y/n): " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Verificar serviços
if ! pgrep -f "mlflow" > /dev/null; then
    echo "⚠️  AVISO: MLflow não está rodando!"
    exit 1
fi

if ! pgrep -f "prefect.*worker" > /dev/null; then
    echo "⚠️  AVISO: Prefect worker não está rodando!"
    exit 1
fi

echo "✅ Serviços verificados"
echo ""

PROJECT_DIR="/home/portes/TCC-wsl"
cd "$PROJECT_DIR"

LOGS_DIR="$PROJECT_DIR/logs/ablation"
mkdir -p "$LOGS_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOGS_DIR/step3_vary_windows_${TIMESTAMP}.log"

echo "📝 Log: $LOG_FILE"
echo ""
echo "🚀 Iniciando Passo 3..."

python pipelines/flows/main_experiment.py \
    --config-path ../configs/ablation \
    --config-name step3_vary_windows \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Passo 3 concluído com sucesso!"
    echo ""
    echo "📊 Próximos passos:"
    echo "1. Analise: python analysis/ablation/analyze_step3_vary_windows.py"
    echo "2. Atualize configs/ablation/step4_vary_periods.yaml com BEST_WINDOW"
    echo "3. Execute: bash scripts/ablation/run_step4_vary_periods.sh"
else
    echo "❌ Erro na execução do Passo 3!"
    exit $EXIT_CODE
fi

cat > "$LOGS_DIR/step3_info.txt" << EOF
Experimento: Ablation Step 3 - Vary Windows
Data/Hora: $(date)
Config: configs/ablation/step3_vary_windows.yaml
Log: $LOG_FILE
Status: Concluído

Janelas testadas:
- seq_len_6h: 24h → 6h
- seq_len_12h: 24h → 12h
- seq_len_24h: 48h → 24h
- seq_len_168h: 168h → 168h (1 semana)

Próximo passo: analyze_step3_vary_windows.py
EOF

echo "ℹ️  Informações salvas em: $LOGS_DIR/step3_info.txt"
