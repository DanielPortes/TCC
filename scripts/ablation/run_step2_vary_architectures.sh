#!/bin/bash
# ABLATION STUDY - PASSO 2: Variar Arquiteturas
# Roda 7 experimentos: 7 modelos com a melhor base do Passo 1
# Tempo estimado: 14-20 horas na RTX 3070

set -e

echo "============================================"
echo "ABLATION STUDY - PASSO 2: Variar Arquiteturas"
echo "============================================"
echo ""
echo "Total de experimentos: 7"
echo "Tempo estimado: 14-20 horas"
echo ""

# Verificar se Passo 1 foi concluído
if [ ! -f "logs/ablation/step1_info.txt" ]; then
    echo "❌ ERRO: Passo 1 ainda não foi executado!"
    echo "Execute primeiro: bash scripts/ablation/run_step1_find_base.sh"
    exit 1
fi

# Verificar se análise do Passo 1 foi feita
if [ ! -f "results/ablation/step1_best_config.yaml" ]; then
    echo "⚠️  AVISO: Análise do Passo 1 ainda não foi feita!"
    echo ""
    echo "Execute:"
    echo "  python analysis/ablation/analyze_step1_find_base.py"
    echo ""
    echo "Depois atualize configs/ablation/step2_vary_architectures.yaml com:"
    echo "  - BEST_IMPUTATION"
    echo "  - BEST_FEATURE_SET"
    echo ""
    read -p "Você já fez isso? (y/n): " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Abortando. Faça a análise do Passo 1 primeiro."
        exit 1
    fi
fi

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

echo "✅ Serviços verificados"
echo ""

# Diretório base
PROJECT_DIR="/home/portes/TCC-wsl"
cd "$PROJECT_DIR"

# Criar diretório para logs
LOGS_DIR="$PROJECT_DIR/logs/ablation"
mkdir -p "$LOGS_DIR"

# Timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOGS_DIR/step2_vary_architectures_${TIMESTAMP}.log"

echo "📝 Log será salvo em: $LOG_FILE"
echo ""

# Mostrar configuração sendo usada
echo "📋 Configuração atual em step2_vary_architectures.yaml:"
grep -A 3 "imputation:" configs/ablation/step2_vary_architectures.yaml | head -4
echo ""

# Executar experimento
echo "🚀 Iniciando Passo 2..."
echo "Config: configs/ablation/step2_vary_architectures.yaml"
echo ""

python pipelines/flows/main_experiment.py \
    --config-path ../configs/ablation \
    --config-name step2_vary_architectures \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Passo 2 concluído com sucesso!"
    echo ""
    echo "📊 Próximos passos:"
    echo "1. Analise os resultados: python analysis/ablation/analyze_step2_vary_architectures.py"
    echo "2. Atualize configs/ablation/step3_vary_windows.yaml com BEST_MODEL"
    echo "3. Execute: bash scripts/ablation/run_step3_vary_windows.sh"
else
    echo "❌ Erro na execução do Passo 2!"
    echo "Verifique o log em: $LOG_FILE"
    exit $EXIT_CODE
fi

# Salvar informações do experimento
cat > "$LOGS_DIR/step2_info.txt" << EOF
Experimento: Ablation Step 2 - Vary Architectures
Data/Hora: $(date)
Config: configs/ablation/step2_vary_architectures.yaml
Log: $LOG_FILE
Status: Concluído com sucesso

Modelos testados:
- lstm_direct
- lstm_recursive
- seq2seq_basic
- seq2seq_attention
- seq2seq_attention_no_ss
- seq2seq_attention_bilstm
- seq2seq_attention_residual
Total: 7 experimentos

Próximo passo: analyze_step2_vary_architectures.py
EOF

echo ""
echo "ℹ️  Informações salvas em: $LOGS_DIR/step2_info.txt"
