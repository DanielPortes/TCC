#!/bin/bash
# ABLATION STUDY - PASSO 4: Variar Períodos (Ablation COVID)
# Roda 3 experimentos: 3 períodos com o melhor modelo/janela
# Tempo estimado: 6-9 horas na RTX 3070

set -e

echo "============================================"
echo "ABLATION STUDY - PASSO 4: Variar Períodos"
echo "============================================"
echo ""
echo "Total de experimentos: 3"
echo "Tempo estimado: 6-9 horas"
echo ""

# Verificar se Passos anteriores foram concluídos
if [ ! -f "logs/ablation/step3_info.txt" ]; then
    echo "❌ ERRO: Passo 3 ainda não foi executado!"
    exit 1
fi

if [ ! -f "results/ablation/step3_best_config.yaml" ]; then
    echo "⚠️  AVISO: Análise do Passo 3 ainda não foi feita!"
    echo ""
    echo "Execute:"
    echo "  python analysis/ablation/analyze_step3_vary_windows.py"
    echo ""
    read -p "Você já fez isso e atualizou step4_vary_periods.yaml? (y/n): " -n 1 -r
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
LOG_FILE="$LOGS_DIR/step4_vary_periods_${TIMESTAMP}.log"

echo "📝 Log: $LOG_FILE"
echo ""
echo "🚀 Iniciando Passo 4 (ÚLTIMO)..."

python pipelines/flows/main_experiment.py \
    --config-path ../configs/ablation \
    --config-name step4_vary_periods \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Passo 4 concluído com sucesso!"
    echo ""
    echo "🎉 ABLATION STUDY COMPLETO!"
    echo ""
    echo "📊 Análise final:"
    echo "1. Analise: python analysis/ablation/analyze_step4_vary_periods.py"
    echo "2. Relatório: python analysis/ablation/generate_final_report.py"
    echo "3. Gráficos e tabelas estarão em: results/ablation/"
else
    echo "❌ Erro na execução do Passo 4!"
    exit $EXIT_CODE
fi

cat > "$LOGS_DIR/step4_info.txt" << EOF
Experimento: Ablation Step 4 - Vary Periods (COVID Ablation)
Data/Hora: $(date)
Config: configs/ablation/step4_vary_periods.yaml
Log: $LOG_FILE
Status: Concluído

Períodos testados:
- full_period_with_covid: 2016-2022 completo
- full_period_no_covid: Exclui 2020-03 a 2021-06
- pre_covid_only: Apenas 2016 a 2020-02

Próximo passo: analyze_step4_vary_periods.py e generate_final_report.py
EOF

echo "ℹ️  Informações salvas em: $LOGS_DIR/step4_info.txt"
