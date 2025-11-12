#!/bin/bash
# ABLATION STUDY - MASTER SCRIPT
# Executa todos os 4 passos em sequência
# ⚠️  ATENÇÃO: Isso pode levar 2-3 DIAS completos!
# Recomendado: Execute cada passo individualmente

set -e

echo "=========================================="
echo "ABLATION STUDY - EXECUÇÃO COMPLETA"
echo "=========================================="
echo ""
echo "⚠️  AVISO: Isso irá executar TODOS os 4 passos:"
echo "  - Passo 1: 48 experimentos (~6-8h)"
echo "  - Passo 2: 7 experimentos (~14-20h)"
echo "  - Passo 3: 4 experimentos (~8-12h)"
echo "  - Passo 4: 3 experimentos (~6-9h)"
echo ""
echo "TOTAL: ~34-49 horas (1.5-2 dias completos)"
echo ""
read -p "Você tem certeza? (yes/no): " -r
if [[ ! $REPLY == "yes" ]]; then
    echo "Abortado. Execute os passos individualmente."
    exit 0
fi

PROJECT_DIR="/home/portes/TCC-wsl"
cd "$PROJECT_DIR"

ABLATION_DIR="$PROJECT_DIR/scripts/ablation"

# PASSO 1
echo ""
echo "============================================"
echo "INICIANDO PASSO 1/4"
echo "============================================"
bash "$ABLATION_DIR/run_step1_find_base.sh"

echo ""
echo "⏸️  Pausando para análise..."
echo "Execute: python analysis/ablation/analyze_step1_find_base.py"
read -p "Pressione ENTER após atualizar step2_vary_architectures.yaml..."

# PASSO 2
echo ""
echo "============================================"
echo "INICIANDO PASSO 2/4"
echo "============================================"
bash "$ABLATION_DIR/run_step2_vary_architectures.sh"

echo ""
echo "⏸️  Pausando para análise..."
echo "Execute: python analysis/ablation/analyze_step2_vary_architectures.py"
read -p "Pressione ENTER após atualizar step3_vary_windows.yaml..."

# PASSO 3
echo ""
echo "============================================"
echo "INICIANDO PASSO 3/4"
echo "============================================"
bash "$ABLATION_DIR/run_step3_vary_windows.sh"

echo ""
echo "⏸️  Pausando para análise..."
echo "Execute: python analysis/ablation/analyze_step3_vary_windows.py"
read -p "Pressione ENTER após atualizar step4_vary_periods.yaml..."

# PASSO 4
echo ""
echo "============================================"
echo "INICIANDO PASSO 4/4 (FINAL)"
echo "============================================"
bash "$ABLATION_DIR/run_step4_vary_periods.sh"

# ANÁLISE FINAL
echo ""
echo "============================================"
echo "GERANDO RELATÓRIO FINAL"
echo "============================================"
python analysis/ablation/generate_final_report.py

echo ""
echo "🎉 ABLATION STUDY COMPLETO!"
echo ""
echo "Resultados disponíveis em:"
echo "  - results/ablation/"
echo "  - logs/ablation/"
echo ""
echo "Próximos passos:"
echo "  1. Revisar results/ablation/final_report.md"
echo "  2. Usar gráficos e tabelas para a apresentação"
echo "  3. Escrever seção de ablation no TCC"
