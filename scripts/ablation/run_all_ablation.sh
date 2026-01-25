#!/bin/bash
# ABLATION STUDY - MASTER SCRIPT
# Executa todos os 6 passos em sequência
# ⚠️  ATENÇÃO: Isso pode levar muitas horas/dias dependendo do hardware
# Recomendado: Execute cada passo individualmente

set -e

echo "=========================================="
echo "ABLATION STUDY - EXECUÇÃO COMPLETA"
echo "=========================================="
echo ""
echo "⚠️  AVISO: Isso irá executar TODOS os 6 passos:"
echo "  - Passo 0: Mínimo Lookback"
echo "  - Passo 1: Delta vs Absoluto"
echo "  - Passo 2: Impacto da Imputação"
echo "  - Passo 3: Arquiteturas"
echo "  - Passo 4: Dinâmica Temporal"
echo "  - Passo 5: Champion"
echo ""
echo "TOTAL: depende do hardware e dos parametros escolhidos"
echo ""
read -p "Você tem certeza? (yes/no): " -r
if [[ ! $REPLY == "yes" ]]; then
    echo "Abortado. Execute os passos individualmente."
    exit 0
fi

PROJECT_DIR="/home/portes/TCC-wsl"
cd "$PROJECT_DIR"

ABLATION_DIR="$PROJECT_DIR/scripts/ablation"

# PASSO 0
echo ""
echo "============================================"
echo "INICIANDO PASSO 0/6"
echo "============================================"
bash "$ABLATION_DIR/run_step0_min_lookback.sh"

echo ""
echo "⏸️  Pausando para análise..."
read -p "Pressione ENTER para continuar..."

# PASSO 1
echo ""
echo "============================================"
echo "INICIANDO PASSO 1/6"
echo "============================================"
bash "$ABLATION_DIR/run_step1_delta_impact.sh"

echo ""
echo "⏸️  Pausando para análise..."
echo "Execute: python analysis/ablation_new/analyze_step1_delta.py"
read -p "Pressione ENTER para continuar..."

# PASSO 2
echo ""
echo "============================================"
echo "INICIANDO PASSO 2/6"
echo "============================================"
bash "$ABLATION_DIR/run_step2_imputation_impact.sh"

echo ""
echo "⏸️  Pausando para análise..."
read -p "Pressione ENTER para continuar..."

# PASSO 3
echo ""
echo "============================================"
echo "INICIANDO PASSO 3/6"
echo "============================================"
bash "$ABLATION_DIR/run_step3_architectures.sh"

echo ""
echo "⏸️  Pausando para análise..."
read -p "Pressione ENTER para continuar..."

# PASSO 4
echo ""
echo "============================================"
echo "INICIANDO PASSO 4/6"
echo "============================================"
bash "$ABLATION_DIR/run_step4_temporal_dynamics.sh"

echo ""
echo "⏸️  Pausando para análise..."
read -p "Pressione ENTER para continuar..."

# PASSO 5
echo ""
echo "============================================"
echo "INICIANDO PASSO 5/6 (FINAL)"
echo "============================================"
bash "$ABLATION_DIR/run_step5_champion.sh"

# ANÁLISE FINAL
echo ""
echo "============================================"
echo "GERANDO RELATÓRIO FINAL"
echo "============================================"
echo "⚠️  Gere o relatório final conforme sua análise (scripts personalizados)."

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
