#!/bin/bash

# Script para rodar o "Smoke Test" (Dry Run Rápido e Abrangente)
# Executa todos os imputadores e modelos com dataset mínimo.

echo "========================================================"
echo "🔥 INICIANDO SMOKE TEST (FAST DRY RUN)"
echo "========================================================"
echo "Este teste irá executar 20 combinações (4 imputadores x 5 modelos)"
echo "com apenas 2 semanas de dados e 1 época de treinamento."
echo "Objetivo: Verificar integridade de TODOS os componentes."
echo "========================================================"

# Garante que as variáveis de ambiente estão configuradas (se necessário)
export PROJECT_ROOT=$(pwd)

# Executa o fluxo principal apontando para o config de smoke test
.venv/bin/python pipelines/flows/main_experiment.py config_name=smoke_test_config

if [ $? -eq 0 ]; then
    echo "========================================================"
    echo "✅ SMOKE TEST FINALIZADO COM SUCESSO!"
    echo "========================================================"
else
    echo "========================================================"
    echo "❌ FALHA NO SMOKE TEST."
    echo "Verifique os logs acima."
    echo "========================================================"
    exit 1
fi