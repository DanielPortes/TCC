# Arquivo: Makefile
# Versão refatorada para simplificar o fluxo de trabalho local no WSL.

SHELL := /bin/bash
VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
PIP ?= $(VENV)/bin/pip

# --- Metas .PHONY ---
.PHONY: help setup install deps test clean mlflow-up mlflow-down run-experiment dry-run quick-run-all quick-run-%

# --- Ajuda e Comandos de Setup ---

help: ## Mostra esta mensagem de ajuda com o fluxo de trabalho recomendado
	@echo "Comandos disponíveis para o projeto de TCC (otimizado para WSL):"
	@echo "-----------------------------------------------------------------"
	@grep -E '^[a-zA-Z0-9_-%]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-30s %s\n", $$1, $$2}'
	@echo ""
	@echo "FLUXO DE TRABALHO RECOMENDADO (em terminais WSL separados):"
	@echo "1. make setup              # Instala todas as dependências, incluindo PyTorch com CUDA."
	@echo "2. make mlflow-up          # Inicia o servidor MLflow com Model Registry."
	@echo "3. Escolha uma das opções de execução:"
	@echo "   - 'make run-experiment'    # Dispara a campanha COMPLETA de experimentos."
	@echo "   - 'make dry-run'           # Dispara uma versão de teste RÁPIDA da campanha."
	@echo "   - 'make quick-run-lstm-direct' # Testa rapidamente UM modelo específico."
	@echo "   - 'make quick-run-all'     # Testa rapidamente TODOS os modelos."
	@echo "4. make analyze            # Após a execução, gera os gráficos comparativos."
	@echo ""
	@echo "Para parar os serviços:"
	@echo "- 'make mlflow-down'"

setup: deps ## Comando principal de setup: instala todas as dependências.

install: deps ## Alias para 'deps'.

deps: venv ## Instala as dependências, incluindo PyTorch com suporte a CUDA.
	@echo "--> Instalando PyTorch com suporte a CUDA 12.1..."
	$(PIP) install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
	@echo "--> Instalando as demais dependências de requirements.txt..."
	$(PIP) install -r requirements.txt
	@echo "--> Instalação concluída."

venv:
	@echo "--> Criando ambiente virtual em $(VENV)..."
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

# --- Gerenciamento de Serviços ---

mlflow-up: ## Inicia o servidor MLflow com backend SQLite para suportar o Model Registry.
	@echo "--> Iniciando servidor MLflow em http://127.0.0.1:5000..."
	@mkdir -p .logs .pids mlruns
	@nohup $(PYTHON) -m mlflow server \
	  --backend-store-uri sqlite:///mlflow.db \
	  --default-artifact-root ./mlruns \
	  --host 0.0.0.0 --port 5000 \
	  > .logs/mlflow.log 2>&1 & echo $$! > .pids/mlflow.pid
	@echo "    Servidor iniciado em background. Logs em .logs/mlflow.log"

mlflow-down: ## Para o servidor MLflow.
	@echo "--> Parando o servidor MLflow..."
	@- kill `cat .pids/mlflow.pid` 2>/dev/null || echo "Servidor não estava em execução."
	@rm -f .pids/mlflow.pid

# --- Execução de Experimentos (via Prefect) ---

# Define a variável de ambiente para que todos os fluxos se conectem ao servidor MLflow
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

run-experiment: ## Dispara a execução da campanha COMPLETA de experimentos.
	@echo "--> Disparando o Experimento COMPLETO..."
	$(PYTHON) pipelines/flows/main_experiment.py --config-name config

dry-run: ## Dispara uma execução RÁPIDA (dry-run) de teste da campanha.
	@echo "--> Disparando o Dry-Run (teste rápido)..."
	$(PYTHON) pipelines/flows/main_experiment.py --config-name dry_run_config

quick-run-all: ## Executa todos os testes rápidos de modelo em sequência.
	@$(MAKE) quick-run-lstm-direct
	@$(MAKE) quick-run-lstm-recursive
	@$(MAKE) quick-run-seq2seq-basic
	@$(MAKE) quick-run-seq2seq-attention
	@$(MAKE) quick-run-seq2seq-attention-residual
	@echo "--> Todos os testes rápidos foram executados."

quick-run-%: ## Executa um teste rápido para um modelo (ex: make quick-run-lstm-direct).
	@echo "--> Disparando teste rápido para o modelo: $*..."
	$(PYTHON) pipelines/flows/main_experiment.py --config-name "quick_run_$(subst -,_,$*)"

# --- Análise e Limpeza ---

analyze: ## Executa o script de análise comparativa dos resultados do MLflow.
	$(PYTHON) analysis/compare_runs.py

test: ## Executa a suite de testes com pytest.
	$(PYTHON) -m pytest

clean: ## Remove arquivos temporários e caches.
	@find . -type f -name "*.pyc" -delete
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d -name ".pytest_cache" -exec rm -rf {} +
	@rm -rf .logs .pids
	@echo "--> Limpeza de caches e logs concluída."