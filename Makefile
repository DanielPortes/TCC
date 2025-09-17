# Makefile para facilitar o gerenciamento do projeto de TCC de previsao de PM2.5

# --- Variaveis ---
VENV_BIN = .venv/bin/
PYTHON = $(VENV_BIN)python
WORK_POOL_NAME = tcc-pm25-pool

# --- Metas .PHONY ---
.PHONY: help install test clean eda mlflow-ui setup-prefect deploy-flows worker run-experiment dry-run

# --- Comandos de Setup e Desenvolvimento ---

help: ## Mostra esta mensagem de ajuda
	@echo "Comandos disponiveis para o projeto de TCC:"
	@echo "------------------------------------------------"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

install: ## Instala todas as dependências do projeto a partir de requirements.txt
	@echo "--> Instalando dependências..."
	$(PYTHON) -m pip install -r requirements.txt
	@echo "--> Instalacao concluida."

test: ## Executa a suite de testes com pytest
	@echo "--> Executando testes..."
	$(VENV_BIN)pytest

clean: ## Remove arquivos temporarios e caches
	@echo "--> Limpando arquivos temporarios..."
	@find . -type f -name "*.pyc" -delete; find . -type d -name "__pycache__" -exec rm -rf {} +; find . -type d -name ".pytest_cache" -exec rm -rf {} +; find . -type f -name "*.db" -delete
	@echo "--> Limpeza concluida."

eda: ## Executa o script de Analise Exploratória de Dados
	@echo "--> Executando Analise Exploratória de Dados (EDA)..."
	$(PYTHON) notebooks/1_data_exploration.py

mlflow-ui: ## Inicia a interface de usuario do MLflow
	@echo "--> Iniciando MLflow UI em http://127.0.0.1:5000"
	$(VENV_BIN)mlflow ui

# --- Comandos da Pipeline de Experimentos (Prefect) ---

setup-prefect: ## (EXECUTAR UMA VEZ) Cria o work pool necessário para o worker
	@echo "--> Criando work pool '$(WORK_POOL_NAME)'..."
	$(VENV_BIN)prefect work-pool create '$(WORK_POOL_NAME)' --type process || echo "Work pool '$(WORK_POOL_NAME)' já existe."

deploy-flows: ## (RE-EXECUTAR SE MUDAR O prefect.yaml) Registra os fluxos no servidor Prefect
	@echo "--> Registrando/Atualizando as implantações a partir do prefect.yaml..."
	$(VENV_BIN)prefect deploy --all

worker: ## Inicia um worker para executar os trabalhos do work pool
	@echo "--> Iniciando worker para o pool '$(WORK_POOL_NAME)'. Pressione Ctrl+C para parar."
	$(VENV_BIN)prefect worker start --pool '$(WORK_POOL_NAME)'

run-experiment: ## Dispara a execução da campanha COMPLETA de experimentos
	@echo "--> Disparando o Mega-Experimento COMPLETO..."
	# CORRIGIDO: Nome do fluxo com maiúsculas
	$(VENV_BIN)prefect deployment run 'Main TCC Experiment Flow/main-experiment-flow'

dry-run: ## Dispara uma execução RÁPIDA (dry-run) com uma única configuração
	@echo "--> Disparando o Dry-Run (teste rápido)..."
	# CORRIGIDO: Nome do fluxo com maiúsculas
	$(VENV_BIN)prefect deployment run 'Main TCC Experiment Flow/dry-run-flow'

start-prefect: ## Inicia o servidor local da API do Prefect e a UI
	@echo "--> Iniciando servidor Prefect. A UI estará disponível em http://127.0.0.1:4200"
	$(VENV_BIN)prefect server start