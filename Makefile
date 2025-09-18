# File: Makefile (Refatorado para suportar ambos os modos)

# --- Variaveis ---
VENV_BIN = .venv/bin/
PYTHON = $(VENV_BIN)python
PROCESS_POOL_NAME = tcc-process-pool
DOCKER_POOL_NAME = tcc-docker-pool
IMAGE_NAME = portes-tcc/pm25-pipeline:latest

# --- Metas .PHONY ---
.PHONY: help install test clean eda mlflow-ui setup-prefect-local setup-prefect-docker deploy-local deploy-docker worker-local worker-docker run-experiment-local run-experiment-docker dry-run-local dry-run-docker docker-build

# --- Comandos de Setup e Desenvolvimento ---
help: ## Mostra esta mensagem de ajuda
	@echo "Comandos disponiveis para o projeto de TCC:"
	@echo "------------------------------------------------"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

install: ## Instala todas as dependências do projeto a partir de requirements.txt
	@echo "--> Instalando dependências..."
	pip install -r requirements.txt
	@echo "--> Instalacao concluida."

test: ## Executa a suite de testes com pytest
	@echo "--> Executando testes..."
	pytest

clean: ## Remove arquivos temporarios e caches
	@echo "--> Limpando arquivos temporarios..."
	@find . -type f -name "*.pyc" -delete; find . -type d -name "__pycache__" -exec rm -rf {} +; find . -type d -name ".pytest_cache" -exec rm -rf {} +; find . -type f -name "*.db" -delete
	@echo "--> Limpeza concluida."

eda: ## Executa o script de Analise Exploratória de Dados
	@echo "--> Executando Analise Exploratória de Dados (EDA)..."
	$(PYTHON) notebooks/1_data_exploration.py

mlflow-ui: ## Inicia a interface de usuario do MLflow
	@echo "--> Iniciando MLflow UI em http://1227.0.0.1:5000"
	mlflow ui

docker-build: ## Constrói a imagem Docker para o projeto
	@echo "--> Construindo imagem Docker: $(IMAGE_NAME)"
	docker build -t $(IMAGE_NAME) .

# --- Comandos da Pipeline de Experimentos (Prefect) ---

# -- SETUP --
setup-prefect-local: ## (EXECUTAR UMA VEZ) Cria o work pool do tipo PROCESS para execução local
	@echo "--> Criando work pool '$(PROCESS_POOL_NAME)' do tipo process..."
	prefect work-pool create '$(PROCESS_POOL_NAME)' --type process || echo "Work pool '$(PROCESS_POOL_NAME)' já existe."

setup-prefect-docker: ## (EXECUTAR UMA VEZ) Cria o work pool do tipo DOCKER
	@echo "--> Criando work pool '$(DOCKER_POOL_NAME)' do tipo docker..."
	prefect work-pool create '$(DOCKER_POOL_NAME)' --type docker || echo "Work pool '$(DOCKER_POOL_NAME)' já existe."

# -- DEPLOY --
deploy-local: ## Registra os deployments do modo LOCAL no servidor Prefect
	@echo "--> Registrando/Atualizando os deployments locais..."
	prefect deploy --name main-experiment-flow-local --name dry-run-flow-local

deploy-docker: ## Registra os deployments do modo DOCKER no servidor Prefect
	@echo "--> Registrando/Atualizando os deployments Docker..."
	prefect deploy --name main-experiment-flow-docker --name dry-run-flow-docker

# -- WORKER --
worker-local: ## Inicia um worker para o pool do tipo PROCESS
	@echo "--> Iniciando worker para o pool '$(PROCESS_POOL_NAME)'. Pressione Ctrl+C para parar."
	prefect worker start --pool '$(PROCESS_POOL_NAME)'

worker-docker: ## Inicia um worker para o pool do tipo DOCKER
	@echo "--> Iniciando worker para o pool '$(DOCKER_POOL_NAME)'. Pressione Ctrl+C para parar."
	prefect worker start --pool '$(DOCKER_POOL_NAME)'

# -- RUN --
run-experiment-local: ## [LOCAL] Dispara a execução da campanha COMPLETA
	@echo "--> [LOCAL] Disparando o Mega-Experimento COMPLETO..."
	prefect deployment run 'main-experiment-flow/main-experiment-flow-local'

run-experiment-docker: ## [DOCKER] Dispara a execução da campanha COMPLETA
	@echo "--> [DOCKER] Disparando o Mega-Experimento COMPLETO..."
	prefect deployment run 'main-experiment-flow/main-experiment-flow-docker'

dry-run-local: ## [LOCAL] Dispara uma execução RÁPIDA (dry-run)
	@echo "--> [LOCAL] Disparando o Dry-Run (teste rápido)..."
	prefect deployment run 'main-experiment-flow/dry-run-flow-local'

dry-run-docker: ## [DOCKER] Dispara uma execução RÁPIDA (dry-run)
	@echo "--> [DOCKER] Disparando o Dry-Run (teste rápido)..."
	prefect deployment run 'main-experiment-flow/dry-run-flow-docker'

start-prefect: ## Inicia o servidor local da API do Prefect e a UI
	@echo "--> Iniciando servidor Prefect. A UI estará disponível em http://127.0.0.1:4200"
	prefect server start

