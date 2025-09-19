# Arquivo: Makefile (versão corrigida e com ajuda melhorada)

# --- Variaveis ---
PYTHON = python

# --- Metas .PHONY ---
.PHONY: help setup install test clean eda mlflow-ui start-server start-flows run-experiment dry-run

# --- Comandos de Setup e Desenvolvimento ---

help: ## Mostra esta mensagem de ajuda
	@echo "Comandos disponíveis para o projeto de TCC:"
	@echo "------------------------------------------------"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'
	@echo ""
	@echo "Fluxo de Trabalho Sugerido (em terminais separados):"
	@echo "1. make mlflow-ui        # Inicia a UI do MLflow para ver os resultados."
	@echo "2. make start-server       # Inicia a API e UI do Prefect."
	@echo "3. make start-flows        # Deixa seus fluxos 'servidos' e prontos para serem executados."
	@echo "4. make run-experiment   # Dispara a campanha completa de experimentos."
	@echo "   ou 'make dry-run'      # Dispara uma versão de teste rápida."


setup: install ## Comando principal de setup: instala dependências.

install: ## Instala as dependências de requirements.txt.
	@echo "--> Instalando dependências de requirements.txt..."
	pip install -r requirements.txt
	@echo "--> Instalação concluída."

test: ## Executa a suite de testes com pytest
	@echo "--> Executando testes..."
	pytest

clean: ## Remove arquivos temporarios e caches
	@echo "--> Limpando arquivos temporarios..."
	@find . -type f -name "*.pyc" -delete; find . -type d -name "__pycache__" -exec rm -rf {} +; find . -type d -name ".pytest_cache" -exec rm -rf {} +; find . -type f -name "*.db" -delete
	@echo "--> Limpeza concluida."

eda: ## Executa o script de Analise Exploratória de Dados
	@echo "--> Executando Analise Exploratória de Dados (EDA)..."
	$(PYTHON) notebooks/1_Data_Exploration.ipynb

mlflow-ui: ## Inicia a interface de usuario do MLflow
	@echo "--> Iniciando MLflow UI em http://1227.0.0.1:5000"
	mlflow ui

# --- Comandos da Pipeline de Experimentos (Prefect) ---

start-server: ## Inicia o servidor da API do Prefect. DEIXE RODANDO EM UM TERMINAL.
	@echo "--> Iniciando servidor da API do Prefect. A UI estará em http://127.0.0.1:4200."
	prefect server start

start-flows: ## Inicia o processo que serve os deployments do Prefect. DEIXE RODANDO EM UM TERMINAL.
	@echo "--> Servindo os deployments. Este processo se conectará à API do Prefect."
	$(PYTHON) pipelines/flows/main_experiment.py

run-experiment: ## Dispara a execução da campanha COMPLETA de experimentos. RODE EM OUTRO TERMINAL.
	@echo "--> Disparando o Experimento COMPLETO..."
	prefect deployment run 'Main TCC Experiment Flow/main-experiment-flow'

dry-run: ## Dispara uma execução RÁPIDA (dry-run). RODE EM OUTRO TERMINAL.
	@echo "--> Disparando o Dry-Run (teste rápido)..."
	prefect deployment run 'Main TCC Experiment Flow/dry-run-flow'