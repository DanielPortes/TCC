# Makefile para facilitar o gerenciamento do projeto de TCC de previsao de PM2.5

# --- Variaveis ---
# Define o interpretador Python a ser usado. Pega do ambiente virtual se ativo.
PYTHON = python3
# Define o modelo padrao para os comandos de treino e otimizacao.
# Pode ser sobrescrito na linha de comando, ex: make train model=lstm_direct
MODEL ?= seq2seq_attention

# --- Metas .PHONY ---
# Declara que estas metas nao sao arquivos, para que o Make as execute sempre.
.PHONY: help install test clean eda optimize train mlflow-ui

# --- Comandos Principais ---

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
	$(PYTHON) -m pytest

clean: ## Remove arquivos temporarios e caches
	@echo "--> Limpando arquivos temporarios..."
	@find . -type f -name "*.pyc" -delete
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d -name ".pytest_cache" -exec rm -rf {} +
	@find . -type f -name "*.db" -delete
	@echo "--> Limpeza concluida."

eda: ## Executa o script de Analise Exploratória de Dados
	@echo "--> Executando Analise Exploratória de Dados (EDA)..."
	$(PYTHON) notebooks/1_data_exploration.py

optimize: ## Executa a otimizacao de hiperparâmetros com Optuna
	@echo "--> Otimizando o modelo: $(MODEL)..."
	$(PYTHON) -m training.run_optimization model=$(MODEL) $(filter-out $@,$(MAKECMDGOALS))
	@echo "--> Otimizacao para $(MODEL) concluida."

train: ## Executa o treinamento final de um modelo
	@echo "--> Treinando o modelo: $(MODEL)..."
	$(PYTHON) -m training.run_final_training model=$(MODEL) $(filter-out $@,$(MAKECMDGOALS))
	@echo "--> Treinamento de $(MODEL) concluido."

mlflow-ui: ## Inicia a interface de usuario do MLflow
	@echo "--> Iniciando MLflow UI em http://127.0.0.1:5000"
	@mlflow ui

# A linha `$(filter-out $@,$(MAKECMDGOALS))` é um truque para passar argumentos
# extras da linha de comando para o script Python. Por exemplo:
# `make train training.batch_size_train=64` passara `training.batch_size_train=64` para o script.
