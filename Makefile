# Arquivo: Makefile

# --- Configurações ---
PYTHON = python

# --- Configurações do PostgreSQL (via Docker) ---
POSTGRES_CONTAINER_NAME = tcc-prefect-postgres
POSTGRES_USER = prefect
POSTGRES_PASSWORD = prefect
POSTGRES_DB = prefect
PREFECT_DB_URL = "postgresql+asyncpg://$(POSTGRES_USER):$(POSTGRES_PASSWORD)@localhost:5432/$(POSTGRES_DB)"

# --- Metas .PHONY ---
.PHONY: help setup install test clean eda mlflow-ui analyze start-server-postgres start-server-sqlite db-up db-down db-clean start-flows run-experiment dry-run quick-run-all

# --- Ajuda e Comandos de Setup ---

help: ## Mostra esta mensagem de ajuda com o fluxo de trabalho recomendado
	@echo "Comandos disponíveis para o projeto de TCC (com PostgreSQL para WSL):"
	@echo "-----------------------------------------------------------------"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-30s %s\n", $$1, $$2}'
	@echo ""
	@echo "FLUXO DE TRABALHO RECOMENDADO (em terminais WSL separados):"
	@echo "1. make start-server-postgres  # Inicia o DB PostgreSQL e o servidor Prefect."
	@echo "2. make start-flows          # Deixa seus fluxos prontos para serem executados."
	@echo "3. Escolha uma das opções de execução:"
	@echo "   - 'make run-experiment'    # Dispara a campanha COMPLETA de experimentos."
	@echo "   - 'make dry-run'           # Dispara uma versão de teste RÁPIDA da campanha."
	@echo "   - 'make quick-run-lstm-direct' # Testa rapidamente UM modelo específico."
	@echo "   - 'make quick-run-all'     # Testa rapidamente TODOS os modelos."
	@echo "4. make analyze            # Após a execução, gera os gráficos comparativos."
	@echo ""
	@echo "Para parar tudo:"
	@echo "- Use Ctrl+C nos terminais do 'start-server-postgres' e 'start-flows'."
	@echo "- Rode 'make db-down' para parar o container do banco de dados."

setup: install ## Comando principal de setup: instala dependências.

install: ## Instala as dependências de requirements.txt.
	@echo "--> Instalando dependências de requirements.txt..."
	pip install -r requirements.txt
	@echo "--> Instalação concluída."

# --- Comandos da Pipeline de Experimentos (Prefect) ---

start-server-postgres: db-up ## Inicia o servidor da API do Prefect usando PostgreSQL (RECOMENDADO)
	@echo "--> Iniciando servidor da API do Prefect com backend PostgreSQL..."
	@echo "    Usando URL: $(PREFECT_DB_URL)"
	@echo "    UI estará em http://127.0.0.1:4200"
	PREFECT_API_DATABASE_CONNECTION_URL=$(PREFECT_DB_URL) prefect server start

start-flows: ## Inicia o processo que serve os deployments do Prefect.
	@echo "--> Servindo os deployments. Este processo se conectará à API do Prefect."
	$(PYTHON) pipelines/flows/main_experiment.py

run-experiment: ## Dispara a execução da campanha COMPLETA de experimentos.
	@echo "--> Disparando o Experimento COMPLETO..."
	prefect deployment run 'Main TCC Experiment Flow/main-experiment-flow'

dry-run: ## Dispara uma execução RÁPIDA (dry-run) de teste da campanha.
	@echo "--> Disparando o Dry-Run (teste rápido)..."
	prefect deployment run 'Main TCC Experiment Flow/dry-run-flow'

# --- Comandos de Teste Rápido ---

# Lista dos modelos para o comando 'quick-run-all'
QUICK_RUN_MODELS = lstm_direct lstm_recursive seq2seq_basic seq2seq_attention seq2seq_attention_residual

# Gera os alvos para cada modelo individualmente
define QUICK_RUN_TEMPLATE
quick-run-$(1): ## Executa um teste rápido para o modelo $(1).
	@echo "--> Disparando teste rápido para o modelo: $(1)..."
	prefect deployment run 'Main TCC Experiment Flow/run-single-config' --param config_name="quick_run_$(1)"

endef
$(foreach model,$(QUICK_RUN_MODELS),$(eval $(call QUICK_RUN_TEMPLATE,$(model))))

quick-run-all: $(foreach model,$(QUICK_RUN_MODELS),quick-run-$(model))
	@echo "--> Todos os testes rápidos foram disparados."

# --- Gerenciamento do Banco de Dados (Docker) ---

db-up: ## Cria e/ou inicia o container PostgreSQL (idempotente).
	@echo "--> Garantindo que o container PostgreSQL '${POSTGRES_CONTAINER_NAME}' esteja em execução..."
	@if ! command -v docker > /dev/null; then \
		echo "ERRO: O comando 'docker' não foi encontrado. Verifique se o Docker Desktop está instalado e integrado ao WSL."; \
		exit 1; \
	fi
	@if ! docker info > /dev/null 2>&1; then \
		echo "ERRO: Não foi possível conectar ao daemon do Docker. Verifique se o Docker Desktop está em execução."; \
		exit 1; \
	fi
	@if [ $$(docker ps -q -f name=^/${POSTGRES_CONTAINER_NAME}$$) ]; then \
		echo "    Container já está em execução."; \
	elif [ $$(docker ps -aq -f status=exited -f name=^/${POSTGRES_CONTAINER_NAME}$$) ]; then \
		echo "    Container existe mas está parado. Iniciando..."; \
		docker start ${POSTGRES_CONTAINER_NAME}; \
	else \
		echo "    Container não encontrado. Criando e iniciando um novo..."; \
		docker run -d --name ${POSTGRES_CONTAINER_NAME} \
			-e POSTGRES_USER=$(POSTGRES_USER) \
			-e POSTGRES_PASSWORD=$(POSTGRES_PASSWORD) \
			-e POSTGRES_DB=$(POSTGRES_DB) \
			-p 5432:5432 \
			--restart unless-stopped \
			-v ${POSTGRES_CONTAINER_NAME}_data:/var/lib/postgresql/data \
			postgres:15; \
	fi
	@echo "--> Aguardando o PostgreSQL ficar pronto para aceitar conexões..."
	@until docker exec ${POSTGRES_CONTAINER_NAME} pg_isready -U $(POSTGRES_USER) -d $(POSTGRES_DB) -q; do \
		sleep 1; \
	done
	@echo "--> PostgreSQL está pronto."

db-down: ## Para o container do PostgreSQL.
	@echo "--> Parando o container PostgreSQL..."
	-docker stop ${POSTGRES_CONTAINER_NAME}
	@echo "    Container parado."

db-clean: ## CUIDADO: Para e REMOVE o container e TODOS os dados do PostgreSQL.
	@echo "!!! ATENÇÃO: Este comando irá apagar PERMANENTEMENTE o container e todos os dados do Prefect !!!"
	@read -p "    Você tem certeza que quer continuar? (y/N) " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		echo "--> Parando e removendo o container..."; \
		-docker stop ${POSTGRES_CONTAINER_NAME} >/dev/null 2>&1; \
		-docker rm ${POSTGRES_CONTAINER_NAME} >/dev/null 2>&1; \
		echo "--> Removendo o volume de dados..."; \
		-docker volume rm ${POSTGRES_CONTAINER_NAME}_data >/dev/null 2>&1; \
		echo "--> Limpeza concluída."; \
	else \
		echo "    Operação cancelada."; \
	fi

# --- Comandos Legados e de Desenvolvimento ---

test: ## Executa a suite de testes com pytest.
	pytest

clean: ## Remove arquivos temporários e caches do Python.
	@find . -type f -name "*.pyc" -delete; find . -type d -name "__pycache__" -exec rm -rf {} +; find . -type d -name ".pytest_cache" -exec rm -rf {} +
	@echo "--> Limpeza de caches do Python concluída."

eda: ## Executa o script de Análise Exploratória de Dados.
	$(PYTHON) notebooks/1_Data_Exploration.ipynb

mlflow-ui: ## Inicia a interface de usuário do MLflow.
	mlflow ui

analyze: ## Executa o script de análise comparativa dos resultados do MLflow.
	$(PYTHON) analysis/compare_runs.py

start-server-sqlite: ## Inicia o servidor Prefect com SQLite (NÃO RECOMENDADO).
	@echo "--> Iniciando servidor da API do Prefect com backend SQLite..."
	prefect server start