# ==== CONFIG BÁSICA ==========================================================
SHELL := /bin/bash
VENV  ?= .venv
PY    ?= $(VENV)/bin/python
PREFECT := $(VENV)/bin/prefect

# Endereços de Serviço
API_URL := http://127.0.0.1:4200/api
SERVER_HOST := 0.0.0.0
SERVER_PORT := 4200
MLFLOW_URI := http://127.0.0.1:5000

# Variáveis de Ambiente CRÍTICAS para o WSL e Python
export PREFECT_API_URL := $(API_URL)
export MLFLOW_TRACKING_URI := $(MLFLOW_URI)
export PREFECT_HOME := $(shell pwd)
# AQUI: Garante que o root do projeto é o diretório atual
export PROJECT_ROOT := $(shell pwd)
export PYTHONPATH := $(PROJECT_ROOT):$(PYTHONPATH)

export HYDRA_FULL_ERROR := 1
export CUBLAS_WORKSPACE_CONFIG := :4096:8

# Configurações do Prefect Worker
POOL_NAME := process-pool-local
FLOW_NAME := Main TCC Experiment Flow

# ==== AJUDA =================================================================
.PHONY: help
help:
	@echo "=============== TCC PM2.5 Pipeline ==============="
	@echo "  make start-services   -> Inicia Infra (MLflow + Prefect)"
	@echo "  make nuke-db          -> 🧨 RESETA DB DO ZERO (Use se der erro 500)"
	@echo "  make start-worker     -> Inicia Worker"
	@echo "  make dry-run          -> Roda teste rápido"

# ==== UTILITÁRIOS PYTHON ===================================================
$(shell mkdir -p scripts/utils)

# ==== CONFIGURAÇÃO E SERVIÇOS ==============================================

.PHONY: setup-prefect-profile
setup-prefect-profile:
	@echo "--> ⚙️  Configurando perfil local..."
	@$(PREFECT) config set PREFECT_API_URL=$(API_URL) >/dev/null
	@$(PREFECT) config set PREFECT_UI_URL=http://127.0.0.1:4200 >/dev/null

.PHONY: mlflow-server
mlflow-server:
	@echo "--> 📊 Iniciando MLflow Server..."
	@mkdir -p .logs .pids
	$(VENV)/bin/mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts

.PHONY: prefect-server
prefect-server: setup-prefect-profile
	@echo "--> 🌪️  Iniciando Prefect Server..."
	@mkdir -p .logs .pids
	$(PREFECT) server start --host $(SERVER_HOST) --port $(SERVER_PORT)

.PHONY: start-services
start-services: setup-prefect-profile
	@echo "--> Criando logs..."
	@mkdir -p .logs .pids

	@echo "--> 📊 Iniciando MLflow..."
	@if [ ! -f .pids/mlflow.pid ] || ! kill -0 $$(cat .pids/mlflow.pid) 2>/dev/null; then \
		nohup $(VENV)/bin/mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts > .logs/mlflow.log 2>&1 & echo $$! > .pids/mlflow.pid; \
	else \
		echo "    ⚠️  MLflow já rodando."; \
	fi

	@echo "--> 🌪️  Iniciando Prefect..."
	@if [ ! -f .pids/prefect.pid ] || ! kill -0 $$(cat .pids/prefect.pid) 2>/dev/null; then \
		nohup $(PREFECT) server start --host $(SERVER_HOST) --port $(SERVER_PORT) > .logs/prefect.log 2>&1 & echo $$! > .pids/prefect.pid; \
		echo "    ⏳ Aguardando Prefect API subir em $(API_URL)..."; \
		for i in {1..30}; do \
			if curl -s -o /dev/null $(API_URL)/health; then \
				echo "    ✅ Prefect está ONLINE!"; \
				break; \
			fi; \
			echo -n "."; \
			sleep 1; \
		done; \
	else \
		echo "    ⚠️  Prefect já rodando."; \
	fi

.PHONY: nuke-db
nuke-db:
	@echo "--> 🧨 MODO NUKE: Parando processos na força bruta..."
	@-fuser -k $(SERVER_PORT)/tcp >/dev/null 2>&1 || true
	@-fuser -k 5000/tcp >/dev/null 2>&1 || true
	@-pkill -f "prefect" || true
	@-pkill -f "mlflow" || true
	@sleep 2
	@echo "--> Deletando bancos de dados e artefatos..."
	@rm -rf prefect.db prefect.db-shm prefect.db-wal
	@rm -rf ~/.prefect/prefect.db
	@rm -rf mlflow.db optuna_studies.db
	@rm -rf mlruns mlartifacts checkpoints locks
	@rm -rf 0 1 2 3 4 5 6 7 8 9
	@$(MAKE) clean
	@echo "    ✅ Limpeza COMPLETA concluída."

.PHONY: stop-services
stop-services:
	@echo "--> 🛑 Parando servidores..."
	@-kill $$(cat .pids/mlflow.pid) 2>/dev/null || true
	@-rm .pids/mlflow.pid 2>/dev/null || true
	@-kill $$(cat .pids/prefect.pid) 2>/dev/null || true
	@-rm .pids/prefect.pid 2>/dev/null || true
	@echo "    Servidores parados."

.PHONY: reset-queue
reset-queue:
	@echo "--> 🚑 Limpando fila..."
	@$(PY) scripts/utils/manage_queue.py


# ==== WORKER E DEPLOYMENTS ===================================================
.PHONY: apply-deployments
apply-deployments:
	@echo "--> Garantindo work pool '$(POOL_NAME)'..."
	@# Removido o >/dev/null para vermos erros se ocorrerem
	@$(PREFECT) work-pool create $(POOL_NAME) --type process --overwrite || echo "⚠️  Pool já existe ou erro ao criar (ignorando se server estiver ok)"
	@echo "--> Aplicando deployments..."
	@$(PREFECT) deploy --all

.PHONY: start-worker
start-worker:
	@echo "--> 🕵️  Verificando deployments..."
	@$(MAKE) apply-deployments
	@echo "--> 🔒 Configurando limite de concorrência..."
	@$(PREFECT) work-pool update $(POOL_NAME) --concurrency-limit 1 >/dev/null 2>&1 || true
	@echo "--> 👷 INICIANDO WORKER..."
	$(PREFECT) worker start --pool $(POOL_NAME)

.PHONY: restart-worker
restart-worker:
	@echo "--> 🔄 Reiniciando Worker..."
	@-pkill -f "prefect worker" || true
	@sleep 1
	@$(MAKE) apply-deployments
	$(PREFECT) worker start --pool $(POOL_NAME)

# ==== DISPARADORES ===========================================================
.PHONY: dry-run
dry-run:
	@echo "--> 🧪 Disparando Dry-Run..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/dry-run-flow"

.PHONY: run-single-config
run-single-config:
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config"

.PHONY: quick-run-lstm-direct
quick-run-lstm-direct:
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name=quick_run_lstm_direct

.PHONY: clean
clean:
	@echo "--> 🧹 Limpando lixo..."
	@rm -rf .pids .logs __pycache__ .pytest_cache .coverage .locks
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".hydra" -exec rm -rf {} + 2>/dev/null || true