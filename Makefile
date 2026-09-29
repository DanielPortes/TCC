# ==== CONFIG BÁSICA ==========================================================
SHELL := /bin/bash
VENV  ?= .venv
PY    ?= $(VENV)/bin/python
PREFECT := $(PY) -m prefect
MLFLOW := $(PY) -m mlflow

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
RUN_FLOW := $(FLOW_NAME)/run-single-config

# Configs de execucao (run-single-config)
RUN_CONFIGS := \
	base_config \
	config \
	dry_run_config \
	smoke_test_config \
	quick_run_lstm_direct \
	quick_run_lstm_recursive \
	quick_run_seq2seq_basic \
	quick_run_seq2seq_attention \
	thesis_pm25_cmd_sapo_48x24_seq2seq \
	thesis_pm25_cmd_sapo_48x24_seq2seq_70_15_15 \
	thesis_pm25_barra_longa_centro_48x24_seq2seq_70_15_15 \
	thesis_pm25_cmd_aeroporto_48x24_seq2seq_70_15_15 \
	thesis_pm25_ibirite_cascata_48x24_seq2seq_70_15_15 \
	ablation_new/step0_min_lookback \
	ablation_new/step1_delta_impact \
	ablation_new/step2_imputation_impact \
	ablation_new/step3_architectures \
	ablation_new/step4_temporal_dynamics \
	ablation_new/step5_champion \
	campaigns/campaign_lstm_direct \
	campaigns/campaign_lstm_recursive \
	campaigns/campaign_seq2seq_basic \
	campaigns/campaign_seq2seq_attention

# ==== AJUDA =================================================================
.PHONY: help
help:
	@echo "=============== TCC PM2.5 Pipeline ==============="
	@echo "  make start-services   -> Inicia Infra (MLflow + Prefect)"
	@echo "  make start-stack      -> Inicia Prefect, MLflow e Worker (bg)"
	@echo "  make stop-stack       -> Para Prefect, MLflow e Worker"
	@echo "  make restart-stack    -> Reinicia Prefect, MLflow e Worker"
	@echo "  make nuke-db          -> 🧨 RESETA DB DO ZERO (Use se der erro 500)"
	@echo "  make start-worker     -> Inicia Worker"
	@echo "  make start-worker-bg  -> Inicia Worker em background"
	@echo "  make dry-run          -> Roda teste rápido"
	@echo "  make run-config       -> Roda config via run-single-config (CONFIG=...)"
	@echo "  make list-run-configs -> Lista configs disponiveis"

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
	$(MLFLOW) server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts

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
		nohup setsid $(MLFLOW) server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts > .logs/mlflow.log 2>&1 & echo $$! > .pids/mlflow.pid; \
	else \
		echo "    ⚠️  MLflow já rodando."; \
	fi

	@echo "--> 🌪️  Iniciando Prefect..."
	@if [ ! -f .pids/prefect.pid ] || ! kill -0 $$(cat .pids/prefect.pid) 2>/dev/null; then \
		nohup setsid $(PREFECT) server start --host $(SERVER_HOST) --port $(SERVER_PORT) > .logs/prefect.log 2>&1 & echo $$! > .pids/prefect.pid; \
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
	@if [ -f .pids/mlflow.pid ]; then \
		kill $$(cat .pids/mlflow.pid) 2>/dev/null || true; \
		rm -f .pids/mlflow.pid; \
	fi
	@if [ -f .pids/prefect.pid ]; then \
		kill $$(cat .pids/prefect.pid) 2>/dev/null || true; \
		rm -f .pids/prefect.pid; \
	fi
	@echo "    Servidores parados."

.PHONY: start-stack
start-stack: start-services start-worker-bg

.PHONY: stop-stack
stop-stack: stop-worker stop-services

.PHONY: restart-stack
restart-stack: stop-stack start-stack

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

.PHONY: start-worker-bg
start-worker-bg:
	@echo "--> Verificando deployments..."
	@$(MAKE) apply-deployments
	@echo "--> Configurando limite de concorrencia..."
	@$(PREFECT) work-pool update $(POOL_NAME) --concurrency-limit 1 >/dev/null 2>&1 || true
	@echo "--> Iniciando worker em background..."
	@mkdir -p .logs .pids
	@nohup setsid $(PREFECT) worker start --pool $(POOL_NAME) > .logs/worker.log 2>&1 & echo $$! > .pids/worker.pid

.PHONY: stop-worker
stop-worker:
	@echo "--> Parando worker..."
	@self_pid=$$; \
	if [ -f .pids/worker.pid ]; then \
		pid=$$(cat .pids/worker.pid); \
		if [ "$$pid" != "$$self_pid" ] && ps -p $$pid -o args= 2>/dev/null | grep -q "prefect worker"; then \
			kill $$pid 2>/dev/null || true; \
		else \
			echo "    ⚠️  PID de worker stale (ignorando): $$pid"; \
		fi; \
		rm -f .pids/worker.pid; \
	fi; \
	pids=$$(pgrep -f "prefect worker start --pool $(POOL_NAME)" 2>/dev/null | grep -v $$self_pid || true); \
	if [ -n "$$pids" ]; then \
		kill $$pids 2>/dev/null || true; \
	fi

.PHONY: restart-worker
restart-worker:
	@echo "--> 🔄 Reiniciando Worker..."
	@-pkill -f "prefect worker" || true
	@sleep 1
	@$(MAKE) apply-deployments
	$(PREFECT) worker start --pool $(POOL_NAME)

# ==== EXECUCAO DE CONFIGS ====================================================
.PHONY: list-run-configs
list-run-configs:
	@printf "%s\n" $(RUN_CONFIGS)

.PHONY: run-config
run-config:
	@if [ -z "$(CONFIG)" ]; then \
		echo "Uso: make run-config CONFIG=smoke_test_config"; \
		exit 1; \
	fi
	@$(PREFECT) deployment run "$(RUN_FLOW)" --param config_name=$(CONFIG)

.PHONY: run-base-config
run-base-config:
	@$(MAKE) run-config CONFIG=base_config

.PHONY: run-config-default
run-config-default:
	@$(MAKE) run-config CONFIG=config

.PHONY: run-dry-run-config
run-dry-run-config:
	@$(MAKE) run-config CONFIG=dry_run_config

.PHONY: run-smoke-test
run-smoke-test:
	@$(MAKE) run-config CONFIG=smoke_test_config

.PHONY: run-quick-lstm-direct
run-quick-lstm-direct:
	@$(MAKE) run-config CONFIG=quick_run_lstm_direct

.PHONY: run-quick-lstm-recursive
run-quick-lstm-recursive:
	@$(MAKE) run-config CONFIG=quick_run_lstm_recursive

.PHONY: run-quick-seq2seq-basic
run-quick-seq2seq-basic:
	@$(MAKE) run-config CONFIG=quick_run_seq2seq_basic

.PHONY: run-quick-seq2seq-attention
run-quick-seq2seq-attention:
	@$(MAKE) run-config CONFIG=quick_run_seq2seq_attention

.PHONY: run-ablation-step1-delta
run-ablation-step1-delta:
	@bash scripts/ablation/run_step1_delta_impact.sh

.PHONY: run-ablation-step0-min-lookback
run-ablation-step0-min-lookback:
	@$(MAKE) run-config CONFIG=ablation_new/step0_min_lookback

.PHONY: run-ablation-step2-imputation
run-ablation-step2-imputation:
	@bash scripts/ablation/run_step2_imputation_impact.sh

.PHONY: run-ablation-step2-physics
run-ablation-step2-physics:
	@bash scripts/ablation/run_step2_physics_impact.sh

.PHONY: run-ablation-step3-architectures
run-ablation-step3-architectures:
	@bash scripts/ablation/run_step3_architectures.sh

.PHONY: run-ablation-step4-temporal
run-ablation-step4-temporal:
	@$(MAKE) run-config CONFIG=ablation_new/step4_temporal_dynamics

.PHONY: run-ablation-step5-champion
run-ablation-step5-champion:
	@bash scripts/ablation/run_step5_champion.sh

.PHONY: run-campaign-lstm-direct
run-campaign-lstm-direct:
	@$(MAKE) run-config CONFIG=campaigns/campaign_lstm_direct

.PHONY: run-campaign-lstm-recursive
run-campaign-lstm-recursive:
	@$(MAKE) run-config CONFIG=campaigns/campaign_lstm_recursive

.PHONY: run-campaign-seq2seq-basic
run-campaign-seq2seq-basic:
	@$(MAKE) run-config CONFIG=campaigns/campaign_seq2seq_basic

.PHONY: run-campaign-seq2seq-attention
run-campaign-seq2seq-attention:
	@$(MAKE) run-config CONFIG=campaigns/campaign_seq2seq_attention

# ==== PROTOCOLO EXPERIMENTAL DO TCC (scripts/thesis) ==========================
# Documentacao: docs/PROTOCOLO_EXPERIMENTAL.md. Use GROUP="primary loss extras design_ablation pm10_ablation".
GROUP ?= primary
.PHONY: thesis-plan thesis-datasets thesis-hpo thesis-final thesis-baselines thesis-analyze thesis-smoke
thesis-plan:
	@$(PY) -m scripts.thesis.run_protocol plan --group $(GROUP)

thesis-datasets:
	@$(PY) -m scripts.thesis.run_protocol datasets --group $(GROUP)

thesis-hpo:
	@$(PY) -m scripts.thesis.run_protocol hpo --group $(GROUP)

thesis-final:
	@$(PY) -m scripts.thesis.run_protocol final --group $(GROUP)

thesis-baselines:
	@$(PY) -m scripts.thesis.run_protocol baselines

thesis-analyze:
	@$(PY) -m scripts.thesis.analyze

thesis-smoke:
	@THESIS_OUTPUT_DIR=/tmp/thesis_smoke $(PY) -m scripts.thesis.run_protocol all --group primary --smoke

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
