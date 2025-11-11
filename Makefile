# ==== CONFIG BÁSICA ==========================================================
SHELL := /bin/bash
VENV  ?= .venv
PY    ?= $(VENV)/bin/python
PREFECT := $(VENV)/bin/prefect

# Variáveis de ambiente para os serviços.
export PREFECT_API_URL := http://127.0.0.1:4200/api
export MLFLOW_TRACKING_URI := http://127.0.0.1:5000

# Nome do Work Pool definido no prefect.yaml
POOL_NAME := process-pool-local

# Nome do fluxo principal, conforme definido no decorator @flow
FLOW_NAME := Main TCC Experiment Flow


# ==== AJUDA =================================================================
.PHONY: help
help:
	@echo "=============== TCC PM2.5 Pipeline - Comandos Disponíveis ==============="
	@echo ""
	@echo "  Gerenciamento de Serviços:"
	@echo "    make start-services     -> Inicia os servidores do MLflow e Prefect em background."
	@echo "    make stop-services      -> Para os servidores do MLflow e Prefect."
	@echo ""
	@echo "  Execução do Pipeline (requer serviços e worker rodando):"
	@echo "    make start-worker       -> Aplica os deployments e inicia um worker do Prefect."
	@echo "    make dry-run            -> Dispara uma execução de teste rápida do pipeline."
	@echo "    make run-experiment     -> Dispara a campanha COMPLETA de experimentos."
	@echo ""
	@echo "  Execuções Rápidas (para depuração de modelos específicos):"
	@echo "    make quick-run-lstm-direct"
	@echo "    make quick-run-lstm-recursive"
	@echo "    make quick-run-seq2seq-basic"
	@echo "    make quick-run-seq2seq-attention"
	@echo "    make quick-run-seq2seq-attention-residual"
	@echo ""
	@echo "  Campanhas Completas por Modelo (64 experimentos cada):"
	@echo "    make run-campaign-lstm-direct"
	@echo "    make run-campaign-lstm-recursive"
	@echo "    make run-campaign-seq2seq-basic"
	@echo "    make run-campaign-seq2seq-attention"
	@echo "    make run-campaign-seq2seq-attention-no-ss"
	@echo "    make run-campaign-seq2seq-attention-bilstm"
	@echo "    make run-campaign-seq2seq-attention-residual"
	@echo ""
	@echo "  Utilitários:"
	@echo "    make status             -> Mostra o status dos deployments e work pools do Prefect."
	@echo "    make clean              -> Remove arquivos temporários (.pids, .logs, __pycache__)."
	@echo "==========================================================================="


# ==== GERENCIAMENTO DE SERVIÇOS ==============================================
.PHONY: start-services
start-services:
	@echo "--> Criando diretórios .logs e .pids..."
	@mkdir -p .logs .pids
	@echo "--> Iniciando servidor MLflow em http://127.0.0.1:5000..."
	@nohup $(VENV)/bin/mlflow server --host 127.0.0.1 --port 5000 > .logs/mlflow.log 2>&1 & echo $$! > .pids/mlflow.pid
	@echo "    Servidor MLflow iniciado (PID: $$(cat .pids/mlflow.pid)). Logs em .logs/mlflow.log"
	@echo "--> Iniciando servidor Prefect em http://127.0.0.1:4200..."
	@nohup $(PREFECT) server start --host 127.0.0.1 --port 4200 > .logs/prefect.log 2>&1 & echo $$! > .pids/prefect.pid
	@echo "    Servidor Prefect iniciado (PID: $$(cat .pids/prefect.pid)). Logs em .logs/prefect.log"

.PHONY: stop-services
stop-services:
	@echo "--> Parando servidores..."
	@if [ -f .pids/mlflow.pid ]; then kill $$(cat .pids/mlflow.pid) 2>/dev/null || true; rm .pids/mlflow.pid; echo "    Servidor MLflow parado."; fi
	@if [ -f .pids/prefect.pid ]; then kill $$(cat .pids/prefect.pid) 2>/dev/null || true; rm .pids/prefect.pid; echo "    Servidor Prefect parado."; fi
	@echo "    Concluído."


# ==== INFRAESTRUTURA E WORKER PREFECT ========================================
.PHONY: apply-deployments
apply-deployments:
	@echo "--> Garantindo que o work pool '$(POOL_NAME)' existe..."
	@$(PREFECT) work-pool inspect $(POOL_NAME) >/dev/null 2>&1 || \
		$(PREFECT) work-pool create $(POOL_NAME) --type process >/dev/null
	@echo "--> Aplicando deployments do prefect.yaml..."
	@# CORREÇÃO: Removida a flag --non-interactive, que não existe no Prefect 3.
	@$(PREFECT) deploy --all --pool $(POOL_NAME)

.PHONY: start-worker
start-worker: apply-deployments
	@echo "--> Iniciando worker no pool '$(POOL_NAME)'. Deixe este terminal aberto."
	@$(PREFECT) worker start --pool $(POOL_NAME)


# ==== EXECUÇÃO DOS EXPERIMENTOS ==============================================
.PHONY: dry-run
dry-run:
	@echo "--> Disparando o Dry-Run (teste rápido) para o worker..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/dry-run-flow"

.PHONY: run-experiment
run-experiment:
	@echo "--> Disparando o Experimento COMPLETO para o worker..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/main-experiment-flow"

# Atalhos para os quick runs definidos nos arquivos de configuração
.PHONY: quick-run-lstm-direct
quick-run-lstm-direct:
	@echo "--> Disparando teste rápido para lstm_direct..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="quick_run_lstm_direct"

.PHONY: quick-run-lstm-recursive
quick-run-lstm-recursive:
	@echo "--> Disparando teste rápido para lstm_recursive..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="quick_run_lstm_recursive"

.PHONY: quick-run-seq2seq-basic
quick-run-seq2seq-basic:
	@echo "--> Disparando teste rápido para seq2seq_basic..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="quick_run_seq2seq_basic"

.PHONY: quick-run-seq2seq-attention
quick-run-seq2seq-attention:
	@echo "--> Disparando teste rápido para seq2seq_attention..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="quick_run_seq2seq_attention"

.PHONY: quick-run-seq2seq-attention-residual
quick-run-seq2seq-attention-residual:
	@echo "--> Disparando teste rápido para seq2seq_attention_residual..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="quick_run_seq2seq_attention_residual"


# ==== CAMPANHAS COMPLETAS POR MODELO (64 experimentos cada) =================
.PHONY: run-campaign-lstm-direct
run-campaign-lstm-direct:
	@echo "--> Disparando campanha completa para LSTM Direct (64 experimentos)..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="campaigns/campaign_lstm_direct"

.PHONY: run-campaign-lstm-recursive
run-campaign-lstm-recursive:
	@echo "--> Disparando campanha completa para LSTM Recursive (64 experimentos)..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="campaigns/campaign_lstm_recursive"

.PHONY: run-campaign-seq2seq-basic
run-campaign-seq2seq-basic:
	@echo "--> Disparando campanha completa para Seq2Seq Basic (64 experimentos)..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="campaigns/campaign_seq2seq_basic"

.PHONY: run-campaign-seq2seq-attention
run-campaign-seq2seq-attention:
	@echo "--> Disparando campanha completa para Seq2Seq Attention (64 experimentos)..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="campaigns/campaign_seq2seq_attention"

.PHONY: run-campaign-seq2seq-attention-no-ss
run-campaign-seq2seq-attention-no-ss:
	@echo "--> Disparando campanha completa para Seq2Seq Attention No SS (64 experimentos)..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="campaigns/campaign_seq2seq_attention_no_ss"

.PHONY: run-campaign-seq2seq-attention-bilstm
run-campaign-seq2seq-attention-bilstm:
	@echo "--> Disparando campanha completa para Seq2Seq Attention BiLSTM (64 experimentos)..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="campaigns/campaign_seq2seq_attention_bilstm"

.PHONY: run-campaign-seq2seq-attention-residual
run-campaign-seq2seq-attention-residual:
	@echo "--> Disparando campanha completa para Seq2Seq Attention Residual (64 experimentos)..."
	@$(PREFECT) deployment run "$(FLOW_NAME)/run-single-config" --param config_name="campaigns/campaign_seq2seq_attention_residual"


# ==== UTILITÁRIOS E LIMPEZA ==================================================
.PHONY: status
status:
	@echo "== Deployments =="
	@$(PREFECT) deployment ls || true
	@echo ""
	@echo "== Work Pools =="
	@$(PREFECT) work-pool ls || true

.PHONY: clean
clean: stop-services
	@echo "--> Removendo arquivos temporários..."
	@rm -rf .pids .logs
	@find . -type d -name "__pycache__" -exec rm -r {} +
	@find . -type d -name ".pytest_cache" -exec rm -r {} +
	@echo "    Limpeza concluída."