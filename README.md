# Previsão de Concentração de PM2.5 com Deep Learning e MLOps

Este repositório contém o código de um Trabalho de Conclusão de Curso (TCC) focado na previsão de séries temporais de concentração de PM2.5. O projeto implementa, otimiza e compara diversas arquiteturas de Deep Learning (LSTM, Seq2Seq com Atenção) utilizando uma estrutura moderna de MLOps para garantir reprodutibilidade, escalabilidade e análise robusta dos experimentos.

## Visão Geral da Arquitetura

O projeto é construído sobre um pipeline automatizado que gerencia todo o ciclo de vida do modelo, desde os dados brutos até a análise comparativa dos resultados.

-   **Orquestração de Pipeline:** **Prefect** é usado para definir e executar fluxos de trabalho complexos, como a preparação de dados e o treinamento de múltiplos modelos em sequência.
-   **Gerenciamento de Configuração:** **Hydra** permite uma configuração flexível e modular. Todas as variáveis do experimento (modelo, features, janelas de tempo, etc.) são definidas em arquivos `.yaml`, permitindo a execução de diferentes cenários sem alterar o código.
-   **Rastreamento de Experimentos:** **MLflow** registra todos os detalhes de cada execução: parâmetros, métricas de treino/validação/teste, artefatos (modelos, gráficos de atenção, previsões) e organiza os experimentos em uma interface web para fácil comparação.
-   **Treinamento de Modelos:** **PyTorch Lightning** padroniza e simplifica o código de treinamento, permitindo focar na arquitetura do modelo.
-   **Otimização de Hiperparâmetros:** **Optuna** é integrado ao pipeline para buscar os melhores hiperparâmetros para cada arquitetura de modelo de forma automática.
-   **Automação:** Um **Makefile** fornece comandos de atalho para simplificar tarefas comuns como instalação, execução de experimentos e visualização de resultados.

---

## Estrutura do Projeto

```
.
├── configs/              # Arquivos de configuração (Hydra) para cada componente
├── data/                 # Dados brutos, processados e scripts de manipulação
├── pipelines/            # Definição dos fluxos e tarefas do Prefect
│   ├── flows/            # Fluxos principais (ex: main_experiment.py)
│   └── tasks/            # Tarefas atômicas (ex: imputar dados, treinar modelo)
├── runtime/              # Saídas locais rastreáveis de execução (logs, relatórios, checkpoints, Optuna)
├── src/                  # Código-fonte principal do projeto
│   ├── data/             # Módulos de Datasets e processamento
│   ├── models/           # Arquiteturas de modelo e LightningModules
│   └── training/         # Lógica de treinamento, callbacks e otimização
├── tests/                # Testes de unidade
├── Makefile              # Comandos de atalho para o fluxo de trabalho
├── prefect.yaml          # Definição de deployments para o Prefect
└── requirements.txt      # Dependências do projeto
```

---

## Fluxo de Trabalho e Execução

Este projeto foi projetado para ser executado em um ambiente Linux ou WSL (Windows Subsystem for Linux) com uma GPU NVIDIA configurada.

### 1. Pré-requisitos

-   Python 3.9+
-   Git
-   NVIDIA Driver com suporte a CUDA 12.1+
-   [GNU Make](https://www.gnu.org/software/make/) (geralmente pré-instalado no Linux/WSL)

### 2. Instalação

O processo de setup é simplificado pelo `Makefile`.

```bash
# 1. Clone o repositório
git clone <URL_DO_REPOSITORIO>
cd <NOME_DO_REPOSITORIO>

# 2. Execute o comando de setup.
# Ele criará um ambiente virtual, instalará o PyTorch com suporte a CUDA
# e todas as outras dependências.
make setup
```

### 3. Executando os Experimentos

O fluxo de trabalho é gerenciado por terminais separados para maior clareza.

**Terminal 1: Iniciar o Servidor MLflow**

O servidor MLflow centraliza todos os resultados e artefatos.

```bash
# Ative o ambiente virtual
source .venv/bin/activate

# Inicie o servidor MLflow
make mlflow-up
```

Acesse a interface do MLflow em [http://127.0.0.1:5000](http://127.0.0.1:5000) para acompanhar os experimentos.

**Terminal 2: Executar os Pipelines do Prefect**

Com o MLflow rodando, você pode disparar os experimentos.

```bash
# Ative o ambiente virtual
source .venv/bin/activate

# Opção A: Execução de Teste Rápido (Dry-Run)
# Roda uma versão reduzida da campanha para validar o pipeline. Dura poucos minutos.
make dry-run

# Opção B: Execução da Campanha Completa
# Roda todas as combinações definidas em configs/config.yaml. Pode levar horas.
make run-experiment

# Opção C: Execução Rápida de um Modelo Específico
# Útil para depurar ou testar uma arquitetura isoladamente.
make quick-run-lstm-direct
make quick-run-seq2seq-attention
```

Cada execução irá:
1.  Criar um "Parent Run" no MLflow para agrupar os resultados.
2.  Orquestrar as tarefas (preparação de dados, treinamento, etc.) via Prefect.
3.  Gerar um relatório consolidado em Markdown como um artefato no MLflow.

### 4. Análise e Limpeza

-   **Analisar Resultados:** A melhor forma de analisar os resultados é através da **UI do MLflow**. O relatório final gerado ao final de cada campanha também oferece um resumo comparativo excelente.
-   **Parar o Servidor:** Para desligar o servidor MLflow, execute:
    ```bash
    make mlflow-down
    ```
-   **Limpeza:** Para remover caches e arquivos temporários:
    ```bash
    make clean
    ```

---

## Modelos Implementados

O projeto compara as seguintes arquiteturas:

-   **LSTM Direto:** Um modelo LSTM que prevê toda a sequência de saída de uma só vez. Inclui uma camada de *attention pooling* opcional sobre os outputs do LSTM.
-   **LSTM Recursivo:** Um modelo que prevê um passo de cada vez, usando sua própria previsão anterior como entrada para o passo seguinte.
-   **Seq2Seq Básico:** Uma arquitetura Encoder-Decoder clássica com LSTMs.
-   **Seq2Seq com Atenção:** Um modelo Encoder-Decoder aprimorado com um mecanismo de atenção aditiva, permitindo que o decoder foque em partes relevantes da sequência de entrada.
    -   **Variações:** Inclui implementações com encoder bidirecional, conexões residuais e *Scheduled Sampling* (decaimento do *teacher forcing*) para mitigar o *exposure bias*.

---

## Testes

Para garantir a qualidade e a corretude do código, execute a suíte de testes unitários:

```bash
make test
```
