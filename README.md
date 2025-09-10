# Projeto de TCC: Previsão de PM2.5 com Modelos de Deep Learning

Este repositório contém o código para um projeto de TCC que treina, otimiza e compara diferentes arquiteturas de Deep Learning (LSTM, Seq2Seq com Atenção) para a previsão de séries temporais de concentração de PM2.5. O projeto utiliza um dataset pré-processado e imputado pelo modelo SAITS.

O código foi estruturado seguindo princípios modernos de MLOps para garantir modularidade, configurabilidade, reprodutibilidade e facilidade de extensão.

## Tecnologias e Princípios

*   **PyTorch Lightning:** Para padronizar e simplificar os loops de treinamento, validação e teste.
*   **Hydra:** Para gerenciamento de configurações de forma limpa e flexível, permitindo a alteração de qualquer parâmetro via linha de comando.
*   **MLflow:** Para rastreamento de experimentos, incluindo parâmetros, métricas e artefatos de modelo.
*   **Optuna:** Para otimização de hiperparâmetros de forma eficiente.
*   **Estrutura Modular:** O código é desacoplado em módulos de dados, modelos e treinamento, facilitando a manutenção e a adição de novas arquiteturas.
*   **Código Limpo:** Uso de uma classe base (`BaseLightningModule`) para encapsular lógicas repetitivas, mantendo os módulos de modelo focados em suas arquiteturas específicas.
*   **Testes:** Testes de unidade e de sanidade para garantir a corretude e a confiabilidade do código.

## Estrutura do Projeto

```
.
├── configs/              # Arquivos de configuração (Hydra)
│   ├── config.yaml       # Configuração principal e defaults
│   └── model/            # Configurações específicas de cada modelo
├── data/                 # Módulos de processamento e criação de Datasets
│   ├── datasets.py
│   └── processing.py
├── models/               # Definições das arquiteturas e LightningModules
│   ├── base.py           # Classe base para todos os LightningModules
│   ├── lstm_direct.py
│   └── ...               # Outros arquivos de modelo
├── notebooks/            # Notebooks para análise e visualização
│   ├── 1_data_exploration.py
│   └── 2_model_analysis.py
├── training/             # Scripts para orquestrar os experimentos
│   ├── run_final_training.py
│   └── run_optimization.py
├── tests/                # Testes de unidade e de sanidade
├── requirements.txt      # Dependências do projeto
├── Makefile              # Comandos de atalho para tarefas comuns
└── mlruns/               # Diretório gerado pelo MLflow para os experimentos
```

## Como Executar o Projeto

### 1. Pré-requisitos

-   Python 3.9+
-   Git
-   Opcional: [GNU Make](https://www.gnu.org/software/make/) para usar os atalhos do `Makefile`.

### 2. Instalação

```bash
# Clone o repositório
git clone <URL_DO_SEU_REPOSITORIO>
cd <NOME_DO_REPOSITORIO>

# Crie e ative um ambiente virtual
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate

# Instale as dependências
pip install -r requirements.txt
```

### 3. Preparação dos Dados

Este projeto depende de um arquivo CSV com os dados já imputados.

1.  **Gere os dados:** Use os scripts do diretório `SAITS-main` para gerar o arquivo `dataset_imputado_final_desde_2016.csv`.
2.  **Configure o caminho:** Abra `configs/config.yaml` e ajuste `data.data_root` e `data.imputed_csv_name` para apontar para o seu arquivo de dados.

### 4. Análise Exploratória dos Dados (Opcional)

Para entender os dados de entrada antes do treinamento, execute o script de exploração. Ele salvará gráficos e estatísticas na pasta `notebooks/outputs/`.

```bash
python notebooks/1_data_exploration.py
# ou com Makefile:
make eda
```

### 5. Otimização de Hiperparâmetros (Optuna)

Para encontrar os melhores hiperparâmetros para um modelo, use o script `run_optimization.py`. O Hydra permite selecionar o modelo e sobrescrever parâmetros facilmente.

```bash
# Otimizar o modelo Encoder-Decoder com Atenção (padrão no config.yaml)
python training/run_optimization.py
# ou com Makefile:
make optimize model=seq2seq_attention

# Otimizar o LSTM Recursivo com 20 trials
python training/run_optimization.py model=lstm_recursive optimization.n_trials=20
# ou com Makefile:
make optimize model=lstm_recursive n_trials=20
```
Os resultados são salvos em um arquivo `.db` e registrados no MLflow.

### 6. Treinamento Final

Após a otimização, atualize os hiperparâmetros no arquivo de configuração correspondente em `configs/model/` e execute o treinamento final.

```bash
# Treinar o modelo LSTM Direto
python training/run_final_training.py model=lstm_direct

# Treinar o modelo de Atenção com um batch size diferente
python training/run_final_training.py model=seq2seq_attention training.batch_size_train=64
# ou com Makefile:
make train model=seq2seq_attention batch_size=64
```

### 7. Análise de Resultados (MLflow e Notebooks)

1.  **Inicie a UI do MLflow:**
    ```bash
    mlflow ui
    # ou com Makefile:
    make mlflow-ui
    ```
    Abra `http://127.0.0.1:5000` para ver os resultados.

2.  **Análise Detalhada:**
    *   No MLflow, encontre a execução do seu treinamento final e copie o caminho para a pasta `artifacts` (ex: `mlruns/1/xxxxxxxx/artifacts`).
    *   Abra o script `notebooks/2_model_analysis.py` e cole o caminho na variável `EXPERIMENT_PATH`.
    *   Execute o script para gerar gráficos detalhados das previsões:
        ```bash
        python notebooks/2_model_analysis.py
        ```

### 8. Executando os Testes

Para garantir a integridade do código, execute a suíte de testes:

```bash
pytest
# ou com Makefile:
make test
```
