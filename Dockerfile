# File: Dockerfile

# Use uma imagem base oficial do Python
FROM python:3.9-slim-bullseye

# Define o diretório de trabalho dentro do contêiner
WORKDIR /opt/prefect/app

# Copia o arquivo de dependências primeiro para aproveitar o cache do Docker
COPY requirements.txt .

# Instala as dependências
RUN pip install --no-cache-dir -r requirements.txt

# Copia todo o código do projeto para o diretório de trabalho
COPY . .

# O Prefect worker fornecerá o comando para executar o fluxo.
# CMD ["prefect", "worker", "start", "--pool", "tcc-docker-pool"]