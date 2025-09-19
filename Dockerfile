# File: Dockerfile

FROM python:3.9-slim-bullseye
WORKDIR /opt/prefect/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# O CMD não é mais necessário aqui, pois o work pool definirá o comando de execução.
# O worker irá executar 'prefect flow-run execute ...' dentro do container.