FROM python:3.9-slim-bullseye
WORKDIR /opt/prefect/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
