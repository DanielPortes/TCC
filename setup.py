# File: setup.py

import setuptools


def get_requirements(file_path: str = "requirements.txt"):
    """
    Lê o arquivo requirements.txt e retorna uma lista de dependências.
    Isso evita a duplicação da lista de dependências entre os dois arquivos.
    """
    requirements = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            # Remove espaços em branco no início/fim da linha
            line = line.strip()
            # Ignora linhas de comentário e linhas vazias
            if line and not line.startswith("#"):
                requirements.append(line)
    return requirements


setuptools.setup(
    # --- Metadados do Pacote ---
    name="tcc-pm25-pipeline",
    version="0.1.0",
    author="Seu Nome Completo",
    author_email="seu.email@dominio.com",
    description="Pipeline de MLOps para experimentação sistemática na previsão de PM2.5 usando Prefect e MLflow.",

    # Lê o README.md para a descrição longa (útil se você publicar o pacote)
    long_description=open("README.md", "r", encoding="utf-8").read(),
    long_description_content_type="text/markdown",

    # URL do repositório do projeto
    url="https://github.com/seu-usuario/seu-repositorio-tcc",

    # --- Configuração do Pacote ---
    # A chave para fazer o `src` layout funcionar.
    # 1. Diz ao setuptools que a raiz dos pacotes está no diretório 'src'.
    package_dir={"": "src"},

    # 2. Encontra automaticamente todos os pacotes (diretórios com __init__.py)
    #    dentro do diretório especificado em `where`.
    packages=setuptools.find_packages(where="src"),

    # --- Dependências ---
    # Lista de dependências necessárias para o projeto funcionar,
    # lida diretamente do arquivo requirements.txt.
    install_requires=get_requirements(),

    # Especifica a versão mínima do Python necessária.
    python_requires=">=3.9",

    # --- Classificadores (Metadados Adicionais) ---
    # Ajuda ferramentas de busca de pacotes como o PyPI a categorizar seu projeto.
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",  # Exemplo de licença
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
)