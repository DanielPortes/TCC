# setup.py

import setuptools

def get_requirements(file_path: str = "requirements.txt"):
    """Lê o arquivo requirements.txt e retorna uma lista de dependências."""
    requirements = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Ignora comentários e linhas vazias
            if line and not line.startswith("#"):
                requirements.append(line)
    return requirements

setuptools.setup(
    name="tcc-pm25-pipeline",
    version="0.1.0",
    author="<Seu Nome>",
    author_email="<Seu Email>",
    description="Pipeline de MLOps para experimentação na previsão de PM2.5.",
    long_description=open("README.md", "r", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="<URL do seu repositório no GitHub>",
    # Informa ao setuptools que o código-fonte está em 'src/'
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
    # Instala as dependências listadas em requirements.txt
    install_requires=get_requirements(),
    python_requires=">=3.9",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)