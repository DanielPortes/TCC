# File: setup.py (Versão ligeiramente melhorada)

from pathlib import Path

import setuptools

def get_requirements(file_path: str = "requirements.txt"):
    requirements = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                requirements.append(line)
    return requirements

readme_path = Path("README.md")
long_description = (
    readme_path.read_text(encoding="utf-8")
    if readme_path.exists()
    else "Pipeline de MLOps para experimentação na previsão de PM2.5."
)

setuptools.setup(
    name="tcc-pm25-pipeline",
    version="0.1.0",
    author="<Seu Nome>",
    author_email="<Seu Email>",
    description="Pipeline de MLOps para experimentação na previsão de PM2.5.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="<URL do seu repositório no GitHub>",
    # A linha abaixo é a chave: ela encontra todos os pacotes automaticamente
    packages=setuptools.find_packages(exclude=["tests*", "notebooks*"]),
    install_requires=get_requirements(),
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
