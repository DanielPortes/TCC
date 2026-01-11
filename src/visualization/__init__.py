# src/visualization/__init__.py
"""
Módulo de visualização e geração de artefatos.

Exporta:
- EvaluationArtifactGenerator: Gera gráficos de teste (final do treinamento)
- LearningCurveCallback: Callback do PyTorch Lightning para log de curvas de aprendizado
"""

from .training_callbacks import LearningCurveCallback
from .test_artifacts import EvaluationArtifactGenerator

__all__ = ["EvaluationArtifactGenerator", "LearningCurveCallback"]
