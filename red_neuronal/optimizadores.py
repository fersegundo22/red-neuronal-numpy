"""
Optimizadores para actualizar los parametros de la red.

  - SGD: Descenso de gradiente estocastico
  - Momentum: SGD con momento (acelera convergencia)
"""

from abc import ABC, abstractmethod
from typing import List

import numpy as np


class Optimizador(ABC):
    """Clase base para optimizadores."""

    @abstractmethod
    def paso(self, parametros: List[np.ndarray],
             gradientes: List[np.ndarray]) -> None:
        """Actualiza los parametros usando sus gradientes."""
        ...


class SGD(Optimizador):
    """Descenso de Gradiente Estocastico."""

    def __init__(self, tasa_aprendizaje: float = 0.01):
        self.lr = tasa_aprendizaje

    def paso(self, parametros: List[np.ndarray],
             gradientes: List[np.ndarray]) -> None:
        for p, g in zip(parametros, gradientes):
            p -= self.lr * g


class Momentum(Optimizador):
    """SGD con momento."""

    def __init__(self, tasa_aprendizaje: float = 0.01, beta: float = 0.9):
        self.lr = tasa_aprendizaje
        self.beta = beta
        self.velocidades = None

    def paso(self, parametros: List[np.ndarray],
             gradientes: List[np.ndarray]) -> None:
        if self.velocidades is None:
            self.velocidades = [np.zeros_like(p) for p in parametros]
        for i, (p, g) in enumerate(zip(parametros, gradientes)):
            self.velocidades[i] = self.beta * self.velocidades[i] + self.lr * g
            p -= self.velocidades[i]
