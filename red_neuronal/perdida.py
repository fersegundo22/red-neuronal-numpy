"""
Funciones de perdida con forward y backward.

  - MSE: Error Cuadratico Medio (regresion)
  - EntropiaCruzada: para clasificacion multiclase (con softmax incluido)
"""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


class Perdida(ABC):
    """Clase base para funciones de perdida."""

    @abstractmethod
    def forward(self, y_pred: np.ndarray, y_real: np.ndarray) -> float:
        """Calcula la perdida."""
        ...

    @abstractmethod
    def backward(self, y_pred: np.ndarray, y_real: np.ndarray) -> np.ndarray:
        """Gradiente de la perdida respecto a y_pred."""
        ...


class MSE(Perdida):
    """Error Cuadratico Medio para regresion."""

    def forward(self, y_pred: np.ndarray, y_real: np.ndarray) -> float:
        return float(np.mean((y_pred - y_real) ** 2))

    def backward(self, y_pred: np.ndarray, y_real: np.ndarray) -> np.ndarray:
        m = y_pred.shape[0]
        return 2.0 * (y_pred - y_real) / m


class EntropiaCruzada(Perdida):
    """
    Entropia Cruzada para clasificacion multiclase.

    Asume y_real en formato one-hot.
    Incluye la derivada combinada softmax + entropia cruzada
    para mayor estabilidad numerica: grad = y_pred - y_real.
    """

    def forward(self, y_pred: np.ndarray, y_real: np.ndarray) -> float:
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        return float(-np.sum(y_real * np.log(y_pred)) / y_pred.shape[0])

    def backward(self, y_pred: np.ndarray, y_real: np.ndarray) -> np.ndarray:
        return y_pred - y_real
