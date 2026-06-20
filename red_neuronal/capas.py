"""
Capas de la red neuronal con forward y backward (backpropagation).

Capa abstracta y capas concretas:
  - Lineal: transformacion Wx + b
  - ReLU: max(0, x)
  - Sigmoide: 1 / (1 + exp(-x))
  - Softmax: exp(x) / sum(exp(x))  (para clasificacion multiclase)
"""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


class Capa(ABC):
    """Clase base para todas las capas."""

    @abstractmethod
    def forward(self, X: np.ndarray, entrenamiento: bool = True) -> np.ndarray:
        """Propagacion hacia adelante. Retorna la activacion."""
        ...

    @abstractmethod
    def backward(self, grad_salida: np.ndarray) -> np.ndarray:
        """Retropropagacion. Retorna gradiente respecto a la entrada."""
        ...

    def parametros(self) -> list:
        """Retorna lista de parametros entrenables (W, b)."""
        return []

    def gradientes(self) -> list:
        """Retorna lista de gradientes de parametros."""
        return []

    def ceros_grad(self) -> None:
        """Reinicia gradientes a cero (para acumular en mini-lote)."""
        pass


class Lineal(Capa):
    """
    Capa lineal (fully connected): salida = entrada @ W.T + b.

    Args:
        entradas: dimension de entrada.
        salidas: dimension de salida (neuronas).
        inicializador: funcion(filas, columnas) -> (W, b).
    """

    def __init__(self, entradas: int, salidas: int,
                 inicializador=None):
        from .inicializacion import he
        if inicializador is None:
            inicializador = he
        self.W, self.b = inicializador(salidas, entradas)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._X = None

    def forward(self, X: np.ndarray, entrenamiento: bool = True) -> np.ndarray:
        if entrenamiento:
            self._X = X
        Z = X @ self.W.T + self.b.T
        return Z

    def backward(self, grad_salida: np.ndarray) -> np.ndarray:
        m = self._X.shape[0]
        self.dW = (grad_salida.T @ self._X) / m
        self.db = np.sum(grad_salida, axis=0, keepdims=True).T / m
        return grad_salida @ self.W

    def parametros(self) -> list:
        return [self.W, self.b]

    def gradientes(self) -> list:
        return [self.dW, self.db]

    def ceros_grad(self) -> None:
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)


class ReLU(Capa):
    """ReLU: f(x) = max(0, x)."""

    def __init__(self):
        self._X = None

    def forward(self, X: np.ndarray, entrenamiento: bool = True) -> np.ndarray:
        if entrenamiento:
            self._X = X
        return np.maximum(0, X)

    def backward(self, grad_salida: np.ndarray) -> np.ndarray:
        return grad_salida * (self._X > 0)


class Sigmoide(Capa):
    """Sigmoide: f(x) = 1 / (1 + exp(-x))."""

    def __init__(self):
        self._Y = None

    def forward(self, X: np.ndarray, entrenamiento: bool = True) -> np.ndarray:
        Y = 1.0 / (1.0 + np.exp(-np.clip(X, -500, 500)))
        if entrenamiento:
            self._Y = Y
        return Y

    def backward(self, grad_salida: np.ndarray) -> np.ndarray:
        return grad_salida * self._Y * (1.0 - self._Y)


class Softmax(Capa):
    """
    Softmax con estabilidad numerica.

    Se usa como capa final para clasificacion multiclase.
    El backward asume que se usa con EntropiaCruzada,
    en cuyo caso el gradiente combinado ya viene simplificado.
    """

    def __init__(self):
        self._Y = None

    def forward(self, X: np.ndarray, entrenamiento: bool = True) -> np.ndarray:
        X_estable = X - np.max(X, axis=1, keepdims=True)
        exp_X = np.exp(X_estable)
        Y = exp_X / np.sum(exp_X, axis=1, keepdims=True)
        if entrenamiento:
            self._Y = Y
        return Y

    def backward(self, grad_salida: np.ndarray) -> np.ndarray:
        return grad_salida
