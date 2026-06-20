"""
Inicializacion de pesos para capas de la red neuronal.

Metodos:
  - He (Kaiming): para ReLU y variantes
  - Xavier (Glorot): para tanh/sigmoide
  - Uniforme: distribucion uniforme simple
"""

import numpy as np
from typing import Tuple


def he(filas: int, columnas: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inicializacion He (Kaiming) para ReLU.

    Pesos: N(0, sqrt(2 / fan_in))
    Sesgos: ceros
    """
    W = np.random.randn(filas, columnas) * np.sqrt(2.0 / columnas)
    b = np.zeros((filas, 1))
    return W, b


def xavier(filas: int, columnas: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inicializacion Xavier (Glorot) para tanh/sigmoide.

    Pesos: U(-sqrt(6/(fan_in+fan_out)), sqrt(6/(fan_in+fan_out)))
    Sesgos: ceros
    """
    limite = np.sqrt(6.0 / (filas + columnas))
    W = np.random.uniform(-limite, limite, (filas, columnas))
    b = np.zeros((filas, 1))
    return W, b


def uniforme(filas: int, columnas: int,
             escala: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """Pesos uniformes en [-escala, escala], sesgos en cero."""
    W = np.random.uniform(-escala, escala, (filas, columnas))
    b = np.zeros((filas, 1))
    return W, b
