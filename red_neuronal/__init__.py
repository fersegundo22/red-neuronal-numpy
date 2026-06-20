"""
red_neuronal - Red Neuronal desde cero usando solo NumPy.

Implementacion de un perceptron multicapa (MLP) con backpropagation,
capas configurables, funciones de activacion y perdida, todo desde cero.
"""
from .modelo import RedNeuronal
from .capas import Lineal, ReLU, Sigmoide, Softmax, Capa
from .perdida import MSE, EntropiaCruzada, Perdida
from .inicializacion import he, xavier, uniforme
from .optimizadores import SGD, Momentum
__version__ = "1.0.0"
