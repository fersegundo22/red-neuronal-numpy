"""
Modelo de Red Neuronal (MLP) con entrenamiento y evaluacion.

Soporta arquitecturas arbitrarias apilando capas.
Implementa forward, backward, entrenamiento por mini-lotes
y metodos de evaluacion.
"""

from typing import List, Optional, Tuple

import numpy as np

from .capas import Capa, Lineal, ReLU, Softmax, Sigmoide
from .perdida import Perdida, EntropiaCruzada, MSE
from .optimizadores import Optimizador, SGD


class RedNeuronal:
    """
    Perceptron Multicapa (MLP) configurable.

    Args:
        capas: Lista de objetos Capa en orden (entrada -> salida).
        perdida: Funcion de perdida.
        optimizador: Algoritmo de optimizacion.

    Ejemplo:
        red = RedNeuronal([
            Lineal(784, 128),
            ReLU(),
            Lineal(128, 64),
            ReLU(),
            Lineal(64, 10),
            Softmax()
        ], perdida=EntropiaCruzada(), optimizador=SGD(0.1))
    """

    def __init__(self, capas: List[Capa], perdida: Perdida = None,
                 optimizador: Optimizador = None):
        self.capas = capas
        self.perdida = perdida if perdida is not None else EntropiaCruzada()
        self.optimizador = optimizador if optimizador is not None else SGD(0.01)

        # Historial de entrenamiento
        self.historial: List[dict] = []

        # Recolectar parametros entrenables
        self._params = []
        for capa in self.capas:
            self._params.extend(capa.parametros())

    def forward(self, X: np.ndarray, entrenamiento: bool = True) -> np.ndarray:
        """Propagacion hacia adelante por todas las capas."""
        out = X
        for capa in self.capas:
            out = capa.forward(out, entrenamiento)
        return out

    def backward(self, grad_salida: np.ndarray) -> None:
        """Retropropagacion por todas las capas en orden inverso."""
        grad = grad_salida
        for capa in reversed(self.capas):
            grad = capa.backward(grad)

    def _ceros_grad(self) -> None:
        for capa in self.capas:
            capa.ceros_grad()

    def _recolectar_gradientes(self) -> List[np.ndarray]:
        grads = []
        for capa in reversed(self.capas):
            grads.extend(reversed(capa.gradientes()))
        return list(reversed(grads))

    def _paso_optimizador(self) -> None:
        params = []
        grads = []
        for capa in self.capas:
            for p, g in zip(capa.parametros(), capa.gradientes()):
                params.append(p)
                grads.append(g)
        self.optimizador.paso(params, grads)

    def entrenar(self, X: np.ndarray, y: np.ndarray,
                 X_val: np.ndarray = None, y_val: np.ndarray = None,
                 epocas: int = 10, tam_lote: int = 64,
                 verbose: bool = True) -> List[dict]:
        """
        Entrena la red neuronal.

        Args:
            X: Datos de entrenamiento (N, D).
            y: Etiquetas en formato one-hot (N, C).
            X_val: Datos de validacion (opcional).
            y_val: Etiquetas de validacion (opcional).
            epocas: Numero de epocas.
            tam_lote: Tamaño del mini-lote.
            verbose: Imprimir progreso.

        Returns:
            Historial de entrenamiento (lista de dicts).
        """
        n = X.shape[0]
        from .utils import lotes

        for epoca in range(epocas):
            perdida_epoca = 0.0
            num_lotes = 0

            for X_lote, y_lote in lotes(X, y, tam_lote):
                self._ceros_grad()

                # Forward
                y_pred = self.forward(X_lote, entrenamiento=True)

                # Perdida
                perdida_lote = self.perdida.forward(y_pred, y_lote)
                perdida_epoca += perdida_lote
                num_lotes += 1

                # Backward
                grad = self.perdida.backward(y_pred, y_lote)
                self.backward(grad)

                # Actualizar parametros
                self._paso_optimizador()

            perdida_prom = perdida_epoca / max(num_lotes, 1)

            # Validacion
            registro = {"epoca": epoca + 1, "perdida": perdida_prom}
            if X_val is not None and y_val is not None:
                from .utils import precision
                y_val_pred = self.predecir(X_val)
                acc = precision(y_val_pred, y_val)
                registro["val_precision"] = acc
                if verbose:
                    print(f"  Epoca {epoca + 1:3d}/{epocas} | "
                          f"perdida: {perdida_prom:.4f} | "
                          f"val_prec: {acc:.4f}")
            else:
                if verbose:
                    print(f"  Epoca {epoca + 1:3d}/{epocas} | "
                          f"perdida: {perdida_prom:.4f}")

            self.historial.append(registro)

        return self.historial

    def predecir(self, X: np.ndarray) -> np.ndarray:
        """Predice las probabilidades softmax para X."""
        return self.forward(X, entrenamiento=False)

    def evaluar(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Evalua el modelo retornando precision y perdida.

        Args:
            X: Datos (N, D).
            y: Etiquetas enteras (N,) o one-hot (N, C).

        Returns:
            dict con "precision" y "perdida".
        """
        y_pred = self.predecir(X)

        from .utils import precision as calc_prec
        from .utils import one_hot

        # Convertir y a formato adecuado
        if y.ndim == 1:
            acc = calc_prec(y_pred, y)
            y_oh = one_hot(y, y_pred.shape[1])
        else:
            acc = calc_prec(y_pred, np.argmax(y, axis=1))
            y_oh = y

        loss = self.perdida.forward(y_pred, y_oh)
        return {"precision": acc, "perdida": loss}

    def contar_parametros(self) -> int:
        """Cuenta el numero total de parametros entrenables."""
        total = 0
        for p in self._params:
            total += p.size
        return total

    def resumen(self) -> str:
        """Describe la arquitectura de la red."""
        lineas = [
            "=" * 50,
            "  ARQUITECTURA DE LA RED NEURONAL",
            "=" * 50,
        ]
        for i, capa in enumerate(self.capas):
            nombre = type(capa).__name__
            if isinstance(capa, Lineal):
                lineas.append(f"  {i}: {nombre}({capa.W.shape[1]} -> {capa.W.shape[0]})")
            else:
                lineas.append(f"  {i}: {nombre}()")
        lineas.append(f"  Parametros totales: {self.contar_parametros()}")
        return "\n".join(lineas)

    @classmethod
    def desde_arquitectura(cls, tam_entrada: int, capas_ocultas: List[int],
                           tam_salida: int = 10, activacion: str = "relu",
                           tasa_aprendizaje: float = 0.01) -> "RedNeuronal":
        """
        Construye una red desde una arquitectura simple.

        Args:
            tam_entrada: Dimension de entrada (ej: 784 para MNIST).
            capas_ocultas: Lista de neuronas por capa oculta (ej: [128, 64]).
            tam_salida: Numero de clases de salida.
            activacion: "relu" o "sigmoide".
            tasa_aprendizaje: Learning rate.
        """
        act_class = ReLU if activacion == "relu" else Sigmoide
        capas: List[Capa] = []
        entrada = tam_entrada
        for ocultas in capas_ocultas:
            capas.append(Lineal(entrada, ocultas))
            capas.append(act_class())
            entrada = ocultas
        capas.append(Lineal(entrada, tam_salida))
        capas.append(Softmax())
        return cls(capas, EntropiaCruzada(), SGD(tasa_aprendizaje))
