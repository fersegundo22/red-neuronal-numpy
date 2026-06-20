"""
Demostracion de la Red Neuronal desde cero con MNIST.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from red_neuronal import RedNeuronal, Lineal, ReLU, Softmax, EntropiaCruzada, SGD
from red_neuronal.utils import cargar_mnist, one_hot, precision, matriz_confusion


def main():
    print("""
+============================================================+
|     RED NEURONAL DESDE CERO - CLASIFICACION MNIST         |
+============================================================+
""")

    # Cargar MNIST
    print("Cargando dataset MNIST...")
    (X_train, y_train), (X_test, y_test) = cargar_mnist()
    print(f"  Train: {X_train.shape[0]} imagenes, {X_train.shape[1]} pixeles")
    print(f"  Test:  {X_test.shape[0]} imagenes")

    # One-hot encoding
    y_train_oh = one_hot(y_train, 10)
    print(f"  Etiquetas: one-hot {y_train_oh.shape}")

    # Crear modelo: 784 -> 128 -> 64 -> 10
    red = RedNeuronal([
        Lineal(784, 128),
        ReLU(),
        Lineal(128, 64),
        ReLU(),
        Lineal(64, 10),
        Softmax(),
    ], perdida=EntropiaCruzada(), optimizador=SGD(0.1))

    print(red.resumen())
    print()

    # Entrenar
    print("Entrenando (5 epocas)...")
    historial = red.entrenar(
        X_train, y_train_oh,
        X_val=X_test, y_val=y_test,
        epocas=5, tam_lote=64, verbose=True
    )

    # Evaluar
    resultado = red.evaluar(X_test, y_test)
    print(f"\n  Precision final en test: {resultado['precision']:.4f}")
    print(f"  Perdida final en test:   {resultado['perdida']:.4f}")

    # Matriz de confusion simplificada
    y_pred = red.predecir(X_test)
    matriz = matriz_confusion(y_pred, y_test)
    print("\n  Matriz de confusion (primeras 5 clases):")
    print("       Predicho")
    print("       " + "".join(f"  {i} " for i in range(5)))
    for i in range(5):
        print(f"  Real {i}: " + "".join(f"{matriz[i, j]:>3} " for j in range(5)))

    # Ejemplos de predicciones
    print("\n  Ejemplos (primeros 10 de test):")
    preds = np.argmax(y_pred[:10], axis=1)
    for i in range(10):
        ok = "[OK]" if preds[i] == y_test[i] else "[X]"
        print(f"    Imagen {i}: pred={preds[i]}, real={y_test[i]} {ok}")

    print()
    print("+============================================================+")
    print("|                      FIN DE LA DEMO                       |")
    print("+============================================================+")


if __name__ == "__main__":
    main()
