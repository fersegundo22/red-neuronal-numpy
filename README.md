# Red Neuronal desde Cero (NumPy)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![Licencia](https://img.shields.io/badge/Licencia-MIT-green)](LICENSE)

**Perceptrón multicapa implementado desde cero usando solo NumPy.** Clasifica dígitos MNIST con backpropagation manual, capas configurables y entrenamiento por mini-lotes.

---

## Características

- **Capas**: Lineal, ReLU, Sigmoide, Softmax (todas con forward y backward)
- **Inicialización**: He (Kaiming), Xavier (Glorot), Uniforme
- **Perdida**: MSE y Entropía Cruzada (con gradiente softmax combinado)
- **Optimizadores**: SGD y Momentum
- **MNIST**: descarga automática del dataset
- **Métricas**: precisión, matriz de confusión, historial de entrenamiento

---

## Instalación

```bash
git clone https://github.com/fersegundo22/red-neuronal-numpy.git
cd red-neuronal-numpy
pip install numpy
```

Solo requiere NumPy.

---

## Uso Rápido

```python
import numpy as np
from red_neuronal import RedNeuronal, Lineal, ReLU, Softmax, EntropiaCruzada, SGD
from red_neuronal.utils import cargar_mnist, one_hot, precision

# Cargar MNIST
(X_train, y_train), (X_test, y_test) = cargar_mnist()
y_train_oh = one_hot(y_train, 10)

# Crear red: 784 -> 128 -> 64 -> 10
red = RedNeuronal([
    Lineal(784, 128),
    ReLU(),
    Lineal(128, 64),
    ReLU(),
    Lineal(64, 10),
    Softmax(),
], perdida=EntropiaCruzada(), optimizador=SGD(0.1))

# Entrenar
red.entrenar(X_train, y_train_oh, X_val=X_test, y_val=y_test, epocas=5)

# Evaluar
resultado = red.evaluar(X_test, y_test)
print(f"Precision: {resultado['precision']:.2%}")
```

## Demo

```bash
python examples/demo.py
```

---

## Arquitectura

```
Entrada (784) -> Lineal(128) -> ReLU -> Lineal(64) -> ReLU -> Lineal(10) -> Softmax
```

| Capa | Parámetros | Activación |
|------|-----------|------------|
| Lineal 784->128 | 100,480 | - |
| ReLU | 0 | max(0, x) |
| Lineal 128->64 | 8,256 | - |
| ReLU | 0 | max(0, x) |
| Lineal 64->10 | 650 | - |
| Softmax | 0 | exp / sum(exp) |

---

## Estructura

```
red-neuronal-numpy/
├── red_neuronal/
│   ├── __init__.py         # Punto de entrada
│   ├── capas.py            # Lineal, ReLU, Sigmoide, Softmax
│   ├── perdida.py          # MSE, EntropiaCruzada
│   ├── modelo.py           # RedNeuronal (MLP)
│   ├── inicializacion.py   # He, Xavier, Uniforme
│   ├── optimizadores.py    # SGD, Momentum
│   └── utils.py            # MNIST, one-hot, metricas
├── examples/
│   └── demo.py
├── tests/
│   └── test_red.py
└── README.md
```

## Licencia

MIT
