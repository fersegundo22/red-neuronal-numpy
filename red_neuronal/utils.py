"""
Utilidades: carga de MNIST, one-hot encoding, metricas y normalizacion.
"""

import gzip
import os
import struct
from typing import Tuple
from urllib.request import urlretrieve

import numpy as np


MNIST_URLS = {
    "train_images": "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
}


def descargar_mnist(directorio: str = "data") -> dict:
    """Descarga MNIST si no existe, retorna rutas de archivos."""
    os.makedirs(directorio, exist_ok=True)
    rutas = {}
    for nombre, url in MNIST_URLS.items():
        archivo = os.path.join(directorio, os.path.basename(url))
        if not os.path.exists(archivo):
            print(f"  Descargando {nombre}...")
            urlretrieve(url, archivo)
        rutas[nombre] = archivo
    return rutas


def cargar_imagenes(ruta: str) -> np.ndarray:
    """Carga imagenes MNIST desde archivo .gz IDX."""
    with gzip.open(ruta, "rb") as f:
        _, num, filas, cols = struct.unpack(">IIII", f.read(16))
        datos = np.frombuffer(f.read(), dtype=np.uint8)
        return datos.reshape(num, filas * cols).astype(np.float32)


def cargar_etiquetas(ruta: str) -> np.ndarray:
    """Carga etiquetas MNIST desde archivo .gz IDX."""
    with gzip.open(ruta, "rb") as f:
        _, num = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


def cargar_mnist(directorio: str = "data") -> Tuple[Tuple[np.ndarray, np.ndarray],
                                                     Tuple[np.ndarray, np.ndarray]]:
    """
    Carga el dataset MNIST completo.

    Retorna ((X_train, y_train), (X_test, y_test)).
    X: float32 normalizado [0, 1], shape (N, 784).
    y: int64 en rango 0-9, shape (N,).
    """
    rutas = descargar_mnist(directorio)

    X_train = cargar_imagenes(rutas["train_images"])
    y_train = cargar_etiquetas(rutas["train_labels"])

    X_test = cargar_imagenes(rutas["test_images"])
    y_test = cargar_etiquetas(rutas["test_labels"])

    # Normalizar a [0, 1]
    X_train /= 255.0
    X_test /= 255.0

    return (X_train, y_train), (X_test, y_test)


def one_hot(y: np.ndarray, num_clases: int = 10) -> np.ndarray:
    """Convierte etiquetas enteras a codificacion one-hot."""
    m = y.shape[0]
    codificado = np.zeros((m, num_clases), dtype=np.float32)
    codificado[np.arange(m), y] = 1.0
    return codificado


def precision(y_pred: np.ndarray, y_real: np.ndarray) -> float:
    """
    Calcula la precision (accuracy).

    Args:
        y_pred: predicciones softmax (N, clases).
        y_real: etiquetas verdaderas (N,) enteros.
    """
    predichas = np.argmax(y_pred, axis=1)
    return float(np.mean(predichas == y_real))


def matriz_confusion(y_pred: np.ndarray, y_real: np.ndarray,
                     num_clases: int = 10) -> np.ndarray:
    """Calcula la matriz de confusion."""
    predichas = np.argmax(y_pred, axis=1)
    matriz = np.zeros((num_clases, num_clases), dtype=int)
    for p, r in zip(predichas, y_real):
        matriz[r, p] += 1
    return matriz


def lotes(X: np.ndarray, y: np.ndarray, tam_lote: int) -> tuple:
    """Generador de mini-lotes."""
    n = X.shape[0]
    indices = np.arange(n)
    np.random.shuffle(indices)
    for i in range(0, n, tam_lote):
        idx = indices[i:i + tam_lote]
        yield X[idx], y[idx]
