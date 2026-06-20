"""
Pruebas unitarias para la Red Neuronal desde cero.
Ejecutar con: python tests/test_red.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from red_neuronal import RedNeuronal, Lineal, ReLU, Sigmoide, Softmax, EntropiaCruzada, MSE, SGD, Momentum
from red_neuronal.inicializacion import he, xavier, uniforme
from red_neuronal.utils import one_hot, precision, matriz_confusion, lotes

np.random.seed(42)

PASO = 0
FALLO = 0


def probar(nombre, condicion):
    global PASO, FALLO
    if condicion:
        PASO += 1
        print(f"  [OK] {nombre}")
    else:
        FALLO += 1
        print(f"  [FALLO] {nombre}")


# ---------- Inicializacion ----------

def test_inicializacion():
    print("\n--- Inicializacion ---")
    W, b = he(10, 5)
    probar("he W shape", W.shape == (10, 5))
    probar("he b shape", b.shape == (10, 1))
    probar("he pesos no cero", np.abs(W).sum() > 0)
    probar("he sesgos cero", np.allclose(b, 0))

    W, b = xavier(10, 5)
    probar("xavier W shape", W.shape == (10, 5))
    probar("xavier W dentro rango", np.abs(W).max() <= np.sqrt(6.0 / 15) + 0.01)

    W, b = uniforme(10, 5, 0.1)
    probar("uniforme W dentro escala", np.abs(W).max() <= 0.1)


# ---------- Capas ----------

def test_lineal():
    print("\n--- Capa Lineal ---")
    capa = Lineal(4, 3)
    X = np.array([[1.0, 2.0, 3.0, 4.0]])
    out = capa.forward(X)
    probar("lineal forward shape", out.shape == (1, 3))

    grad = np.ones_like(out)
    grad_entrada = capa.backward(grad)
    probar("lineal backward shape", grad_entrada.shape == (1, 4))
    probar("lineal dW no cero", np.abs(capa.dW).sum() > 0)
    probar("lineal db no cero", np.abs(capa.db).sum() > 0)

    capa.ceros_grad()
    probar("lineal ceros_grad dW", np.allclose(capa.dW, 0))
    probar("lineal ceros_grad db", np.allclose(capa.db, 0))

    params = capa.parametros()
    probar("lineal 2 parametros", len(params) == 2)
    grads = capa.gradientes()
    probar("lineal 2 gradientes", len(grads) == 2)


def test_relu():
    print("\n--- ReLU ---")
    capa = ReLU()
    X = np.array([[-1.0, 0.0, 2.0, -3.0]])
    out = capa.forward(X)
    probar("relu forward", np.allclose(out, [[0, 0, 2, 0]]))

    grad = np.ones_like(out)
    grad_entrada = capa.backward(grad)
    probar("relu backward shape", grad_entrada.shape == (1, 4))
    probar("relu gradient positivo", grad_entrada[0, 2] == 1.0)
    probar("relu gradient negativo cero", grad_entrada[0, 0] == 0.0)


def test_sigmoide():
    print("\n--- Sigmoide ---")
    capa = Sigmoide()
    X = np.array([[0.0]])
    out = capa.forward(X)
    probar("sigmoide en cero", abs(out[0, 0] - 0.5) < 0.01)

    grad = np.ones_like(out)
    grad_entrada = capa.backward(grad)
    probar("sigmoide backward > 0", grad_entrada[0, 0] > 0)
    probar("sigmoide backward aprox 0.25", abs(grad_entrada[0, 0] - 0.25) < 0.01)


def test_softmax():
    print("\n--- Softmax ---")
    capa = Softmax()
    X = np.array([[1.0, 2.0, 3.0]])
    out = capa.forward(X)
    probar("softmax shape", out.shape == (1, 3))
    probar("softmax suma 1", abs(out.sum() - 1.0) < 1e-6)
    probar("softmax monotono", out[0, 0] < out[0, 1] < out[0, 2])


# ---------- Perdida ----------

def test_mse():
    print("\n--- MSE ---")
    perdida = MSE()
    y_pred = np.array([[0.5, 0.5]])
    y_real = np.array([[1.0, 0.0]])
    loss = perdida.forward(y_pred, y_real)
    probar("mse > 0", loss > 0)
    grad = perdida.backward(y_pred, y_real)
    probar("mse grad shape", grad.shape == y_pred.shape)


def test_entropia_cruzada():
    print("\n--- Entropia Cruzada ---")
    perdida = EntropiaCruzada()
    y_pred = np.array([[0.7, 0.2, 0.1]])
    y_real = np.array([[1.0, 0.0, 0.0]])
    loss = perdida.forward(y_pred, y_real)
    probar("ce loss > 0", loss > 0)
    grad = perdida.backward(y_pred, y_real)
    probar("ce grad shape", grad.shape == y_pred.shape)
    probar("ce grad clase correcta < 0", grad[0, 0] < 0)
    probar("ce grad clase incorrecta > 0", grad[0, 1] > 0)


# ---------- Optimizadores ----------

def test_sgd():
    print("\n--- SGD ---")
    opt = SGD(0.1)
    W = np.array([[1.0, 2.0]])
    dW = np.array([[0.1, 0.2]])
    opt.paso([W], [dW])
    probar("sgd W actualizado", W[0, 0] < 1.0)


def test_momentum():
    print("\n--- Momentum ---")
    opt = Momentum(0.1, 0.9)
    W = np.array([[1.0, 2.0]])
    dW = np.array([[0.5, 0.5]])
    opt.paso([W], [dW])
    W_primero = W.copy()
    opt.paso([W], [dW])
    probar("momentum actualiza W", not np.allclose(W, W_primero))


# ---------- Utils ----------

def test_one_hot():
    print("\n--- One-hot ---")
    y = np.array([0, 2, 1])
    oh = one_hot(y, 3)
    probar("one-hot shape", oh.shape == (3, 3))
    probar("one-hot clase 0", oh[0, 0] == 1 and oh[0, 1] == 0 and oh[0, 2] == 0)
    probar("one-hot clase 2", oh[1, 2] == 1)


def test_precision():
    print("\n--- Precision ---")
    y_pred = np.array([[0.9, 0.1], [0.3, 0.7], [0.2, 0.8]])
    y_real = np.array([0, 1, 1])
    acc = precision(y_pred, y_real)
    probar("precision 100%", abs(acc - 1.0) < 0.01)

    y_pred2 = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]])
    acc2 = precision(y_pred2, y_real)
    probar("precision 66%", abs(acc2 - 2.0 / 3.0) < 0.01)


def test_matriz_confusion():
    print("\n--- Matriz Confusion ---")
    y_pred = np.array([[0.9, 0.1], [0.3, 0.7], [0.2, 0.8]])
    y_real = np.array([0, 1, 1])
    mc = matriz_confusion(y_pred, y_real, 2)
    probar("mc shape", mc.shape == (2, 2))
    probar("mc diag 2", mc[1, 1] == 2)
    probar("mc correctos", mc[0, 0] == 1 and mc[1, 1] == 2)


def test_lotes():
    print("\n--- Lotes ---")
    X = np.arange(20).reshape(10, 2).astype(float)
    y = np.arange(10).astype(float)
    lotes_lista = list(lotes(X, y, 4))
    probar("3 lotes para 10 con tam 4", len(lotes_lista) == 3)
    probar("ultimo lote tam <= 4", lotes_lista[-1][0].shape[0] <= 4)


# ---------- Red Completa ----------

def test_red_xor():
    print("\n--- Red XOR ---")
    # XOR: problema no lineal clasico
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y_int = np.array([0, 1, 1, 0])
    y = one_hot(y_int, 2)

    red = RedNeuronal([
        Lineal(2, 4),
        ReLU(),
        Lineal(4, 2),
        Softmax(),
    ], perdida=EntropiaCruzada(), optimizador=SGD(0.5))

    hist = red.entrenar(X, y, epocas=200, tam_lote=4, verbose=False)

    y_pred = red.predecir(X)
    acc = precision(y_pred, y_int)
    probar("XOR precision >= 0.75", acc >= 0.75)

    probar("XOR perdida disminuye", hist[-1]["perdida"] < hist[0]["perdida"])


def test_red_conteo_parametros():
    print("\n--- Conteo Parametros ---")
    red = RedNeuronal([
        Lineal(10, 5),
        ReLU(),
        Lineal(5, 3),
        Softmax(),
    ])
    n_params = red.contar_parametros()
    esperado = (10 * 5 + 5) + (5 * 3 + 3)  # W + b por capa lineal
    probar("conteo parametros", n_params == esperado)


def test_red_resumen():
    print("\n--- Resumen ---")
    red = RedNeuronal([Lineal(4, 3), ReLU(), Lineal(3, 2), Softmax()])
    resumen = red.resumen()
    probar("resumen no vacio", len(resumen) > 0)
    probar("resumen tiene Linear/Lineal", "Lineal" in resumen)
    probar("resumen tiene ReLU", "ReLU" in resumen)


def test_red_desde_arquitectura():
    print("\n--- desde_arquitectura ---")
    red = RedNeuronal.desde_arquitectura(10, [8, 4], 3, activacion="relu", tasa_aprendizaje=0.1)
    probar("desde_arquitectura crea capas", len(red.capas) > 0)
    probar("desde_arquitectura tipo optimizador", isinstance(red.optimizador, SGD))


def test_red_forward_backward():
    print("\n--- Forward + Backward ---")
    red = RedNeuronal([
        Lineal(5, 3),
        ReLU(),
        Lineal(3, 2),
        Softmax(),
    ], perdida=EntropiaCruzada(), optimizador=SGD(0.1))

    X = np.random.randn(8, 5).astype(np.float32)
    y_int = np.random.randint(0, 2, 8)
    y = one_hot(y_int, 2)

    # Forward
    red._ceros_grad()
    y_pred = red.forward(X)
    probar("forward shape", y_pred.shape == (8, 2))

    # Backward
    grad = red.perdida.backward(y_pred, y)
    red.backward(grad)
    probar("backward no excepcion", True)

    # Optimizador
    red._paso_optimizador()
    probar("paso optimizador no excepcion", True)

    # Evaluar
    eval_result = red.evaluar(X, y_int)
    probar("evaluar tiene precision", "precision" in eval_result)
    probar("evaluar tiene perdida", "perdida" in eval_result)


def test_red_reproducible():
    print("\n--- Reproducibilidad ---")
    np.random.seed(123)
    red1 = RedNeuronal([
        Lineal(5, 3),
        ReLU(),
        Lineal(3, 2),
        Softmax(),
    ])

    X = np.random.randn(10, 5).astype(np.float32)
    y_int = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 1])
    y = one_hot(y_int, 2)

    np.random.seed(123)
    red2 = RedNeuronal([
        Lineal(5, 3),
        ReLU(),
        Lineal(3, 2),
        Softmax(),
    ])

    y1 = red1.forward(X)
    y2 = red2.forward(X)
    probar("misma inicializacion = misma salida", np.allclose(y1, y2))


if __name__ == "__main__":
    print("=" * 55)
    print("  PRUEBAS - RED NEURONAL DESDE CERO")
    print("=" * 55)

    test_inicializacion()
    test_lineal()
    test_relu()
    test_sigmoide()
    test_softmax()
    test_mse()
    test_entropia_cruzada()
    test_sgd()
    test_momentum()
    test_one_hot()
    test_precision()
    test_matriz_confusion()
    test_lotes()
    test_red_xor()
    test_red_conteo_parametros()
    test_red_resumen()
    test_red_desde_arquitectura()
    test_red_forward_backward()
    test_red_reproducible()

    print(f"\n{'=' * 55}")
    print(f"  Resultado: {PASO} pasaron, {FALLO} fallaron de {PASO + FALLO}")
    print(f"{'=' * 55}")

    if FALLO > 0:
        sys.exit(1)
