"""Clasificador de texto con embeddings entrenados desde cero, solo con NumPy.

Sigue la idea de fastText (Joulin et al., 2016):
1. Cada descripción se parte en "piezas": palabras, pares de palabras y trozos
   de 3 a 5 letras de cada palabra.
2. Cada pieza se convierte en un número de fila con una función hash
   (crc32 módulo B), así no hace falta guardar un diccionario.
3. Cada fila de la matriz E es un vector de `dimension` números (embedding).
   El vector de la descripción es el promedio de los vectores de sus piezas.
4. Una capa lineal + softmax convierte ese vector en probabilidades por capítulo.
5. Se entrena con descenso de gradiente estocástico, ejemplo por ejemplo.
"""
from __future__ import annotations

import re
import unicodedata
import zlib

import numpy as np


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes y solo letras, números y espacios."""
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^a-z0-9]+", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def piezas(texto: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    """Palabras, pares de palabras y trozos de letras de una descripción."""
    palabras = normalizar(texto).split()
    salida = [f"w:{p}" for p in palabras]
    salida += [f"b:{a}_{b}" for a, b in zip(palabras, palabras[1:])]
    for p in palabras:
        marcada = f"<{p}>"
        for n in range(min_n, max_n + 1):
            salida += [f"c:{marcada[i:i + n]}" for i in range(len(marcada) - n + 1)]
    return salida


def hashear(pieza: str, buckets: int) -> int:
    """crc32 da el mismo número en cualquier computadora (hash() de Python no)."""
    return zlib.crc32(pieza.encode("utf-8")) % buckets


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class ClasificadorEmbeddings:
    def __init__(self, dimension=32, buckets=2 ** 17, epocas=12, tasa=0.4,
                 min_n=3, max_n=5, semilla=42):
        self.dimension = dimension
        self.buckets = buckets
        self.epocas = epocas
        self.tasa = tasa
        self.min_n, self.max_n = min_n, max_n
        self.semilla = semilla
        self.historial: list[dict] = []

    # ---------- texto -> números ----------
    def ids(self, texto: str) -> np.ndarray:
        ids = [hashear(p, self.buckets) for p in piezas(texto, self.min_n, self.max_n)]
        return np.array(ids if ids else [0], dtype=np.int64)

    # ---------- piezas del modelo ----------
    def _iniciar(self, n_clases: int) -> None:
        rng = np.random.default_rng(self.semilla)
        d = self.dimension
        self.E = rng.uniform(-1 / d, 1 / d, size=(self.buckets, d))
        self.W = np.zeros((d, n_clases))
        self.b = np.zeros(n_clases)

    def perdida_y_gradientes(self, ids: np.ndarray, y: int):
        """Pérdida de entropía cruzada de un ejemplo y sus gradientes.

        h = promedio de E[ids];  z = h W + b;  p = softmax(z);  L = -log p[y]
        dL/dz = p - onehot(y);  dL/dW = h^T (p - y);  dL/dh = W (p - y)
        Cada fila E[id] recibe dL/dh / n, porque h es un promedio de n filas.
        """
        h = self.E[ids].mean(axis=0)
        p = softmax(h @ self.W + self.b)
        perdida = -np.log(p[y] + 1e-12)
        g = p.copy()
        g[y] -= 1.0
        dW = np.outer(h, g)
        db = g
        dh = self.W @ g
        return perdida, dW, db, dh / len(ids)

    # ---------- entrenamiento ----------
    def fit(self, textos, y, textos_val=None, y_val=None):
        self.clases_ = np.array(sorted(set(y)))
        indice = {c: i for i, c in enumerate(self.clases_)}
        X = [self.ids(t) for t in textos]
        Y = np.array([indice[c] for c in y])
        self._iniciar(len(self.clases_))
        rng = np.random.default_rng(self.semilla)
        total, paso = self.epocas * len(X), 0
        for epoca in range(1, self.epocas + 1):
            perdidas = []
            for i in rng.permutation(len(X)):
                tasa = self.tasa * (1 - paso / total)        # baja en línea recta
                perdida, dW, db, dE = self.perdida_y_gradientes(X[i], Y[i])
                np.subtract.at(self.E, X[i], tasa * dE)    # suma bien si una fila se repite
                self.W -= tasa * dW
                self.b -= tasa * db
                perdidas.append(perdida)
                paso += 1
            fila = {"epoca": epoca, "perdida_entrenamiento": float(np.mean(perdidas)),
                    "exactitud_entrenamiento": float(np.mean(self.predict(textos) == np.asarray(y)))}
            if textos_val is not None:
                fila["exactitud_validacion"] = float(np.mean(self.predict(textos_val) == np.asarray(y_val)))
            self.historial.append(fila)
        return self

    # ---------- uso ----------
    def vectores(self, textos) -> np.ndarray:
        """Embedding de cada descripción (promedio de los vectores de sus piezas)."""
        return np.vstack([self.E[self.ids(t)].mean(axis=0) for t in textos])

    def predict_proba(self, textos) -> np.ndarray:
        return softmax(self.vectores(textos) @ self.W + self.b)

    def predict(self, textos) -> np.ndarray:
        return self.clases_[self.predict_proba(textos).argmax(axis=1)]

    # ---------- guardar y cargar ----------
    def guardar(self, ruta) -> None:
        np.savez_compressed(
            ruta, E=self.E.astype(np.float32), W=self.W, b=self.b, clases=self.clases_,
            config=np.array([self.dimension, self.buckets, self.min_n, self.max_n]))

    @classmethod
    def cargar(cls, ruta) -> "ClasificadorEmbeddings":
        datos = np.load(ruta, allow_pickle=False)
        dimension, buckets, min_n, max_n = (int(v) for v in datos["config"])
        modelo = cls(dimension=dimension, buckets=buckets, min_n=min_n, max_n=max_n)
        modelo.E = datos["E"].astype(np.float64)
        modelo.W, modelo.b, modelo.clases_ = datos["W"], datos["b"], datos["clases"]
        return modelo


def vecinos(vectores_base: np.ndarray, vector: np.ndarray, k: int = 3):
    """Índices y similitud coseno de los k vectores más parecidos.

    Antes de comparar se resta el vector promedio de la base: así la similitud
    mide en qué se diferencia cada descripción y no lo que todas comparten.
    """
    centro = vectores_base.mean(axis=0)
    base = vectores_base - centro
    base = base / np.linalg.norm(base, axis=1, keepdims=True)
    v = (vector - centro) / np.linalg.norm(vector - centro)
    sim = base @ v
    orden = np.argsort(-sim)[:k]
    return orden, sim[orden]
