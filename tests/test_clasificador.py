import numpy as np
import pandas as pd

import config as C
from embeddings import ClasificadorEmbeddings, hashear, normalizar, piezas, softmax
from generar_datos import generar


def test_normalizar_quita_tildes_y_signos():
    assert normalizar("CAFÉ Arábica, 69 kg!") == "cafe arabica 69 kg"


def test_piezas_incluye_palabras_pares_y_trozos():
    p = piezas("pota cong", 3, 3)
    assert "w:pota" in p and "b:pota_cong" in p and "c:<po" in p and "c:ta>" in p


def test_hash_es_estable():
    # crc32 siempre da el mismo valor, a diferencia de hash() de Python
    assert hashear("w:cafe", 2 ** 17) == hashear("w:cafe", 2 ** 17)
    assert 0 <= hashear("w:cafe", 1000) < 1000


def test_softmax_suma_uno():
    p = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[1], 1 / 3)


def test_gradientes_coinciden_con_derivada_numerica():
    """Compara el gradiente calculado a mano con (L(x+e) - L(x-e)) / 2e."""
    m = ClasificadorEmbeddings(dimension=4, buckets=50, semilla=0)
    m._iniciar(3)
    rng = np.random.default_rng(0)
    m.W = rng.normal(size=m.W.shape)
    m.b = rng.normal(size=m.b.shape)
    ids, y, eps = np.array([3, 7, 7, 20]), 1, 1e-6
    _, dW, db, dE = m.perdida_y_gradientes(ids, y)

    def perdida():
        return m.perdida_y_gradientes(ids, y)[0]

    for matriz, grad, pos in [(m.W, dW, (2, 1)), (m.b, db, (0,))]:
        original = matriz[pos]
        matriz[pos] = original + eps
        arriba = perdida()
        matriz[pos] = original - eps
        abajo = perdida()
        matriz[pos] = original
        assert abs((arriba - abajo) / (2 * eps) - grad[pos]) < 1e-6

    # La fila 7 aparece dos veces, así que recibe el doble del gradiente de una pieza
    original = m.E[7, 2]
    m.E[7, 2] = original + eps
    arriba = perdida()
    m.E[7, 2] = original - eps
    abajo = perdida()
    m.E[7, 2] = original
    assert abs((arriba - abajo) / (2 * eps) - 2 * dE[2]) < 1e-6


def test_generador_reproducible_y_balanceado():
    a, b = generar(20, semilla=7), generar(20, semilla=7)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["capitulo"]) == set(C.CAPITULOS)
    assert a["capitulo"].value_counts().nunique() == 1


def test_modelo_aprende_y_se_puede_guardar(tmp_path):
    datos = generar(40, semilla=3)
    m = ClasificadorEmbeddings(dimension=16, buckets=2 ** 14, epocas=25, semilla=1)
    m.fit(datos["descripcion"].tolist(), datos["capitulo"].tolist())
    assert m.historial[-1]["perdida_entrenamiento"] < m.historial[0]["perdida_entrenamiento"]
    assert m.historial[-1]["exactitud_entrenamiento"] > 0.9
    prob = m.predict_proba(["cafe verde en grano", "concentrado de cobre"])
    assert np.allclose(prob.sum(axis=1), 1.0)

    ruta = tmp_path / "modelo.npz"
    m.guardar(ruta)
    cargado = ClasificadorEmbeddings.cargar(ruta)
    assert (cargado.predict(["cafe verde en grano"]) == m.predict(["cafe verde en grano"])).all()
