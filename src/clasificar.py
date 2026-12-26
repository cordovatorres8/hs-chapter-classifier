"""Clasifica descripciones nuevas con el modelo de embeddings ya entrenado.

Muestra los 3 capítulos más probables, si la descripción se acepta sola o va a
revisión humana, y las descripciones de entrenamiento más parecidas.

Uso:
    python src/clasificar.py "Pota congelada en bloques" "Laptop 16 GB RAM"
"""
from __future__ import annotations

import sys

import numpy as np

import config as C
from embeddings import ClasificadorEmbeddings, vecinos
from entrenar import dividir, leer


def main(textos: list[str]) -> None:
    if not C.ARCHIVO_MODELO.exists():
        sys.exit("No hay modelo entrenado. Corre primero: python src/entrenar.py")
    if not textos:
        sys.exit('Escribe al menos una descripción, por ejemplo: python src/clasificar.py "cafe verde en grano"')
    modelo = ClasificadorEmbeddings.cargar(C.ARCHIVO_MODELO)
    entreno, _, _ = dividir(leer(C.ARCHIVO_DATOS))
    base = modelo.vectores(entreno["descripcion"])

    for texto, prob in zip(textos, modelo.predict_proba(textos)):
        orden = np.argsort(-prob)[:3]
        mejor = modelo.clases_[orden[0]]
        decision = "se acepta sola" if prob[orden[0]] >= C.UMBRAL_REVISION else "va a revisión humana"
        print(f"\n{texto}")
        print(f"  Capítulo sugerido: {mejor} {C.CAPITULOS[mejor]} ({prob[orden[0]]:.0%}, {decision})")
        for i in orden[1:]:
            print(f"  Otra opción:       {modelo.clases_[i]} {C.CAPITULOS[modelo.clases_[i]]} ({prob[i]:.0%})")
        idx, sim = vecinos(base, modelo.vectores([texto])[0], k=3)
        print("  Se parece a:")
        for i, s in zip(idx, sim):
            fila = entreno.iloc[i]
            print(f"    {s:.2f}  [{fila['capitulo']}] {fila['descripcion']}")


if __name__ == "__main__":
    main(sys.argv[1:])
