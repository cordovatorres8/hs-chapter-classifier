"""Entrena y compara tres clasificadores de descripciones de mercancías.

1. TF-IDF de palabras + regresión logística (línea base clásica)
2. TF-IDF de trozos de letras + regresión logística
3. Embeddings entrenados desde cero en NumPy (estilo fastText)

Evalúa en dos conjuntos:
- prueba: 15 % de los datos sintéticos que el modelo no vio
- manual: 48 descripciones escritas a mano, con otras palabras

Uso:
    python src/entrenar.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

import config as C
from embeddings import ClasificadorEmbeddings, normalizar, vecinos

COLORES = plt.get_cmap("tab20").colors


def leer(ruta) -> pd.DataFrame:
    return pd.read_csv(ruta, dtype={"capitulo": str})


def dividir(datos: pd.DataFrame):
    entreno, resto = train_test_split(
        datos, test_size=C.PROP_VALIDACION + C.PROP_PRUEBA,
        stratify=datos["capitulo"], random_state=C.SEMILLA)
    validacion, prueba = train_test_split(
        resto, test_size=C.PROP_PRUEBA / (C.PROP_VALIDACION + C.PROP_PRUEBA),
        stratify=resto["capitulo"], random_state=C.SEMILLA)
    return entreno, validacion, prueba


def modelos_tfidf():
    return {
        "TF-IDF palabras + regresión logística": make_pipeline(
            TfidfVectorizer(preprocessor=normalizar, ngram_range=(1, 2)),
            LogisticRegression(max_iter=3000)),
        "TF-IDF trozos de letras + regresión logística": make_pipeline(
            TfidfVectorizer(preprocessor=normalizar, analyzer="char_wb", ngram_range=(C.MIN_N, C.MAX_N)),
            LogisticRegression(max_iter=3000)),
    }


def metricas(y_real, y_pred) -> tuple[float, float]:
    return accuracy_score(y_real, y_pred), f1_score(y_real, y_pred, average="macro")


def curva_umbral(prob: np.ndarray, correcto: np.ndarray) -> pd.DataFrame:
    """Para cada umbral: qué parte se clasifica sola y con qué exactitud."""
    filas = []
    for u in np.round(np.arange(0.30, 1.00, 0.05), 2):
        acepta = prob >= u
        filas.append({
            "umbral": u,
            "cobertura": acepta.mean(),
            "exactitud_aceptados": correcto[acepta].mean() if acepta.any() else np.nan,
        })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- gráficos
def graficar_entrenamiento(historial: pd.DataFrame) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(historial["epoca"], historial["perdida_entrenamiento"], "o-", color="#1f77b4", label="Pérdida (entrenamiento)")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Entropía cruzada promedio", color="#1f77b4")
    ax1.set_xticks(historial["epoca"])
    ax2 = ax1.twinx()
    ax2.plot(historial["epoca"], historial["exactitud_entrenamiento"], "s--", color="#2ca02c", label="Exactitud (entrenamiento)")
    ax2.plot(historial["epoca"], historial["exactitud_validacion"], "^-", color="#d62728", label="Exactitud (validación)")
    ax2.set_ylabel("Exactitud")
    ax2.set_ylim(0, 1.02)
    lineas = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    etiquetas = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lineas, etiquetas, loc="center right")
    ax1.set_title("Entrenamiento de los embeddings (descenso de gradiente)")
    fig.tight_layout()
    fig.savefig(C.IMG / "curva_entrenamiento.png", dpi=130)
    plt.close(fig)


def graficar_confusion(y_real, y_pred, titulo: str, archivo: str) -> None:
    clases = list(C.CAPITULOS)
    matriz = confusion_matrix(y_real, y_pred, labels=clases)
    fig, ax = plt.subplots(figsize=(9.5, 6.8), layout="constrained")
    ax.imshow(matriz, cmap="Blues")
    ax.set_xticks(range(len(clases)), clases)
    ax.set_yticks(range(len(clases)), [f"{c} {C.CAPITULOS[c]}" for c in clases], fontsize=8)
    ax.set_xlabel("Capítulo predicho")
    ax.set_ylabel("Capítulo real")
    tope = matriz.max()
    for i in range(len(clases)):
        for j in range(len(clases)):
            if matriz[i, j]:
                color = "white" if matriz[i, j] > tope / 2 else ("#b00000" if i != j else "black")
                ax.text(j, i, matriz[i, j], ha="center", va="center", color=color, fontsize=9)
    ax.set_title(titulo)
    fig.savefig(C.IMG / archivo, dpi=130, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def graficar_mapa(vectores: np.ndarray, capitulos: np.ndarray) -> None:
    """Proyecta los embeddings de 32 dimensiones a 2 con PCA (vía SVD)."""
    centrados = vectores - vectores.mean(axis=0)
    _, s, vt = np.linalg.svd(centrados, full_matrices=False)
    xy = centrados @ vt[:2].T
    varianza = (s[:2] ** 2) / (s ** 2).sum()
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    paso = 0.04 * (xy[:, 1].max() - xy[:, 1].min())   # separación mínima entre etiquetas
    ocupadas = []
    for k, cap in enumerate(C.CAPITULOS):
        m = capitulos == cap
        ax.scatter(xy[m, 0], xy[m, 1], s=14, alpha=0.75, color=COLORES[k], label=f"{cap} {C.CAPITULOS[cap]}")
        cx, cy = xy[m].mean(axis=0)
        # Si la etiqueta cae encima de otra, se mueve hacia abajo
        while any(abs(cx - ox) < 2.5 * paso and abs(cy - oy) < paso for ox, oy in ocupadas):
            cy -= paso
        ocupadas.append((cx, cy))
        ax.annotate(cap, (cx, cy), fontsize=11, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORES[k], alpha=0.85))
    ax.set_xlabel(f"Componente 1 ({varianza[0]:.0%} de la varianza)")
    ax.set_ylabel(f"Componente 2 ({varianza[1]:.0%} de la varianza)")
    ax.set_title("Embeddings de las descripciones de prueba (PCA a 2 dimensiones)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(C.IMG / "mapa_embeddings.png", dpi=130)
    plt.close(fig)


def graficar_umbral(curvas: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (nombre, curva) in zip(axes, curvas.items()):
        ax.plot(curva["umbral"], curva["cobertura"], "o-", label="Cobertura (se clasifica sola)")
        ax.plot(curva["umbral"], curva["exactitud_aceptados"], "s-", label="Exactitud de las aceptadas")
        ax.axvline(C.UMBRAL_REVISION, color="gray", ls="--")
        ax.text(C.UMBRAL_REVISION - 0.01, 0.05, f"umbral {C.UMBRAL_REVISION:.2f}", rotation=90,
                ha="right", va="bottom", color="gray", fontsize=8)
        ax.set_title(nombre)
        ax.set_xlabel("Umbral de probabilidad")
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("Proporción")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Qué pasa si las descripciones con baja confianza van a revisión humana")
    fig.tight_layout()
    fig.savefig(C.IMG / "umbral_revision.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- principal
def main() -> None:
    C.IMG.mkdir(parents=True, exist_ok=True)
    C.MODELOS.mkdir(exist_ok=True)
    datos, manual = leer(C.ARCHIVO_DATOS), leer(C.ARCHIVO_MANUAL)
    entreno, validacion, prueba = dividir(datos)
    print(f"Entrenamiento {len(entreno)}, validación {len(validacion)}, prueba {len(prueba)}, manual {len(manual)}")

    resultados, predicciones = [], {}
    for nombre, modelo in modelos_tfidf().items():
        modelo.fit(entreno["descripcion"], entreno["capitulo"])
        predicciones[nombre] = (modelo.predict(prueba["descripcion"]), modelo.predict(manual["descripcion"]))

    emb = ClasificadorEmbeddings(dimension=C.DIMENSION, buckets=C.BUCKETS, epocas=C.EPOCAS,
                                 tasa=C.TASA_APRENDIZAJE, min_n=C.MIN_N, max_n=C.MAX_N, semilla=C.SEMILLA)
    emb.fit(entreno["descripcion"].tolist(), entreno["capitulo"].tolist(),
            validacion["descripcion"].tolist(), validacion["capitulo"].tolist())
    emb.guardar(C.ARCHIVO_MODELO)
    nombre_emb = "Embeddings NumPy (estilo fastText)"
    prob_prueba = emb.predict_proba(prueba["descripcion"])
    prob_manual = emb.predict_proba(manual["descripcion"])
    predicciones[nombre_emb] = (emb.clases_[prob_prueba.argmax(1)], emb.clases_[prob_manual.argmax(1)])

    for nombre, (p_prueba, p_manual) in predicciones.items():
        acc_p, f1_p = metricas(prueba["capitulo"], p_prueba)
        acc_m, f1_m = metricas(manual["capitulo"], p_manual)
        resultados.append({"modelo": nombre, "exactitud_prueba": acc_p, "f1_macro_prueba": f1_p,
                           "exactitud_manual": acc_m, "f1_macro_manual": f1_m})
    # Estabilidad: el modelo de embeddings depende de la semilla (pesos iniciales y orden de los ejemplos)
    estabilidad = []
    for semilla in C.SEMILLAS_ESTABILIDAD:
        otro = ClasificadorEmbeddings(dimension=C.DIMENSION, buckets=C.BUCKETS, epocas=C.EPOCAS,
                                      tasa=C.TASA_APRENDIZAJE, min_n=C.MIN_N, max_n=C.MAX_N, semilla=semilla)
        otro.fit(entreno["descripcion"].tolist(), entreno["capitulo"].tolist())
        estabilidad.append({"semilla": semilla,
                            "exactitud_prueba": accuracy_score(prueba["capitulo"], otro.predict(prueba["descripcion"])),
                            "exactitud_manual": accuracy_score(manual["capitulo"], otro.predict(manual["descripcion"]))})
    estabilidad = pd.DataFrame(estabilidad).round(4)
    estabilidad.to_csv(C.REPORTS / "estabilidad_semillas.csv", index=False)

    tabla = pd.DataFrame(resultados).round(4)
    tabla.to_csv(C.REPORTS / "metricas.csv", index=False)
    print("\n" + tabla.to_string(index=False))

    historial = pd.DataFrame(emb.historial).round(4)
    historial.to_csv(C.REPORTS / "historial_entrenamiento.csv", index=False)

    # Predicciones del conjunto manual, con las 2 mejores opciones del modelo de embeddings
    orden = np.argsort(-prob_manual, axis=1)
    salida = manual.copy()
    salida["pred_embeddings"] = emb.clases_[orden[:, 0]]
    salida["prob_1"] = prob_manual[np.arange(len(manual)), orden[:, 0]].round(3)
    salida["segunda_opcion"] = emb.clases_[orden[:, 1]]
    salida["prob_2"] = prob_manual[np.arange(len(manual)), orden[:, 1]].round(3)
    salida["va_a_revision"] = salida["prob_1"] < C.UMBRAL_REVISION
    salida["pred_tfidf_palabras"] = predicciones["TF-IDF palabras + regresión logística"][1]
    salida["pred_tfidf_letras"] = predicciones["TF-IDF trozos de letras + regresión logística"][1]
    salida.to_csv(C.REPORTS / "predicciones_manuales.csv", index=False)

    # Umbral de revisión humana
    correcto_p = emb.clases_[prob_prueba.argmax(1)] == prueba["capitulo"].to_numpy()
    correcto_m = salida["pred_embeddings"].to_numpy() == manual["capitulo"].to_numpy()
    curvas = {"Prueba sintética": curva_umbral(prob_prueba.max(1), correcto_p),
              "Descripciones manuales": curva_umbral(prob_manual.max(1), correcto_m)}
    pd.concat([c.assign(conjunto=n) for n, c in curvas.items()]).round(4).to_csv(C.REPORTS / "umbral.csv", index=False)

    # Gráficos
    graficar_entrenamiento(historial)
    graficar_confusion(manual["capitulo"], salida["pred_embeddings"],
                       "Matriz de confusión: descripciones manuales (embeddings)", "matriz_confusion_manual.png")
    graficar_mapa(emb.vectores(prueba["descripcion"]), prueba["capitulo"].to_numpy())
    graficar_umbral(curvas)

    # Búsqueda semántica: las descripciones de entrenamiento más parecidas
    base = emb.vectores(entreno["descripcion"])
    ejemplos = ["Motor diesel para grupo electrogeno", "French fries frozen, pre-fried, 2.5 kg bags",
                "Polos de algodon pima tejido jersey para niño"]
    lineas_vecinos = []
    for texto in ejemplos:
        idx, sim = vecinos(base, emb.vectores([texto])[0], k=3)
        lineas_vecinos.append(f"\n**{texto}**\n")
        for i, s in zip(idx, sim):
            fila = entreno.iloc[i]
            lineas_vecinos.append(f"- {s:.2f} · [{fila['capitulo']}] {fila['descripcion']}")

    # Resumen en Markdown
    aceptadas_m = salida[~salida["va_a_revision"]]
    errores = salida[salida["pred_embeddings"] != salida["capitulo"]]
    md = ["# Resumen de resultados", "",
          f"Datos: {len(entreno)} de entrenamiento, {len(validacion)} de validación, "
          f"{len(prueba)} de prueba y {len(manual)} descripciones manuales.", "",
          "## Exactitud y F1 macro", "",
          "| Modelo | Exactitud prueba | F1 macro prueba | Exactitud manual | F1 macro manual |",
          "|---|---|---|---|---|"]
    for r in resultados:
        md.append(f"| {r['modelo']} | {r['exactitud_prueba']:.1%} | {r['f1_macro_prueba']:.3f} | "
                  f"{r['exactitud_manual']:.1%} | {r['f1_macro_manual']:.3f} |")
    md += ["", f"## Estabilidad del modelo de embeddings ({len(estabilidad)} semillas)", "",
           f"- Exactitud en prueba: promedio {estabilidad['exactitud_prueba'].mean():.1%}, "
           f"mínimo {estabilidad['exactitud_prueba'].min():.1%}, máximo {estabilidad['exactitud_prueba'].max():.1%}.",
           f"- Exactitud en manuales: promedio {estabilidad['exactitud_manual'].mean():.1%}, "
           f"mínimo {estabilidad['exactitud_manual'].min():.1%}, máximo {estabilidad['exactitud_manual'].max():.1%}."]
    md += ["", f"## Revisión humana con umbral {C.UMBRAL_REVISION:.2f} (descripciones manuales)", "",
           f"- Se clasifican solas: {len(aceptadas_m)} de {len(salida)} ({len(aceptadas_m) / len(salida):.0%}).",
           f"- Exactitud de las que se clasifican solas: {(aceptadas_m['pred_embeddings'] == aceptadas_m['capitulo']).mean():.1%}.",
           f"- Van a revisión: {int(salida['va_a_revision'].sum())}.", "",
           "## Errores del modelo de embeddings en las descripciones manuales", "",
           "| Descripción | Real | Predicho | Prob. | Segunda opción |", "|---|---|---|---|---|"]
    for _, r in errores.iterrows():
        md.append(f"| {r['descripcion']} | {r['capitulo']} | {r['pred_embeddings']} | {r['prob_1']:.2f} | "
                  f"{r['segunda_opcion']} ({r['prob_2']:.2f}) |")
    md += ["", "## Búsqueda semántica: descripciones de entrenamiento más parecidas (similitud coseno)"]
    md += lineas_vecinos
    (C.REPORTS / "resumen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nReportes en {C.REPORTS.relative_to(C.RAIZ)}/ y modelo en {C.ARCHIVO_MODELO.relative_to(C.RAIZ)}")


if __name__ == "__main__":
    main()
