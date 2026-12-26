"""Rutas, semillas y catálogo de capítulos usados en todo el proyecto."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
REPORTS = RAIZ / "reports"
IMG = REPORTS / "img"
MODELOS = RAIZ / "models"

ARCHIVO_DATOS = DATA / "descripciones.csv"
ARCHIVO_MANUAL = DATA / "descripciones_manuales.csv"
ARCHIVO_MODELO = MODELOS / "modelo_embeddings.npz"

SEMILLA = 42
N_POR_CAPITULO = 220          # descripciones sintéticas por capítulo
PROP_VALIDACION = 0.15
PROP_PRUEBA = 0.15

# Hiperparámetros del clasificador con embeddings (estilo fastText)
DIMENSION = 32                # largo de cada vector (embedding)
BUCKETS = 2 ** 17             # tamaño de la tabla de hashing (131,072 filas)
EPOCAS = 12
TASA_APRENDIZAJE = 0.4        # baja en línea recta hasta 0 durante el entrenamiento
MIN_N, MAX_N = 3, 5           # largo de los trozos de letras (n-gramas de caracteres)

SEMILLAS_ESTABILIDAD = [1, 2, 3, 4, 5]  # para ver cuánto cambia el resultado al reentrenar

# Umbral de confianza: por debajo, la descripción va a revisión humana
UMBRAL_REVISION = 0.70

# Capítulos del Sistema Armonizado (nombre corto en español)
CAPITULOS = {
    "03": "Pescados, crustáceos y moluscos",
    "07": "Hortalizas",
    "08": "Frutas",
    "09": "Café, té y especias",
    "20": "Conservas y jugos de hortalizas o frutas",
    "23": "Harinas de pescado y alimentos para animales",
    "26": "Minerales y concentrados",
    "61": "Prendas de vestir de punto",
    "62": "Prendas de vestir que no son de punto",
    "71": "Metales preciosos y joyería",
    "84": "Máquinas y aparatos mecánicos",
    "85": "Máquinas y aparatos eléctricos",
}
