# Clasificador de capítulos arancelarios con embeddings

Un modelo que lee la descripción de una mercancía, tal como aparece en una factura comercial o en una declaración de aduanas, y sugiere su **capítulo del Sistema Armonizado** (los 2 primeros dígitos de la partida arancelaria). Por ejemplo, `POTA CONG. EN BLOQUES LOTE 2311` → capítulo **03** (pescados, crustáceos y moluscos).

El modelo está hecho **desde cero con NumPy**: cada trozo de texto se convierte en un vector (embedding) y esos vectores se aprenden con descenso de gradiente, con la misma idea de fastText. Luego se compara contra dos líneas base clásicas con scikit-learn. No necesita GPU, claves de API ni internet, y todo corre en menos de un minuto.

> **Aviso.** Es un proyecto educativo con datos sintéticos. Solo sugiere el capítulo (2 dígitos), no la subpartida completa. La clasificación arancelaria oficial sigue las Reglas Generales de Interpretación del Sistema Armonizado y la revisa un especialista.

## Objetivo

1. Entender qué es un **embedding** y cómo se aprende, escribiendo el modelo y sus gradientes a mano.
2. Construir un **clasificador de texto** para un problema real de comercio exterior: descripciones cortas, en mayúsculas, con abreviaturas, errores de tipeo y mezcla de español e inglés.
3. Medir con honestidad: probar con datos que el modelo no vio y con descripciones **escritas a mano** con otras palabras.
4. Usar la **probabilidad** del modelo para decidir qué se clasifica solo y qué va a **revisión humana**.

## Cómo funciona

```mermaid
flowchart LR
    A["generar_datos.py<br/>2,640 descripciones sintéticas"] --> B["Dividir<br/>70 % entrenamiento<br/>15 % validación · 15 % prueba"]
    B --> C["Partir cada descripción en piezas<br/>palabras, pares y trozos de letras"]
    C --> D["Hash crc32<br/>pieza → fila de la tabla E"]
    D --> E["Promedio de las filas<br/>= embedding de la descripción"]
    E --> F["Capa lineal + softmax<br/>probabilidad por capítulo"]
    F --> G{"¿Probabilidad<br/>≥ 0.70?"}
    G -- "Sí" --> H["Se acepta sola"]
    G -- "No" --> I["Revisión humana<br/>con 2 opciones"]
    E --> J["Búsqueda de descripciones<br/>parecidas (coseno)"]
    B --> K["Líneas base<br/>TF-IDF + regresión logística"]
```

### 1. De texto a piezas

Primero se normaliza el texto (minúsculas, sin tildes, sin signos). Luego cada descripción se parte en tres tipos de piezas:

| Tipo | Ejemplo para `pota cong` | Para qué sirve |
|---|---|---|
| Palabras | `pota`, `cong` | el significado directo |
| Pares de palabras | `pota_cong` | combinaciones como *tejido plano* o *en conserva* |
| Trozos de 3 a 5 letras | `<po`, `pot`, `ota>`, `<con`, ... | aguantar errores de tipeo y abreviaturas (*cong.*, *congelado*, *cogelado*) |

### 2. El truco del hash

En vez de armar un diccionario con todas las piezas posibles, cada pieza se convierte en un número de fila con una función hash. Con $B = 131{,}072$ filas:

$$
\text{fila}(\text{pieza}) = \text{crc32}(\text{pieza}) \bmod B
$$

Se usa `crc32` porque da el mismo número en cualquier computadora. La función `hash()` de Python cambia en cada ejecución y haría que el modelo no se pueda reproducir.

### 3. El embedding de una descripción

La tabla $E$ tiene $B$ filas y $d = 32$ columnas. Cada fila es el vector de una pieza. El vector de una descripción con piezas $j_1, \dots, j_n$ es el promedio de sus filas:

$$
h = \frac{1}{n} \sum_{k=1}^{n} E_{j_k}
$$

### 4. De vector a probabilidades

Una capa lineal convierte $h$ en un puntaje por capítulo y la función softmax lo convierte en probabilidades que suman 1:

$$
z = h W + b
$$

$$
p_c = \frac{e^{z_c}}{\sum_{k} e^{z_k}}
$$

### 5. Aprender con descenso de gradiente

Para un ejemplo cuyo capítulo correcto es $y$, la pérdida es la entropía cruzada:

$$
L = -\ln p_y
$$

Sus derivadas tienen una forma sencilla. Si $e_y$ es un vector de ceros con un 1 en la posición $y$:

$$
\frac{\partial L}{\partial z} = p - e_y
$$

$$
\frac{\partial L}{\partial W} = h^{\top} (p - e_y), \qquad \frac{\partial L}{\partial b} = p - e_y
$$

$$
\frac{\partial L}{\partial E_{j_k}} = \frac{1}{n} \, W (p - e_y)
$$

La última fórmula dice que cada pieza de la descripción recibe la misma parte del error. Si una pieza aparece dos veces, recibe el doble. Por eso el código usa `np.subtract.at`, que suma bien cuando una fila se repite.

Los parámetros se actualizan ejemplo por ejemplo con una tasa de aprendizaje que empieza en $\eta_0 = 0.4$ y baja en línea recta hasta 0, como en fastText:

$$
\eta_t = \eta_0 \left( 1 - \frac{t}{T} \right)
$$

La prueba `test_gradientes_coinciden_con_derivada_numerica` compara estas fórmulas con la derivada numérica, para comprobar que el gradiente está bien escrito.

### 6. Revisión humana y búsqueda de parecidos

Si la probabilidad del capítulo más probable es menor que 0.70, la descripción va a revisión con sus 2 mejores opciones. Además, como cada descripción ya es un vector, se pueden buscar las descripciones de entrenamiento más parecidas con la similitud coseno (después de restar el vector promedio):

$$
\text{sim}(u, v) = \frac{u \cdot v}{\lVert u \rVert \, \lVert v \rVert}
$$

## Datos

`src/generar_datos.py` arma 2,640 descripciones (220 por capítulo) a partir de 56 grupos de productos, con plantillas, y luego las ensucia como en la vida real: mayúsculas, abreviaturas (*cong.*, *fco.*, *alg.*), errores de tipeo, códigos de orden de compra y de lote, y una de cada cuatro en inglés.

Los 12 capítulos incluyen pares que se confunden en la práctica:

| Capítulo | Nombre corto | Se confunde con |
|---|---|---|
| 03 | Pescados, crustáceos y moluscos | 23 (harina de pescado) |
| 07 | Hortalizas | 20 (espárrago fresco o en conserva) |
| 08 | Frutas | 20 (mango fresco o en almíbar) |
| 09 | Café, té y especias | 07 (el jengibre fresco va en el 09) |
| 20 | Conservas y jugos de hortalizas o frutas | 07, 08 |
| 23 | Harinas de pescado y alimentos para animales | 03 |
| 26 | Minerales y concentrados | 71 (concentrado con plata) |
| 61 | Prendas de vestir de punto | 62 (punto o tejido plano) |
| 62 | Prendas de vestir que no son de punto | 61 |
| 71 | Metales preciosos y joyería | 26 |
| 84 | Máquinas y aparatos mecánicos | 85 (motor diésel o eléctrico) |
| 85 | Máquinas y aparatos eléctricos | 84 |

Algunos casos que suelen sorprender: una **laptop** y una **refrigeradora** van al capítulo 84, mientras que un **horno microondas** y un **celular** van al 85. Las **papas prefritas congeladas** van al 20 y no al 07, porque ya están preparadas.

`data/descripciones_manuales.csv` tiene 48 descripciones (4 por capítulo) escritas a mano con palabras y formatos que el generador no usa, por ejemplo *Langostino vannamei entero congelado talla 40/50* o *Aretes de plata 950 con turquesa*. Sirven para ver cómo le va al modelo fuera de sus plantillas.

## Resultados

Tres modelos entrenados con los mismos 1,848 ejemplos. Las dos líneas base usan TF-IDF, que cuenta cuántas veces aparece cada pieza en una descripción y le baja el peso a las piezas que aparecen en casi todas; luego una regresión logística aprende qué piezas apuntan a cada capítulo.

| Modelo | Exactitud prueba (396) | F1 macro prueba | Exactitud manual (48) | F1 macro manual |
|---|---|---|---|---|
| TF-IDF palabras + regresión logística | 99.2 % | 0.992 | 97.9 % | 0.979 |
| TF-IDF trozos de letras + regresión logística | 99.2 % | 0.992 | 100.0 % | 1.000 |
| Embeddings NumPy (estilo fastText) | 99.0 % | 0.990 | 93.8 % | 0.934 |

Al reentrenar los embeddings con 5 semillas distintas, la exactitud en prueba queda entre 99.0 % y 99.2 %, y en las manuales entre 93.8 % y 95.8 %. Con solo 48 descripciones manuales, cada error mueve la exactitud en 2.1 puntos.

**Lo que enseñan estos números:**

- En la prueba sintética los tres modelos superan el 99 %, porque esos ejemplos salen de las mismas plantillas que el entrenamiento. Las descripciones manuales son la prueba más honesta.
- La **línea base con trozos de letras gana**. Con pocos datos, un modelo clásico bien armado suele ser difícil de superar. Por eso siempre conviene entrenar una línea base antes de algo más complejo.
- Lo que el modelo de embeddings da además es un **vector por descripción**: con él se dibuja el mapa de capítulos, se buscan descripciones parecidas y se puede reutilizar en otros modelos.

### Entrenamiento

La pérdida baja y la exactitud de validación pasa de 8.6 % en la primera época a 99.7 % en la última. Las dos primeras épocas avanzan lento porque los pesos $W$ empiezan en cero.

![Curva de entrenamiento](reports/img/curva_entrenamiento.png)

### Mapa de los embeddings

Los 32 números de cada descripción de prueba se proyectan a 2 con PCA. Los minerales (26) quedan aparte, las prendas de punto y de tejido plano (61 y 62) quedan juntas, y las máquinas mecánicas y eléctricas (84 y 85) se montan. Son justo los pares difíciles.

![Mapa de embeddings](reports/img/mapa_embeddings.png)

### Errores en las descripciones manuales

![Matriz de confusión](reports/img/matriz_confusion_manual.png)

| Descripción | Real | Predicho | Probabilidad | Segunda opción |
|---|---|---|---|---|
| Cebollas blancas frescas | 07 | 08 | 0.62 | 07 (0.38) |
| Polos de algodon pima tejido jersey para niño | 61 | 62 | 0.52 | 61 (0.46) |
| Medias de algodon para hombre | 61 | 62 | 0.54 | 61 (0.43) |

Los tres errores tienen probabilidad menor que 0.70, así que los tres irían a revisión humana, y en los tres la respuesta correcta es la segunda opción.

### Revisión humana

Con el umbral de 0.70, en las descripciones manuales se clasifican solas 42 de 48 (88 %) y todas esas 42 son correctas. Las otras 6 van a revisión. En la prueba sintética se clasifica sola el 95 % y también sin errores. Subir el umbral manda más descripciones a revisión, y bajarlo deja pasar errores.

![Umbral de revisión](reports/img/umbral_revision.png)

### Un ejemplo para revisar

```text
$ python src/clasificar.py "Grupo electrógeno diésel de 100 kVA"

Grupo electrógeno diésel de 100 kVA
  Capítulo sugerido: 84 Máquinas y aparatos mecánicos (68%, va a revisión humana)
  Otra opción:       85 Máquinas y aparatos eléctricos (24%)
  Otra opción:       62 Prendas de vestir que no son de punto (2%)
```

El modelo nunca vio un grupo electrógeno. Ve *diésel* y piensa en el motor del capítulo 84, pero un grupo electrógeno completo va en la partida 85.02, capítulo 85. Como su confianza es baja, lo manda a revisión, que es justo lo que se quiere.

Las descripciones parecidas que muestra `clasificar.py` son del mismo capítulo, pero no siempre del mismo producto. Estos embeddings se entrenaron para separar capítulos, no para entender cada producto. Para búsquedas más finas se usan embeddings entrenados con mucho más texto.

## Cómo replicarlo

Necesitas Python 3.10 o más reciente.

```bash
git clone https://github.com/cordovatorres8/hs-chapter-classifier.git
cd hs-chapter-classifier
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/generar_datos.py      # crea data/descripciones.csv
python src/entrenar.py           # entrena los 3 modelos y escribe reports/
python src/clasificar.py "Cafe verde arabica en sacos de 69 kg" "Cable de cobre aislado"
python -m pytest -q              # 7 pruebas
```

`entrenar.py` tarda menos de un minuto en una laptop y guarda el modelo en `models/` (no se sube al repositorio porque pesa unos 15 MB). Los resultados son reproducibles: con las mismas semillas salen los mismos números.

Para probar con tus propios datos, reemplaza `data/descripciones.csv` por un archivo con las columnas `descripcion` y `capitulo` (el capítulo como texto de 2 dígitos, por ejemplo `03`) y vuelve a correr `entrenar.py`.

## Estructura

```text
hs-chapter-classifier/
├── data/
│   ├── descripciones.csv             # 2,640 descripciones sintéticas
│   └── descripciones_manuales.csv    # 48 descripciones escritas a mano
├── reports/
│   ├── img/                          # 4 gráficos
│   ├── metricas.csv                  # exactitud y F1 de los 3 modelos
│   ├── historial_entrenamiento.csv   # pérdida y exactitud por época
│   ├── estabilidad_semillas.csv      # resultado con 5 semillas
│   ├── predicciones_manuales.csv     # predicción de cada modelo y 2 mejores opciones
│   ├── umbral.csv                    # cobertura y exactitud por umbral
│   └── resumen.md
├── src/
│   ├── config.py                     # rutas, semillas, capítulos e hiperparámetros
│   ├── generar_datos.py              # generador de descripciones
│   ├── embeddings.py                 # el modelo en NumPy
│   ├── entrenar.py                   # entrena, compara y grafica
│   └── clasificar.py                 # clasifica descripciones nuevas
└── tests/
    └── test_clasificador.py
```

## Para seguir aprendiendo

- Cambiar los embeddings propios por un modelo preentrenado multilingüe (por ejemplo de la librería `sentence-transformers`) y comparar.
- Bajar de capítulo (2 dígitos) a partida (4 dígitos), donde las confusiones son más finas.
- Probar otros valores de `DIMENSION`, `EPOCAS` y `TASA_APRENDIZAJE` en `src/config.py`, mirando siempre la validación y no las descripciones manuales.

## Referencias

- Joulin, A., Grave, E., Bojanowski, P. y Mikolov, T. (2016). [Bag of Tricks for Efficient Text Classification](https://arxiv.org/abs/1607.01759).
- Bojanowski, P., Grave, E., Joulin, A. y Mikolov, T. (2017). [Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606).
- Organización Mundial de Aduanas, responsable del Sistema Armonizado: [wcoomd.org](https://www.wcoomd.org)

## Licencia

MIT
