# Resumen de resultados

Datos: 1848 de entrenamiento, 396 de validación, 396 de prueba y 48 descripciones manuales.

## Exactitud y F1 macro

| Modelo | Exactitud prueba | F1 macro prueba | Exactitud manual | F1 macro manual |
|---|---|---|---|---|
| TF-IDF palabras + regresión logística | 99.2% | 0.992 | 97.9% | 0.979 |
| TF-IDF trozos de letras + regresión logística | 99.2% | 0.992 | 100.0% | 1.000 |
| Embeddings NumPy (estilo fastText) | 99.0% | 0.990 | 93.8% | 0.934 |

## Estabilidad del modelo de embeddings (5 semillas)

- Exactitud en prueba: promedio 99.1%, mínimo 99.0%, máximo 99.2%.
- Exactitud en manuales: promedio 94.2%, mínimo 93.8%, máximo 95.8%.

## Revisión humana con umbral 0.70 (descripciones manuales)

- Se clasifican solas: 42 de 48 (88%).
- Exactitud de las que se clasifican solas: 100.0%.
- Van a revisión: 6.

## Errores del modelo de embeddings en las descripciones manuales

| Descripción | Real | Predicho | Prob. | Segunda opción |
|---|---|---|---|---|
| Cebollas blancas frescas | 07 | 08 | 0.62 | 07 (0.38) |
| Polos de algodon pima tejido jersey para niño | 61 | 62 | 0.52 | 61 (0.46) |
| Medias de algodon para hombre | 61 | 62 | 0.54 | 61 (0.43) |

## Búsqueda semántica: descripciones de entrenamiento más parecidas (similitud coseno)

**Motor diesel para grupo electrogeno**

- 0.98 · [84] ELECTROBOMBA CETRIFUGA, 2 HP, PARA RIEGO, EN JABA DE MADERA LOTE 5140
- 0.94 · [84] MOTOR DIESEL PARA MAQUINARIA 4 CILINDROS X 1 UNIDAD
- 0.93 · [84] Motor dieesl repotenciado para maquinaria

**French fries frozen, pre-fried, 2.5 kg bags**

- 0.99 · [20] FROZEN FRENCH FRIES, 2.5 KG BAGS, STRAIGHT CUT
- 0.99 · [20] po 39192 frozen french friies 2.5 kg bags straight cut
- 0.96 · [20] papas fritas congeladas cotre baston en bolsas de 2.5 kg cajas x 4 kg

**Polos de algodon pima tejido jersey para niño**

- 0.96 · [62] Casaca de algodon
- 0.95 · [61] Camiseta de algodon pima x 12 unidades
- 0.95 · [62] camisa de algodon popleina en bolsas individuales
