"""Genera descripciones de mercancías sintéticas, como las que aparecen en una
factura comercial o en una declaración de aduanas, etiquetadas con su capítulo
del Sistema Armonizado (los 2 primeros dígitos de la partida).

Cada producto tiene nombres en español e inglés, atributos (estado, variedad,
calidad) y empaques. Las descripciones se arman con plantillas y luego se
"ensucian" como en la vida real: mayúsculas, tildes que faltan, abreviaturas,
errores de tipeo y códigos de lote.

Uso:
    python src/generar_datos.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import ARCHIVO_DATOS, CAPITULOS, DATA, N_POR_CAPITULO, SEMILLA

# Cada producto: (capítulo, nombres en español, nombres en inglés,
#                 atributos en español, atributos en inglés)
PRODUCTOS = [
    # 03 Pescados, crustáceos y moluscos (frescos, refrigerados o congelados)
    ("03", ["pota congelada", "calamar gigante congelado", "pota en bloques"], ["frozen giant squid", "frozen jumbo squid"],
     ["en tubos limpios", "en filetes", "tentaculos", "dosidicus gigas", "sin piel"], ["tubes", "fillets", "tentacles", "skinless"]),
    ("03", ["langostinos congelados", "colas de langostino", "camarones congelados"], ["frozen shrimp", "frozen prawns"],
     ["sin cabeza", "pelados y desvenados", "con cascara", "talla 21/25", "iqf"], ["headless", "peeled deveined", "shell on", "size 21/25"]),
    ("03", ["filete de perico congelado", "perico mahi mahi congelado"], ["frozen mahi mahi fillets"],
     ["porciones al vacio", "sin espinas", "sin piel"], ["vacuum packed portions", "boneless", "skinless"]),
    ("03", ["trucha fresca", "trucha entera eviscerada"], ["fresh rainbow trout", "chilled trout"],
     ["refrigerada", "sin espinas", "en hielo"], ["chilled", "boneless", "on ice"]),
    ("03", ["conchas de abanico congeladas", "vieiras congeladas"], ["frozen scallops"],
     ["con coral", "sin coral", "carne de concha", "iqf"], ["roe on", "roe off", "meat"]),

    # 07 Hortalizas (frescas, refrigeradas o congeladas, sin cocinar ni conservar)
    ("07", ["esparragos verdes frescos", "esparrago verde", "esparragos frescos"], ["fresh green asparagus"],
     ["calibre jumbo", "en atados de 1 lb", "refrigerados", "puntas"], ["jumbo size", "1 lb bunches", "chilled", "tips"]),
    ("07", ["cebolla amarilla", "cebolla roja fresca"], ["fresh yellow onion", "red onions"],
     ["calibre grande", "en sacos de 25 kg", "seleccionada"], ["large size", "in mesh bags"]),
    ("07", ["ajo fresco", "ajo morado"], ["fresh garlic"], ["calibre 6", "en cabezas", "en mallas"], ["size 6", "whole bulbs"]),
    ("07", ["alcachofa fresca", "alcachofas enteras"], ["fresh artichokes"],
     ["refrigerada", "calibre 18", "enteras"], ["chilled", "whole"]),
    ("07", ["esparragos congelados", "arvejas congeladas", "brocoli congelado"], ["frozen asparagus", "frozen green peas", "frozen broccoli"],
     ["iqf", "sin cocer"], ["iqf", "uncooked"]),

    # 08 Frutas (frescas, secas o congeladas sin cocinar)
    ("08", ["palta hass", "paltas frescas", "aguacate hass"], ["fresh hass avocados", "hass avocado"],
     ["calibre 18", "organica", "cat. i", "refrigerada"], ["size 18", "organic", "class i"]),
    ("08", ["arandanos frescos", "arandano fresco"], ["fresh blueberries"],
     ["clamshell 125 g", "variedad biloxi", "organicos"], ["125 g clamshells", "organic"]),
    ("08", ["uva fresca red globe", "uvas frescas", "uva sin pepa"], ["fresh table grapes", "red globe grapes"],
     ["variedad crimson", "en bolsas", "calibre xl"], ["crimson seedless", "xl size"]),
    ("08", ["mango fresco kent", "mangos frescos"], ["fresh kent mangoes"],
     ["calibre 8", "tratamiento hidrotermico"], ["size 8", "hot water treated"]),
    ("08", ["mandarinas frescas", "mandarina w murcott"], ["fresh mandarins"], ["calibre 2", "sin semilla"], ["seedless"]),
    ("08", ["mango congelado en cubos", "fresas congeladas"], ["frozen mango chunks", "frozen strawberries"],
     ["sin cocer", "iqf", "sin azucar"], ["uncooked", "iqf", "no sugar added"]),
    ("08", ["pasas morenas", "castanas de brasil"], ["raisins", "brazil nuts"], ["seleccionadas", "sin cascara"], ["shelled", "select"]),

    # 09 Café, té y especias
    ("09", ["cafe verde", "cafe en grano sin tostar", "cafe pergamino"], ["green coffee beans", "unroasted coffee"],
     ["arabica", "organico", "grado 1", "comercio justo", "en sacos de 69 kg"], ["arabica", "organic", "fair trade"]),
    ("09", ["cafe tostado en grano", "cafe tostado molido"], ["roasted coffee beans", "ground roasted coffee"],
     ["tueste medio", "en bolsas valvuladas"], ["medium roast", "valve bags"]),
    ("09", ["paprika seca entera", "pimenton molido", "aji paprika seco"], ["dried paprika pods", "ground paprika"],
     ["sin pedunculo", "asta 120", "deshidratada"], ["stemless", "asta 120"]),
    ("09", ["jengibre fresco", "kion fresco"], ["fresh ginger root"], ["organico", "lavado"], ["organic", "washed"]),
    ("09", ["curcuma seca", "pimienta negra en grano"], ["dried turmeric", "black pepper"], ["organica", "entera", "molida"], ["organic", "whole", "ground"]),

    # 20 Conservas, jugos y otras preparaciones de hortalizas y frutas
    ("20", ["esparragos en conserva", "esparrago blanco en conserva", "esparragos verdes en frasco"], ["canned asparagus", "white asparagus in jars"],
     ["frasco 330 g", "latas de 425 g", "en agua y sal"], ["330 g jars", "425 g cans"]),
    ("20", ["corazones de alcachofa en conserva", "alcachofa en frasco"], ["canned artichoke hearts", "marinated artichokes"],
     ["en aceite", "marinados", "latas"], ["in oil", "marinated", "tins"]),
    ("20", ["pimiento piquillo en conserva", "aceitunas negras en conserva"], ["canned piquillo peppers", "canned black olives"],
     ["frascos de vidrio", "latas de 3 kg"], ["glass jars", "3 kg tins"]),
    ("20", ["jugo concentrado de maracuya", "pulpa de mango", "mermelada de mango"], ["passion fruit juice concentrate", "mango puree"],
     ["50 brix", "asepticos", "en tambores"], ["50 brix", "aseptic drums"]),
    ("20", ["papas prefritas congeladas", "papas fritas congeladas"], ["frozen french fries", "pre-fried frozen potatoes"],
     ["corte baston", "en bolsas de 2.5 kg"], ["straight cut", "2.5 kg bags"]),
    ("20", ["mango en almibar", "duraznos en almibar"], ["mango in syrup", "peaches in syrup"], ["latas", "en mitades"], ["cans", "halves"]),

    # 23 Harinas de pescado y alimentos para animales
    ("23", ["harina de pescado", "harina de anchoveta"], ["fish meal", "fishmeal"],
     ["prime 67 % proteina", "estandar", "con antioxidante", "steam dried", "en sacos de 50 kg"], ["prime 67% protein", "standard grade"]),
    ("23", ["torta de soya", "residuos de soya"], ["soybean meal", "soy cake"],
     ["para alimento balanceado", "a granel"], ["for feed", "bulk"]),
    ("23", ["alimento balanceado para camarones", "alimento para peces"], ["shrimp feed", "fish feed pellets"],
     ["pellets", "en sacos de 25 kg", "35 % proteina"], ["pellets", "25 kg bags"]),
    ("23", ["alimento para perros", "comida para mascotas"], ["dry dog food", "pet food"], ["croquetas", "bolsas de 15 kg"], ["kibble", "15 kg bags"]),

    # 26 Minerales y concentrados metalíferos
    ("26", ["concentrado de cobre", "concentrados de cobre"], ["copper concentrate", "copper concentrates"],
     ["cu 25 %", "humedad 8 %", "con contenido de plata"], ["cu 25%", "moisture 8%"]),
    ("26", ["concentrado de zinc", "concentrado de plomo", "concentrado de molibdeno"], ["zinc concentrate", "lead concentrate", "molybdenum concentrate"],
     ["zn 50 %", "pb 60 %", "mo 48 %"], ["zn 50%", "pb 60%"]),

    # 61 Prendas de vestir de punto (polos, chompas, medias)
    ("61", ["polo de algodon", "t-shirt de punto", "camiseta de algodon pima"], ["cotton t-shirt", "knitted t-shirt", "pima cotton tee"],
     ["tejido de punto", "jersey", "cuello redondo", "manga corta"], ["knitted", "jersey knit", "crew neck"]),
    ("61", ["chompa de alpaca", "sueter de punto", "cardigan de alpaca"], ["alpaca sweater", "knitted pullover"],
     ["tejido de punto", "baby alpaca", "tejido a mano"], ["knitted", "hand knitted"]),
    ("61", ["camisa polo de punto", "polera de punto"], ["knitted polo shirt", "knitted hoodie"], ["pique", "de punto", "talla m"], ["pique knit", "size m"]),
    ("61", ["medias de algodon", "calcetines"], ["cotton socks"], ["de punto", "pack x 3"], ["3 pack"]),

    # 62 Prendas de vestir que no son de punto (tejido plano)
    ("62", ["camisa de algodon", "camisa de vestir", "camisa de tejido plano"], ["woven cotton shirt", "dress shirt"],
     ["tejido plano", "popelina", "manga larga", "oxford"], ["woven", "poplin", "long sleeve"]),
    ("62", ["pantalon jean", "pantalon de mezclilla", "jean denim"], ["denim jeans", "woven trousers"],
     ["tejido plano", "denim 12 oz", "para hombre"], ["woven", "12 oz denim", "mens"]),
    ("62", ["blusa de seda", "casaca de algodon", "vestido de lino"], ["silk blouse", "cotton jacket", "linen dress"],
     ["tejido plano", "para dama"], ["woven", "ladies"]),

    # 71 Metales preciosos y joyería
    ("71", ["oro en bruto", "barras de oro dore", "oro aleado"], ["unwrought gold", "gold dore bars"],
     ["ley 90 %", "con plata", "para refinacion"], ["90% gold", "for refining"]),
    ("71", ["plata en bruto", "barras de plata"], ["unwrought silver", "silver bars"], ["ley 999", "en granallas"], ["999 fine", "grains"]),
    ("71", ["joyeria de plata", "anillos de plata", "collares de oro"], ["silver jewelry", "gold necklaces"],
     ["925", "18 k", "con piedras"], ["925 sterling", "18k"]),

    # 84 Máquinas y aparatos mecánicos (incluye computadoras y refrigeradoras)
    ("84", ["bomba centrifuga", "electrobomba centrifuga", "bomba de agua"], ["centrifugal pump", "water pump"],
     ["acero inoxidable", "2 hp", "para riego"], ["stainless steel", "2 hp"]),
    ("84", ["motor diesel", "motor de combustion interna"], ["diesel engine", "combustion engine"],
     ["4 cilindros", "para maquinaria", "repotenciado"], ["4 cylinders", "for machinery"]),
    ("84", ["compresor de aire", "valvula de bola", "rodamientos de bolas"], ["air compressor", "ball valve", "ball bearings"],
     ["industrial", "de acero", "repuesto"], ["industrial", "steel", "spare part"]),
    ("84", ["laptop", "computadora portatil"], ["laptop computer", "notebook pc"], ["core i5", "16 gb ram", "14 pulgadas"], ["16 gb ram", "14 inch"]),
    ("84", ["refrigeradora domestica", "congeladora horizontal"], ["household refrigerator", "chest freezer"], ["no frost", "300 litros"], ["no frost", "300 l"]),
    ("84", ["excavadora sobre orugas", "cargador frontal"], ["crawler excavator", "wheel loader"], ["usada", "20 toneladas"], ["used", "20 t"]),

    # 85 Máquinas y aparatos eléctricos
    ("85", ["motor electrico", "motor electrico trifasico", "motor electrico monofasico"], ["electric motor", "three phase electric motor"],
     ["5 hp", "220 v", "60 hz"], ["5 hp", "220 v"]),
    ("85", ["cable electrico", "cable de cobre aislado", "conductor electrico"], ["insulated copper cable", "electric wire"],
     ["thw 12 awg", "en rollos", "450/750 v"], ["12 awg", "rolls"]),
    ("85", ["transformador", "transformador de distribucion"], ["power transformer"], ["50 kva", "trifasico"], ["50 kva", "three phase"]),
    ("85", ["bateria de litio", "panel solar fotovoltaico"], ["lithium battery", "solar panel"], ["12 v", "550 w"], ["12 v", "550 w"]),
    ("85", ["telefono celular", "smartphone"], ["mobile phone", "smartphone"], ["128 gb", "liberado"], ["128 gb", "unlocked"]),
    ("85", ["horno microondas", "televisor led"], ["microwave oven", "led tv"], ["20 litros", "55 pulgadas"], ["20 l", "55 inch"]),
]

# Empaques según el tipo de mercancía ("" = la descripción no menciona empaque)
EMPAQUES = {
    "alimentos": (["en cajas de 10 kg", "cajas de carton", "en pallets", "cajas x 4 kg", "", "", ""],
                  ["in 10 kg cartons", "on pallets", "", ""]),
    "granel": (["a granel", "en big bags", "en contenedor de 20", "", ""],
               ["in bulk", "big bags", "", ""]),
    "prendas": (["en cajas de carton", "x 12 unidades", "en bolsas individuales", "", ""],
                ["12 units per carton", "polybags", "", ""]),
    "metales": (["en cajas selladas", "x 1 unidad", "", ""], ["sealed boxes", "", ""]),
    "equipos": (["en jaba de madera", "x 1 unidad", "en pallets", "", ""],
                ["wooden crate", "1 unit", "on pallets", "", ""]),
}
TIPO_EMPAQUE = {"03": "alimentos", "07": "alimentos", "08": "alimentos", "09": "alimentos",
                "20": "alimentos", "23": "alimentos", "26": "granel", "61": "prendas",
                "62": "prendas", "71": "metales", "84": "equipos", "85": "equipos"}

# Abreviaturas típicas de documentos de aduana
ABREVIATURAS = {
    "congelado": "cong.", "congelados": "cong.", "congelada": "cong.", "fresco": "fco.",
    "frescos": "fcos.", "cajas": "cj", "algodon": "alg.", "electrico": "elect.",
    "conserva": "cons.", "kilogramos": "kg", "concentrado": "conc.", "industrial": "ind.",
}


def _errar(palabra: str, rng: np.random.Generator) -> str:
    """Introduce un error de tipeo: borra, duplica o intercambia una letra."""
    if len(palabra) < 5:
        return palabra
    i = int(rng.integers(1, len(palabra) - 1))
    tipo = rng.integers(3)
    if tipo == 0:
        return palabra[:i] + palabra[i + 1:]
    if tipo == 1:
        return palabra[:i] + palabra[i] + palabra[i:]
    return palabra[:i - 1] + palabra[i] + palabra[i - 1] + palabra[i + 1:]


def _ensuciar(texto: str, rng: np.random.Generator) -> str:
    palabras = texto.split()
    salida = []
    for p in palabras:
        if p in ABREVIATURAS and rng.random() < 0.35:
            p = ABREVIATURAS[p]
        elif rng.random() < 0.06:
            p = _errar(p, rng)
        salida.append(p)
    texto = " ".join(salida)
    if rng.random() < 0.25:
        texto += f" lote {int(rng.integers(100, 9999))}"
    if rng.random() < 0.15:
        texto = f"po {int(rng.integers(1000, 99999))} " + texto
    estilo = rng.random()
    if estilo < 0.6:
        return texto.upper()
    if estilo < 0.8:
        return texto.capitalize()
    return texto


def descripcion(producto, rng: np.random.Generator) -> str:
    capitulo, nom_es, nom_en, atr_es, atr_en = producto
    empaques_es, empaques_en = EMPAQUES[TIPO_EMPAQUE[capitulo]]
    if rng.random() < 0.25:                      # una de cada cuatro en inglés
        nombre, atributos, empaques = rng.choice(nom_en), atr_en, empaques_en
    else:
        nombre, atributos, empaques = rng.choice(nom_es), atr_es, empaques_es
    k = int(rng.integers(0, 3))                  # 0, 1 o 2 atributos
    elegidos = list(rng.choice(atributos, size=min(k, len(atributos)), replace=False))
    partes = [nombre] + elegidos + [rng.choice(empaques)]
    sep = ", " if rng.random() < 0.3 else " "
    texto = sep.join(p for p in partes if p)
    return _ensuciar(texto, rng)


def generar(n_por_capitulo: int = N_POR_CAPITULO, semilla: int = SEMILLA) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    filas = []
    for capitulo in CAPITULOS:
        productos = [p for p in PRODUCTOS if p[0] == capitulo]
        for _ in range(n_por_capitulo):
            producto = productos[int(rng.integers(len(productos)))]
            filas.append({"descripcion": descripcion(producto, rng), "capitulo": capitulo})
    datos = pd.DataFrame(filas)
    datos = datos.sample(frac=1, random_state=semilla).reset_index(drop=True)
    datos.insert(0, "id", range(1, len(datos) + 1))
    return datos


def main() -> None:
    DATA.mkdir(exist_ok=True)
    datos = generar()
    datos.to_csv(ARCHIVO_DATOS, index=False)
    print(f"Se generaron {len(datos):,} descripciones en {ARCHIVO_DATOS.relative_to(ARCHIVO_DATOS.parents[1])}")
    print(datos.groupby("capitulo").size().to_string())
    print("\nEjemplos:")
    for _, fila in datos.head(8).iterrows():
        print(f"  [{fila.capitulo}] {fila.descripcion}")


if __name__ == "__main__":
    main()
