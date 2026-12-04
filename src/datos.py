"""Carga del dataset, preprocesamiento y segmentación de la cabeza."""
import glob
import os

import cv2
import numpy as np
import pandas as pd

# Carpeta del dataset -> nombre corto de la clase (variable objetivo)
CLASES = {
    "Afro-ecuadorians": "Afroecuatoriano",
    "European descendants": "Desc. europeo",
    "Indigenous": "Indígena",
    "Mestizos": "Mestizo",
}
NOMBRES = list(CLASES.values())
ANCHO, ALTO = 128, 256  # relación 2 a 1, como pide HOG en las diapositivas


def listar_imagenes(raiz):
    """Devuelve una tabla con la ruta, la clase y la etiqueta numérica de cada foto."""
    filas = []
    for etiqueta, (carpeta, nombre) in enumerate(CLASES.items()):
        for ruta in sorted(glob.glob(os.path.join(raiz, carpeta, "*.[jJ][pP][gG]"))):
            filas.append((ruta, nombre, etiqueta))
    return pd.DataFrame(filas, columns=["ruta", "clase", "y"])


def leer(ruta):
    """Lee la foto a la mitad de resolución (suficiente y mucho más rápido)."""
    return cv2.imread(ruta, cv2.IMREAD_REDUCED_COLOR_2)


def segmentar_cabeza(bgr):
    """Separa la cabeza (oscura) del fondo y la bata (claros).

    1. Filtro de mediana: elimina ruido sin borrar los bordes.
    2. Umbral de Otsu invertido: lo oscuro queda en blanco (255).
    3. Apertura y cierre: quitan puntos sueltos y rellenan huecos.
    4. Etiquetado de componentes: se conserva la región más grande, sin huecos.
    """
    gris = cv2.cvtColor(cv2.medianBlur(bgr, 5), cv2.COLOR_BGR2GRAY)
    _, binaria = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, k)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, k)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(binaria)
    if n < 2:  # no se encontró ninguna región: se usa toda la imagen
        return np.full_like(gris, 255)
    mayor = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    cabeza = np.where(etiquetas == mayor, 255, 0).astype(np.uint8)
    # La piel con mucho brillo queda como hueco: se rellena el contorno exterior
    contornos, _ = cv2.findContours(cabeza, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(cabeza), contornos, -1, 255, cv2.FILLED)


def caja_cabeza(mascara):
    """Caja que encierra la cabeza: (x0, y0, x1, y1). El alto es 1.5 veces el ancho."""
    alto, ancho = mascara.shape
    filas = np.flatnonzero(mascara.any(axis=1))
    y0 = filas[0]
    # El ancho se mide solo en la parte superior, para no incluir ropa oscura
    zona = mascara[y0:y0 + int(0.45 * alto)]
    columnas = np.flatnonzero((zona > 0).sum(axis=0) > 0.1 * zona.shape[0])
    x0, x1 = columnas[0], columnas[-1] + 1
    y1 = min(alto, y0 + int(1.5 * (x1 - x0)))
    return x0, y0, x1, y1


def preprocesar(ruta):
    """Devuelve el recorte en color, el gris ecualizado y la máscara, todos de 256x128."""
    bgr = leer(ruta)
    mascara = segmentar_cabeza(bgr)
    x0, y0, x1, y1 = caja_cabeza(mascara)
    tam = (ANCHO, ALTO)
    color = cv2.resize(cv2.medianBlur(bgr, 3)[y0:y1, x0:x1], tam, interpolation=cv2.INTER_AREA)
    # Ecualización del histograma: mejora el contraste de la imagen en gris
    gris = cv2.equalizeHist(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
    recorte_mascara = cv2.resize(mascara[y0:y1, x0:x1], tam, interpolation=cv2.INTER_NEAREST)
    return color, gris, recorte_mascara


def preprocesar_todo(tabla, cache=None):
    """Preprocesa todas las fotos en paralelo y guarda el resultado para no repetirlo."""
    from concurrent.futures import ThreadPoolExecutor
    if cache and os.path.exists(cache):
        d = np.load(cache)
        if len(d["gris"]) == len(tabla):
            return d["color"], d["gris"], d["mascara"]
    with ThreadPoolExecutor(8) as ex:
        color, gris, mascara = map(np.array, zip(*ex.map(preprocesar, tabla.ruta)))
    if cache:
        np.savez(cache, color=color, gris=gris, mascara=mascara)
    return color, gris, mascara
