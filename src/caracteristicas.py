"""Los tres métodos de extracción de características: Momentos de Hu, HOG y ORB."""
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans


# ------------------------------------------------------------------ 1. Momentos de Hu
def momentos_hu(gris, mascara):
    """14 valores: 7 momentos de Hu de la silueta y 7 de la intensidad de la cabeza.

    Son números muy pequeños y de escalas distintas, por eso se aplica un logaritmo
    que conserva el signo.
    """
    intensidad = cv2.bitwise_and(gris, mascara)
    h = np.concatenate([
        cv2.HuMoments(cv2.moments(mascara, binaryImage=True)).ravel(),
        cv2.HuMoments(cv2.moments(intensidad)).ravel(),
    ])
    return -np.sign(h) * np.log10(np.abs(h) + 1e-30)


# ------------------------------------------------------------------ 2. HOG
def descriptor_hog(gris, ver=False):
    """HOG con los parámetros de clase: 9 orientaciones y bloques de 2x2 celdas.

    Con celdas de 16x16 en una imagen de 256x128 salen 15 x 7 bloques de 36 valores = 3780.
    """
    return hog(gris, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
               block_norm="L2-Hys", visualize=ver)


# ------------------------------------------------------------------ 3. ORB
def descriptores_orb(gris, n=300):
    """Descriptores ORB: una fila de 32 bytes (256 bits) por cada punto clave."""
    orb = cv2.ORB_create(nfeatures=n, edgeThreshold=15, patchSize=31, fastThreshold=10)
    puntos, desc = orb.detectAndCompute(gris, None)
    if desc is None:
        desc = np.zeros((1, 32), np.uint8)
    return puntos, desc


class BolsaDePalabras(BaseEstimator, TransformerMixin):
    """Convierte los descriptores ORB (cantidad variable) en un vector de tamaño fijo.

    fit:       K-Means agrupa los descriptores de ENTRENAMIENTO en k "palabras visuales".
    transform: para cada imagen, cuenta qué proporción de sus puntos cae en cada palabra.
    """

    def __init__(self, k=100, semilla=42):
        self.k = k
        self.semilla = semilla

    @staticmethod
    def _bits(desc):
        # 32 bytes -> 256 valores 0/1; así la distancia entre filas cuenta bits distintos
        return np.unpackbits(desc, axis=1).astype(np.float32)

    def fit(self, X, y=None):
        muestra = np.vstack(list(X))
        rng = np.random.default_rng(self.semilla)
        if len(muestra) > 15000:  # una muestra basta para hallar los centros
            muestra = muestra[rng.choice(len(muestra), 15000, replace=False)]
        self.kmeans_ = KMeans(self.k, n_init=1, random_state=self.semilla).fit(self._bits(muestra))
        return self

    def transform(self, X):
        salida = np.zeros((len(X), self.k), np.float32)
        for i, desc in enumerate(X):
            palabras = self.kmeans_.predict(self._bits(desc))
            salida[i] = np.bincount(palabras, minlength=self.k) / len(palabras)
        return salida


def a_objetos(lista):
    """Guarda una lista de matrices de distinto tamaño en un arreglo de objetos."""
    arr = np.empty(len(lista), dtype=object)
    for i, d in enumerate(lista):
        arr[i] = d
    return arr
