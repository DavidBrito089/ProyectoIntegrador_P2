"""Red neuronal convolucional: la misma estructura vista en clase, con dos bloques."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import numpy as np
import tensorflow as tf
from keras import Input, Sequential, utils
from keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D


def preparar(color):
    """Reduce las imágenes a 96x48 en RGB y las lleva al rango 0-1."""
    x = np.array([cv2.cvtColor(cv2.resize(c, (48, 96), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB) for c in color])
    return x.astype("float32") / 255


def crear_cnn(forma, semilla=42):
    """Convolución + ReLU -> Pooling (x2) -> Flatten -> Densa -> Dropout -> Softmax."""
    utils.set_random_seed(semilla)
    tf.config.experimental.enable_op_determinism()  # mismos resultados en cada ejecución
    red = Sequential([
        Input(forma),
        Conv2D(28, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(56, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.2),
        Dense(4, activation="softmax"),
    ])
    red.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return red


def pesos_clase(y):
    """Peso de cada clase, inverso a su cantidad de fotos."""
    n = np.bincount(y)
    return {i: len(y) / (len(n) * c) for i, c in enumerate(n)}
