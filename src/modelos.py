"""Clasificadores, métricas y evaluación del clustering."""
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, adjusted_mutual_info_score, adjusted_rand_score,
                             f1_score, normalized_mutual_info_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

SEMILLA = 42


def crear_svm():
    """SVM con variables estandarizadas. class_weight='balanced' da más peso a las clases pequeñas."""
    modelo = make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=SEMILLA))
    rejilla = [{"svc__kernel": ["linear"], "svc__C": [0.001, 0.01, 0.1, 1]},
               {"svc__kernel": ["rbf"], "svc__C": [1, 10], "svc__gamma": ["scale"]}]
    return modelo, rejilla


def crear_rf():
    """Random Forest: 300 árboles que votan."""
    modelo = make_pipeline(StandardScaler(), RandomForestClassifier(
        300, class_weight="balanced", random_state=SEMILLA))
    rejilla = {"randomforestclassifier__min_samples_leaf": [1, 3, 5, 10]}
    return modelo, rejilla


def entrenar(crear, X, y):
    """Elige los parámetros con validación cruzada K-Fold (K=5) SOLO en entrenamiento."""
    modelo, rejilla = crear()
    kfold = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    busqueda = GridSearchCV(modelo, rejilla, scoring="f1_macro", cv=kfold, n_jobs=6)
    busqueda.fit(X, y)
    i = busqueda.best_index_
    busqueda.best_estimator_.set_params(memory=None)  # sin caché, para que el tiempo sea real
    t = time.perf_counter()
    final = busqueda.best_estimator_.fit(X, y)  # se reentrena solo para medir el tiempo
    seg = time.perf_counter() - t
    params = {k.split("__")[1]: v for k, v in busqueda.best_params_.items()}
    return final, params, busqueda.best_score_, busqueda.cv_results_["std_test_score"][i], seg


def puntajes(modelo, X):
    """Puntaje por clase, necesario para la curva ROC."""
    if hasattr(modelo, "decision_function"):
        return modelo.decision_function(X)
    return modelo.predict_proba(X)


def metricas(y, pred, punt):
    """Métricas de clase. 'macro' = promedio simple de las clases: todas pesan igual."""
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="macro", zero_division=0),
        "Recall": recall_score(y, pred, average="macro", zero_division=0),
        "F1": f1_score(y, pred, average="macro", zero_division=0),
        "AUC": roc_auc_score(label_binarize(y, classes=range(4)), punt, average="macro"),
    }


def indice_dunn(X, grupos):
    """Menor distancia entre grupos dividida para el mayor diámetro de un grupo."""
    d = pairwise_distances(X)
    ids = np.unique(grupos)
    diametro = max(d[np.ix_(grupos == a, grupos == a)].max() for a in ids)
    separacion = min(d[np.ix_(grupos == a, grupos == b)].min() for a in ids for b in ids if a < b)
    return separacion / diametro


def evaluar_clustering(X, grupos, y):
    """Validación interna (Silueta, Dunn) y externa (ARI, AMI, NMI)."""
    return {
        "Silueta": silhouette_score(X, grupos), "Dunn": indice_dunn(X, grupos),
        "ARI": adjusted_rand_score(y, grupos), "AMI": adjusted_mutual_info_score(y, grupos),
        "NMI": normalized_mutual_info_score(y, grupos),
    }
