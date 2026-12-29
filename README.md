# Evaluación del rendimiento de algoritmos de clasificación de imágenes

Proyecto integrador del segundo parcial: **Visión por Computador** (Paulina Morillo) y **Aprendizaje Automático** (Diego Vallejo-Huanga). Universidad Politécnica Salesiana.

**Integrantes:** Karla Méndez, Mario Salazar, Alejandro Coronel, Santiago Brito

Clasificamos 430 fotos de rostros en cuatro grupos étnicos con tres métodos de extracción de características (Momentos de Hu, HOG y ORB), dos clasificadores (SVM y Random Forest), una CNN y clustering con K-Means.

**Problema:** con pocas fotos y clases desbalanceadas no es evidente qué método de clasificación conviene.
**A quién beneficia:** a estudiantes e investigadores que trabajan con pocas imágenes y sin GPU.
**Qué aporta:** compara siete modelos con las mismas fotos y la misma división, y mide el acierto por clase y el costo, no solo el accuracy.

| Modelo | Accuracy | F1 macro (prueba) | F1 macro (K-Fold) | AUC |
|---|---|---|---|---|
| Siempre «Mestizo» (referencia) | 0,651 | 0,197 | | 0,500 |
| HOG + SVM | **0,736** | **0,567** | 0,384 ± 0,065 | 0,733 |
| CNN | 0,488 | 0,453 | **0,460 ± 0,028** | **0,800** |

Los demás modelos están en `results/tables/resultados.csv`.

## Estructura
```
src/datos.py             carga, preprocesamiento y segmentación
src/caracteristicas.py   Momentos de Hu, HOG y ORB
src/modelos.py           SVM, Random Forest, métricas y evaluación del clustering
src/cnn.py               red neuronal convolucional
notebooks/               proceso completo ejecutado (.ipynb y .html)
data/dataset_*.csv       un conjunto de datos por cada técnica
results/                 figuras y tablas
informe/                 informe en LaTeX y PDF
presentacion/            diapositivas
```

## Cómo reproducir
1. Descargar los `.rar` de https://doi.org/10.6084/m9.figshare.8266730 y extraerlos en `data/raw/`.
2. Ejecutar (unos 3 minutos, sin GPU, con Python 3.10):
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/Proyecto_Integrador_P2.ipynb
```

Dataset: Avilés, Toapanta, Morillo y Vallejo-Huanga (2019), licencia CC BY 4.0.
