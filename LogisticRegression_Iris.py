"""
Problema: Clasificación de Flores Iris con Regresión Logística

Plataforma: GeeksforGeeks
Tema: Aprendizaje Supervisado - Clasificación

Enunciado:
    Implementa un modelo de Regresión Logística para clasificar
    flores del dataset Iris en dos especies (Setosa vs No-Setosa).
    El objetivo es predecir la especie basándose en el largo y
    ancho del sépalo y pétalo.

Dataset: sklearn.datasets.load_iris
Metricas: Exactitud (Accuracy), Reporte de Clasificación
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Cargar el dataset Iris
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = (iris.target == 0).astype(int)

print("=== Regresión Logística - Iris Dataset ===")
print(f"Dimensiones: {X.shape}")
print(f"Clases: {np.unique(y)} (1=Setosa, 0=Otras)")

# 2. Dividir en entrenamiento (70%) y prueba (30%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Entrenar el modelo
modelo = LogisticRegression(max_iter=200)
modelo.fit(X_train, y_train)

# 4. Predecir y evaluar
y_pred = modelo.predict(X_test)

print(f"\nPrecisión: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred, target_names=["Otras", "Setosa"]))
print("\nMatriz de Confusión:")
print(confusion_matrix(y_test, y_pred))
print("\nCoeficientes del modelo:")
for nombre, coef in zip(iris.feature_names, modelo.coef_[0]):
    print(f"  {nombre}: {coef:.4f}")
