"""
Problema: Análisis Exploratorio de Datos (EDA) - Titanic

Plataforma: GeeksforGeeks
Tema: Exploratory Data Analysis

Enunciado:
    Realiza un análisis exploratorio del dataset Titanic para
    identificar patrones de supervivencia. El EDA incluye:
    1. Inspección básica (head, info, describe)
    2. Limpieza de datos (valores nulos)
    3. Análisis univariable y bivariable
    4. Visualización con matriz de correlación

Dataset: seaborn.load_dataset('titanic')
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

print("=== EDA - Titanic Dataset ===")

# 1. Cargar datos
df = sns.load_dataset('titanic')

# 2. Inspección inicial
print("\n[1] Vista preliminar:")
print(df.head())

print(f"\nDimensiones: {df.shape}")
print(f"\nTipos de datos:")
print(df.dtypes)

# 3. Estadísticas descriptivas
print("\n[2] Estadísticas descriptivas:")
print(df.describe(include='all'))

# 4. Valores nulos (antes de limpiar)
print("\n[3] Valores nulos por columna:")
print(df.isnull().sum())

# 5. Limpieza
# Edad: rellenar con la mediana
df['age'] = df['age'].fillna(df['age'].median())
# Embarcado: rellenar con la moda
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
# Eliminar columna 'deck' por tener demasiados nulos
df = df.drop(columns=['deck'])

print(f"\nValores nulos después de limpieza: {df.isnull().sum().sum()}")

# 6. Análisis de correlación (solo numéricas)
print("\n[4] Matriz de correlación:")
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
print(corr['survived'].sort_values(ascending=False))

# 7. Gráfico
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlación de Variables - Titanic')
plt.tight_layout()
plt.show()
