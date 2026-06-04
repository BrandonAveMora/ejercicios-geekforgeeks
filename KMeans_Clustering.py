"""
Problema: Agrupamiento con K-Means (Aprendizaje No Supervisado)

Plataforma: GeeksforGeeks
Tema: Aprendizaje No Supervisado - Clustering

Enunciado:
    Implementa el algoritmo K-Means para agrupar datos sintéticos
    en 4 clusters. Visualiza los grupos resultantes junto con
    los centroides calculados por el algoritmo.

Dataset: sklearn.datasets.make_blobs (300 muestras, 4 centros)
Metricas: Inercia (suma de distancias al cuadrado)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

print("=== K-Means Clustering ===")

# 1. Generar datos sintéticos
X, y_true = make_blobs(
    n_samples=300, centers=4,
    cluster_std=0.60, random_state=42
)

print(f"Datos generados: {X.shape}")

# 2. Aplicar K-Means
kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
y_pred = kmeans.fit_predict(X)

# 3. Métricas
inercia = kmeans.inertia_
silhouette = silhouette_score(X, y_pred)
print(f"Inercia: {inercia:.2f}")
print(f"Coeficiente de Silhouette: {silhouette:.4f}")

# 4. Visualización
plt.figure(figsize=(10, 6))
colores = ['blue', 'green', 'orange', 'purple']

for i in range(4):
    mask = y_pred == i
    plt.scatter(X[mask, 0], X[mask, 1], c=colores[i],
                label=f'Cluster {i+1}', alpha=0.6, edgecolors='w')

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            c='red', marker='X', s=200, linewidths=3,
            label='Centroides')

plt.title('K-Means: Agrupamiento en 4 Clusters')
plt.xlabel('Característica 1')
plt.ylabel('Característica 2')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
