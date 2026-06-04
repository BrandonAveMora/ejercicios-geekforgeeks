"""
Problema: Q-Learning - Agente en una Línea de Estados

Plataforma: GeeksforGeeks
Tema: Aprendizaje por Refuerzo

Enunciado:
    Implementa un agente de Q-Learning que aprende a moverse
    en una línea de 6 estados (0 a 5). El agente recibe recompensa
    +1 al llegar al estado 5 moviéndose a la derecha.
    Usa la Ecuación de Bellman para actualizar la Tabla Q.

Estados: 0, 1, 2, 3, 4, 5
Acciones: 0 (Izquierda), 1 (Derecha)
Recompensa: +1 si (estado=5 y acción=Derecha), 0 en otro caso
"""

import numpy as np
import random

print("=== Q-Learning en Línea de Estados ===")

# Parámetros del entorno
n_estados = 6
n_acciones = 2
accion_nombre = ['Izquierda', 'Derecha']

# Tabla Q inicializada en ceros
Q = np.zeros((n_estados, n_acciones))

# Hiperparámetros
alpha = 0.1      # Tasa de aprendizaje
gamma = 0.9      # Factor de descuento
epsilon = 0.1    # Exploración vs Explotación
episodios = 200

print(f"Estados: {n_estados}, Acciones: {n_acciones}")
print(f"Episodios de entrenamiento: {episodios}\n")

# Entrenamiento
for ep in range(episodios):
    estado = 0
    total_recompensa = 0

    while estado != n_estados - 1:
        # Política epsilon-greedy
        if random.random() < epsilon:
            accion = random.randint(0, n_acciones - 1)  # Exploración
        else:
            accion = np.argmax(Q[estado, :])  # Explotación

        # Ejecutar acción
        if accion == 1:  # Derecha
            estado_sig = min(n_estados - 1, estado + 1)
        else:  # Izquierda
            estado_sig = max(0, estado - 1)

        # Calcular recompensa
        recompensa = 1 if (estado_sig == n_estados - 1 and accion == 1) else 0

        # Ecuación de Bellman
        mejor_q_sig = np.max(Q[estado_sig, :])
        Q[estado, accion] += alpha * (
            recompensa + gamma * mejor_q_sig - Q[estado, accion]
        )

        total_recompensa += recompensa
        estado = estado_sig

    if (ep + 1) % 50 == 0:
        print(f"Episodio {ep + 1:3d} | Recompensa total: {total_recompensa}")

# Tabla Q final
print("\nTabla Q aprendida:")
print(f"{'Estado':<8} {'Izquierda':<12} {'Derecha':<12} {'Mejor Acción':<15}")
print("-" * 50)
for e in range(n_estados):
    mejor = accion_nombre[np.argmax(Q[e])]
    print(f"{e:<8} {Q[e][0]:<12.4f} {Q[e][1]:<12.4f} {mejor:<15}")

# Política óptima aprendida
print("\nPolítica óptima:")
for e in range(n_estados - 1):
    acc = np.argmax(Q[e])
    print(f"  Estado {e} -> {accion_nombre[acc]}")
print(f"  Estado {n_estados - 1} -> TERMINAL")
