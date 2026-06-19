"""
Problème du voyageur de commerce (TSP) — version 6 villes.

Tiré de l'article de Eusuff et al. (2006), Annexe A.2.4.

Objectif : trouver le chemin le plus court passant par 6 villes.

Codage : chaque variable xi représente la ville de destination
depuis la ville i. Par exemple, x = (5, 2, 4, 6, 3, 1) signifie :
    Ville 1 → Ville 5 → Ville 2 → Ville 4 → Ville 6 → Ville 3 → Ville 1

Optimum : distance = 124, chemin (1→6→3→5→2→4→1) soit x = (6, 3, 5, 2, 4, 1)
"""

from __future__ import annotations
import numpy as np


# Matrice des distances (6×6)
# Index 0 = Ville 1, ..., Index 5 = Ville 6
DISTANCES = np.array([
    [0,  44, 35, 18, 28, 23],
    [44, 0,  38, 28, 27, 42],
    [35, 38, 0,  26, 14, 14],
    [18, 28, 26, 0,  14, 20],
    [28, 27, 14, 14, 0,  15],
    [23, 42, 14, 20, 15, 0],
], dtype=int)

# Variables : x_i = ville de destination depuis la ville i
# Chaque variable est un entier de 1 à 6 (mais on code en 0-5 en interne)
LOWER = np.array([1, 1, 1, 1, 1, 1], dtype=int)
UPPER = np.array([6, 6, 6, 6, 6, 6], dtype=int)
OPTIMAL_VALUE = 124.0
# Chemin optimal: 1→6→3→5→2→4→1
# Avec le nouvel encodage (séquence après ville 1): [6, 3, 5, 2, 4, 1]
# Distance: 23 + 14 + 14 + 27 + 28 + 18 = 124 ✓
OPTIMAL_POSITION = np.array([6, 3, 5, 2, 4, 1], dtype=int)


def evaluate(position: np.ndarray) -> float:
    """Calcule la distance totale du chemin TSP.

    La position représente la séquence des villes dans l'ordre de visite.
    position[0] = première ville visitée après la ville 1,
    donc le chemin complet est : 1 → position[0] → position[1] → ... → position[4] → position[5] → 1

    Args:
        position: Vecteur de 6 entiers, permutation de 1..6.

    Returns:
        Distance totale du parcours.
    """
    sorted_pos = np.sort(position)
    expected = np.arange(1, 7)
    if not np.array_equal(sorted_pos, expected):
        return 1e6

    # Chemin: 1 -> pos[0] -> pos[1] -> ... -> pos[5] -> 1
    total = DISTANCES[0, position[0] - 1]  # 1 -> pos[0]
    for i in range(5):
        total += DISTANCES[position[i] - 1, position[i + 1] - 1]
    total += DISTANCES[position[5] - 1, 0]  # pos[5] -> 1

    return float(total)
