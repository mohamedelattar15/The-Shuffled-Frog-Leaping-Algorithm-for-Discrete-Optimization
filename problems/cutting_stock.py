"""
Problème de découpe de planches (Cutting Stock Problem).

Tiré de Speilberg et al. (2000) et utilisé dans l'article de Eusuff et al. (2006).

Objectif : minimiser le nombre de planches de 10 pieds à découper pour
satisfaire une commande de 50 planches de 3 pieds, 65 de 4 pieds et 40 de 5 pieds.

6 patterns de découpe possibles :
    Pattern 1 : 3×3p → 1 pied de perte
    Pattern 2 : 2×3p + 1×4p → 0 perte
    Pattern 3 : 1×3p + 1×5p → 2 pieds de perte
    Pattern 4 : 1×4p + 1×5p → 1 pied de perte
    Pattern 5 : 2×4p → 2 pieds de perte
    Pattern 6 : 2×5p → 0 perte

Variables : 6 entières (y1..y6) = nombre de planches découpées selon chaque pattern
Optimum : 65 planches au total, solution (0, 25, 0, 34, 3, 3)
"""

from __future__ import annotations
import numpy as np


# Bornes réduites basées sur la structure du problème
# y1, y3 sont rarement utiles (patterns inefficaces)
# y2 doit être >= 25 pour satisfaire la contrainte 3ft
# L'optimum est (0, 25, 0, 34, 3, 3)
LOWER = np.array([0, 0, 0, 0, 0, 0], dtype=int)
UPPER = np.array([10, 50, 10, 50, 20, 20], dtype=int)
OPTIMAL_VALUE = 65.0
OPTIMAL_POSITION = np.array([0, 25, 0, 34, 3, 3], dtype=int)


def evaluate(position: np.ndarray) -> float:
    """Calcule le nombre total de planches utilisées.

    Pénalité modérée pour traverser l'espace infeasible.

    Args:
        position: Vecteur de 6 entiers (y1..y6).

    Returns:
        Fitness = total_planches + 20 * deficit.
    """
    y1, y2, y3, y4, y5, y6 = position

    prod_3ft = 3 * y1 + 2 * y2 + y3
    prod_4ft = y2 + y4 + 2 * y5
    prod_5ft = y3 + y4 + 2 * y6

    total = y1 + y2 + y3 + y4 + y5 + y6

    deficit = 0
    if prod_3ft < 50:
        deficit += 50 - prod_3ft
    if prod_4ft < 65:
        deficit += 65 - prod_4ft
    if prod_5ft < 40:
        deficit += 40 - prod_5ft

    return float(total + 20.0 * deficit)
