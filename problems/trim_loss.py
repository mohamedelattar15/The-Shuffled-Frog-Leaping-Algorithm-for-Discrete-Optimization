"""
Problème de perte de matière (Trim Loss Problem).

Tiré de Harjunkoski et al. (1998) et utilisé dans l'article de Eusuff et al. (2006).

Objectif : minimiser les pertes dans un problème d'agencement avec
8 décisions discrètes (2 binaires, 6 entières).

Variables :
    b1, b2 : binaires (0 ou 1)
    i3..i8 : entières

Optimum : F(x) = 5.30 à (1, 1, 3, 2, 0, 4, 3, 0)
"""

from __future__ import annotations
import numpy as np


LOWER = np.array([0, 0, 0, 0, 0, 0, 0, 0], dtype=int)
UPPER = np.array([1, 1, 15, 15, 5, 5, 5, 5], dtype=int)
OPTIMAL_VALUE = 5.30
OPTIMAL_POSITION = np.array([1, 1, 3, 2, 0, 4, 3, 0], dtype=int)


def evaluate(position: np.ndarray) -> float:
    """Calcule la fonction objectif du problème Trim Loss.

    Minimiser : 0.1*b1 + 0.2*b2 + i3 + i4
    Sous contraintes (avec pénalités).

    Args:
        position: Vecteur de 8 entiers (b1, b2, i3, i4, i5, i6, i7, i8).

    Returns:
        Valeur de la fonction objectif (avec pénalités).
    """
    b1, b2, i3, i4, i5, i6, i7, i8 = position

    # Fonction objectif
    f = 0.1 * b1 + 0.2 * b2 + i3 + i4

    # Contraintes avec pénalités
    penalty = 0.0
    PENALTY_WEIGHT = 100000.0

    # 460*i5 + 570*i7 = 1900
    penalty += abs(460 * i5 + 570 * i7 - 1900)

    # 460*i6 + 570*i8 = 1900
    penalty += abs(460 * i6 + 570 * i8 - 1900)

    # i5 + i7 = 5
    penalty += abs(i5 + i7 - 5)

    # i6 + i8 = 5
    penalty += abs(i6 + i8 - 5)

    # b1 - i3 = 0  → i3 = b1
    penalty += abs(b1 - i3)

    # b2 - i4 = 0  → i4 = b2
    penalty += abs(b2 - i4)

    # i3*i5 + i4*i6 = 8
    penalty += abs(i3 * i5 + i4 * i6 - 8)

    # i3*i7 + i4*i8 = 7
    penalty += abs(i3 * i7 + i4 * i8 - 7)

    return float(f + PENALTY_WEIGHT * penalty)
