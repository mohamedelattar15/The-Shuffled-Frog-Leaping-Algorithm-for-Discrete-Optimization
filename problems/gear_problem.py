"""
Problème d'engrenage (Gear Train Problem).

Tiré de Deb & Goyal (1997) et utilisé dans l'article de Eusuff et al. (2006).

Objectif : trouver le nombre de dents de 4 engrenages (x1, x2, x3, x4)
pour minimiser l'erreur entre le rapport de transmission obtenu et
le rapport souhaité de 1/6.931.

Variables : 4 entières dans [12, 60]
Optimum : f = 1e-12 à (19, 16, 49, 43)
"""

from __future__ import annotations
import numpy as np


LOWER = np.array([12, 12, 12, 12], dtype=int)
UPPER = np.array([60, 60, 60, 60], dtype=int)
# PDF Annexe A.2.1 p.152 : "The optimal solution is F(x) = 10^-12 at x1=19, x2=16, x3=49, x4=43"
# La formule carrée (différence)^2 est nécessaire pour atteindre ~10^-12
OPTIMAL_VALUE = 2.7e-12
OPTIMAL_POSITION = np.array([19, 16, 49, 43], dtype=int)


def evaluate(position: np.ndarray) -> float:
    """Calcule l'erreur carrée du rapport d'engrenage.

    F(x) = (1/6.931 - (x1*x2)/(x3*x4))^2

    Formule carrée conformément au PDF (Annexe A.2.1, p.152) :
    l'optimum indiqué est F(x) = 10^-12, seulement atteignable avec la forme
    quadratique (la valeur absolue ne peut donner que ~2.7e-8 pour cette solution).

    Args:
        position: Vecteur de 4 entiers (x1, x2, x3, x4).

    Returns:
        Erreur quadratique du rapport de transmission.
    """
    x1, x2, x3, x4 = position
    ratio = (x1 * x2) / (x3 * x4)
    return float((1.0 / 6.931 - ratio) ** 2)
