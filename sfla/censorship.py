"""
Mécanisme de censure pour le SFLA.

La censure remplace une grenouille par une nouvelle solution aléatoire
lorsque les sauts locaux (stratégies 1 et 2) échouent à l'améliorer.
Cela évite que l'algorithme reste bloqué dans un optimum local.
"""

from __future__ import annotations
import numpy as np
from typing import Callable

from sfla.frog import Frog
from sfla.utils import generate_random_solution


def censor(
    frog: Frog,
    lower: np.ndarray,
    upper: np.ndarray,
    evaluate: Callable[[np.ndarray], float],
    frontier_boost: bool = False,
    frontier_threshold: float = 0.15,
    px: Frog | None = None,
) -> Frog:
    """Remplace une grenouille par une solution aléatoire (censure).

    Stratégie 3 de l'article : quand les deux premières stratégies
    (saut vers PB, puis vers PX) échouent, on génère une nouvelle
    solution aléatoire pour remplacer la grenouille.

    Args:
        frog: Grenouille à censurer (généralement PW).
        lower: Bornes inférieures.
        upper: Bornes supérieures.
        evaluate: Fonction d'évaluation de la fitness.
        frontier_boost: Activer le Frontier Boost.
        frontier_threshold: Seuil de détection frontière.
        px: Meilleure solution globale (nécessaire pour frontier_boost).

    Returns:
        Nouvelle grenouille avec position aléatoire.
    """
    if frontier_boost and px is not None:
        from sfla.local_search import _generate_random_with_boost
        new_pos = _generate_random_with_boost(lower, upper, px, frontier_boost, frontier_threshold)
    else:
        new_pos = generate_random_solution(lower, upper)

    new_fitness = evaluate(new_pos)
    return Frog(new_pos, new_fitness)
