"""
Génération et gestion de la population de grenouilles.

Implémente les étapes 1 et 2 du SFLA :
- Étape 1 : Génération de la population initiale aléatoire
- Étape 2 : Évaluation et tri par performance
"""

from __future__ import annotations
import numpy as np
from typing import Callable

from sfla.frog import Frog
from sfla.utils import generate_random_solution


def create_initial_population(
    population_size: int,
    dimension: int,
    lower: np.ndarray,
    upper: np.ndarray,
    evaluate: Callable[[np.ndarray], float],
) -> list[Frog]:
    """Crée la population initiale de grenouilles (Étape 1).

    Chaque grenouille est générée aléatoirement dans l'espace faisable,
    puis évaluée.

    Args:
        population_size: Nombre total de grenouilles P = m * n.
        dimension: Nombre de variables du problème.
        lower: Bornes inférieures (vecteur de dimension D).
        upper: Bornes supérieures (vecteur de dimension D).
        evaluate: Fonction d'évaluation de la fitness.

    Returns:
        Liste de grenouilles non triée.
    """
    population: list[Frog] = []
    for _ in range(population_size):
        pos = generate_random_solution(lower, upper)
        fitness = evaluate(pos)
        population.append(Frog(pos, fitness))
    return population


def sort_population(population: list[Frog]) -> list[Frog]:
    """Trie la population par fitness croissante (Étape 2).

    La meilleure grenouille (fitness minimale) est en première position.

    Args:
        population: Liste de grenouilles à trier.

    Returns:
        Nouvelle liste triée par fitness croissante.
    """
    return sorted(population)


def get_best_global(population: list[Frog]) -> Frog:
    """Retourne la meilleure grenouille globale (fitness minimale).

    Args:
        population: Liste triée ou non de grenouilles.

    Returns:
        La grenouille avec la meilleure fitness.
    """
    return min(population, key=lambda f: f.fitness)
