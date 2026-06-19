"""
Brassage global (shuffling) — Étape 5 du SFLA.

Fusionne tous les memeplexes en une seule population, re-tri global,
et mise à jour de la meilleure solution globale.
"""

from __future__ import annotations

from sfla.frog import Frog
from sfla.population import sort_population, get_best_global


def shuffle_memeplexes(memeplexes: list[list[Frog]]) -> list[Frog]:
    """Fusionne tous les memeplexes en une population unique (Étape 5).

    Args:
        memeplexes: Liste des m memeplexes.

    Returns:
        Population unique non triée.
    """
    population: list[Frog] = []
    for memeplex in memeplexes:
        population.extend(memeplex)
    return population


def shuffle_and_update(
    memeplexes: list[list[Frog]],
    current_best_global: Frog,
) -> tuple[list[Frog], Frog]:
    """Brassage complet : fusion, tri, mise à jour de la meilleure globale.

    Args:
        memeplexes: Liste des m memeplexes.
        current_best_global: Meilleure solution globale actuelle.

    Returns:
        Tuple (population_triée, meilleure_globale_mise_à_jour).
    """
    # Fusionner
    population = shuffle_memeplexes(memeplexes)

    # Trier
    sorted_population = sort_population(population)

    # Mettre à jour la meilleure globale
    best = get_best_global(sorted_population)
    if best.fitness < current_best_global.fitness:
        best_global = best.copy()
    else:
        best_global = current_best_global

    return sorted_population, best_global
