"""
Tests unitaires pour le module Population.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sfla.population import create_initial_population, sort_population, get_best_global
from sfla.frog import Frog


def dummy_evaluate(pos: np.ndarray) -> float:
    """Fonction d'évaluation factice : somme des carrés."""
    return float(np.sum(pos ** 2))


def test_create_initial_population():
    """Vérifie la création de la population initiale."""
    lower = np.array([0, 0])
    upper = np.array([10, 10])
    pop = create_initial_population(20, 2, lower, upper, dummy_evaluate)

    assert len(pop) == 20
    for frog in pop:
        assert len(frog.position) == 2
        assert np.all(frog.position >= lower)
        assert np.all(frog.position <= upper)
        assert frog.fitness >= 0


def test_sort_population():
    """Vérifie le tri de la population par fitness."""
    frogs = [
        Frog(np.array([3, 3]), 18.0),
        Frog(np.array([1, 1]), 2.0),
        Frog(np.array([2, 2]), 8.0),
    ]
    sorted_frogs = sort_population(frogs)
    assert sorted_frogs[0].fitness == 2.0
    assert sorted_frogs[1].fitness == 8.0
    assert sorted_frogs[2].fitness == 18.0


def test_get_best_global():
    """Vérifie l'identification de la meilleure grenouille."""
    frogs = [
        Frog(np.array([3, 3]), 18.0),
        Frog(np.array([1, 1]), 2.0),
        Frog(np.array([2, 2]), 8.0),
    ]
    best = get_best_global(frogs)
    assert best.fitness == 2.0
    assert np.array_equal(best.position, [1, 1])
