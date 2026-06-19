"""
Tests unitaires pour le module Shuffle.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sfla.shuffle import shuffle_memeplexes, shuffle_and_update
from sfla.frog import Frog


def test_shuffle_memeplexes():
    """Vérifie la fusion des memeplexes."""
    memeplexes = [
        [Frog(np.array([0]), 0.0), Frog(np.array([3]), 3.0)],
        [Frog(np.array([1]), 1.0), Frog(np.array([4]), 4.0)],
        [Frog(np.array([2]), 2.0), Frog(np.array([5]), 5.0)],
    ]

    population = shuffle_memeplexes(memeplexes)
    assert len(population) == 6
    assert population[0].fitness == 0.0
    assert population[5].fitness == 5.0


def test_shuffle_and_update():
    """Vérifie le brassage complet avec mise à jour."""
    memeplexes = [
        [Frog(np.array([0]), 0.0), Frog(np.array([3]), 3.0)],
        [Frog(np.array([1]), 1.0), Frog(np.array([4]), 4.0)],
    ]
    current_best = Frog(np.array([10]), 10.0)

    sorted_pop, best = shuffle_and_update(memeplexes, current_best)

    assert len(sorted_pop) == 4
    assert best.fitness == 0.0  # Meilleure trouvée
    assert np.array_equal(best.position, [0])
    # La population doit être triée
    for i in range(len(sorted_pop) - 1):
        assert sorted_pop[i].fitness <= sorted_pop[i + 1].fitness
