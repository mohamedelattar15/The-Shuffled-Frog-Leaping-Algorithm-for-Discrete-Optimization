"""
Tests unitaires pour le module Memeplex.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sfla.memeplex import partition_memeplexes, sort_memeplex
from sfla.frog import Frog


def _make_sorted_population(n: int) -> list[Frog]:
    """Crée une population triée factice."""
    frogs = []
    for i in range(n):
        frogs.append(Frog(np.array([i]), float(i)))
    return frogs


def test_partition_memeplexes():
    """Vérifie le partitionnement cyclique."""
    pop = _make_sorted_population(12)
    memeplexes = partition_memeplexes(pop, 4)

    assert len(memeplexes) == 4
    assert all(len(m) == 3 for m in memeplexes)

    # Vérifier la distribution cyclique
    # Memeplex 0 : indices 0, 4, 8
    assert memeplexes[0][0].fitness == 0.0
    assert memeplexes[0][1].fitness == 4.0
    assert memeplexes[0][2].fitness == 8.0

    # Memeplex 1 : indices 1, 5, 9
    assert memeplexes[1][0].fitness == 1.0
    assert memeplexes[1][1].fitness == 5.0
    assert memeplexes[1][2].fitness == 9.0


def test_sort_memeplex():
    """Vérifie le tri d'un memeplex."""
    memeplex = [
        Frog(np.array([3]), 3.0),
        Frog(np.array([1]), 1.0),
        Frog(np.array([2]), 2.0),
    ]
    sorted_m = sort_memeplex(memeplex)
    assert sorted_m[0].fitness == 1.0
    assert sorted_m[1].fitness == 2.0
    assert sorted_m[2].fitness == 3.0
