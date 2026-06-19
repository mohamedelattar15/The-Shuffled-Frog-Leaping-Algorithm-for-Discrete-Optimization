"""
Tests unitaires pour le module Selection.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sfla.selection import triangular_weights, select_submemeplex
from sfla.frog import Frog


def test_triangular_weights():
    """Vérifie le calcul des poids triangulaires."""
    n = 5
    weights = triangular_weights(n)

    assert len(weights) == n
    assert abs(sum(weights) - 1.0) < 1e-10
    assert all(w > 0 for w in weights)

    # La meilleure (j=0) doit avoir le poids le plus grand
    assert weights[0] > weights[1] > weights[2] > weights[3] > weights[4]


def test_triangular_weights_sum():
    """Vérifie que la somme des poids = 1 pour différentes tailles."""
    for n in [5, 10, 20, 50]:
        weights = triangular_weights(n)
        assert abs(sum(weights) - 1.0) < 1e-10


def test_select_submemeplex():
    """Vérifie la sélection du sous-memeplex."""
    memeplex = [
        Frog(np.array([i]), float(i))
        for i in range(10)
    ]
    q = 5
    selected, pb, pw = select_submemeplex(memeplex, q)

    assert len(selected) == q
    assert pb.fitness <= pw.fitness  # PB meilleure ou égale à PW
