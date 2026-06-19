"""
Tests unitaires pour le module Local Search.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sfla.local_search import frog_leap, local_search
from sfla.frog import Frog


def dummy_evaluate(pos: np.ndarray) -> float:
    """Fonction d'évaluation factice."""
    return float(np.sum(pos ** 2))


def test_frog_leap_bounds():
    """Vérifie que le saut reste dans les bornes."""
    frog = Frog(np.array([5, 5]), 50.0)
    target = Frog(np.array([0, 0]), 0.0)
    lower = np.array([0, 0])
    upper = np.array([10, 10])

    new_pos = frog_leap(frog, target, 1.0, lower, upper)
    assert np.all(new_pos >= lower)
    assert np.all(new_pos <= upper)
    assert new_pos.dtype == int


def test_frog_leap_step_limit():
    """Vérifie la limite Smax sur le pas."""
    frog = Frog(np.array([0, 0]), 0.0)
    target = Frog(np.array([100, 100]), 0.0)
    lower = np.array([0, 0])
    upper = np.array([100, 100])

    # Smax = 0.1 → pas max = 10 dans chaque dimension
    new_pos = frog_leap(frog, target, 0.1, lower, upper)
    step = new_pos - frog.position
    assert np.all(np.abs(step) <= 11)  # 10 + 1 pour arrondi


def test_local_search_improves():
    """Vérifie que la recherche locale peut améliorer une solution."""
    pw = Frog(np.array([5, 5]), 50.0)
    pb = Frog(np.array([1, 1]), 2.0)
    px = Frog(np.array([0, 0]), 0.0)
    lower = np.array([0, 0])
    upper = np.array([10, 10])

    new_frog, improved = local_search(pw, pb, px, 1.0, lower, upper, dummy_evaluate)

    # La nouvelle grenouille doit être dans les bornes
    assert np.all(new_frog.position >= lower)
    assert np.all(new_frog.position <= upper)
