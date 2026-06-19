"""
Tests unitaires pour le module Censorship.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sfla.censorship import censor
from sfla.frog import Frog


def dummy_evaluate(pos: np.ndarray) -> float:
    """Fonction d'évaluation factice."""
    return float(np.sum(pos ** 2))


def test_censor_within_bounds():
    """Vérifie que la censure génère une solution dans les bornes."""
    frog = Frog(np.array([5, 5]), 50.0)
    lower = np.array([0, 0])
    upper = np.array([10, 10])

    new_frog = censor(frog, lower, upper, dummy_evaluate)
    assert np.all(new_frog.position >= lower)
    assert np.all(new_frog.position <= upper)
    assert new_frog.fitness >= 0


def test_censor_different_position():
    """Vérifie que la censure génère une position différente."""
    frog = Frog(np.array([5, 5]), 50.0)
    lower = np.array([0, 0])
    upper = np.array([10, 10])

    # Tester plusieurs fois pour s'assurer qu'au moins une est différente
    positions_are_different = False
    for _ in range(20):
        new_frog = censor(frog, lower, upper, dummy_evaluate)
        if not np.array_equal(new_frog.position, frog.position):
            positions_are_different = True
            break

    assert positions_are_different, "La censure devrait générer des positions différentes"
