"""
Tests unitaires pour le module Frog.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sfla.frog import Frog


def test_frog_creation():
    """Vérifie la création d'une grenouille."""
    pos = np.array([1, 2, 3])
    frog = Frog(pos, 0.5)
    assert np.array_equal(frog.position, pos)
    assert frog.fitness == 0.5
    assert frog.dimension == 3


def test_frog_comparison():
    """Vérifie les comparaisons entre grenouilles."""
    f1 = Frog(np.array([1, 2]), 0.1)
    f2 = Frog(np.array([3, 4]), 0.5)
    f3 = Frog(np.array([5, 6]), 0.1)

    assert f1 < f2
    assert f2 > f1
    assert f1 <= f3
    assert f1 >= f3
    assert f1 == f3
    assert f1 != f2


def test_frog_copy():
    """Vérifie que la copie est indépendante."""
    pos = np.array([1, 2, 3])
    f1 = Frog(pos, 0.5)
    f2 = f1.copy()

    assert np.array_equal(f1.position, f2.position)
    assert f1.fitness == f2.fitness

    # Modifier la copie ne doit pas affecter l'original
    f2.position[0] = 99
    assert f1.position[0] == 1


def test_frog_repr():
    """Vérifie la représentation textuelle."""
    frog = Frog(np.array([1, 2]), 0.5)
    repr_str = repr(frog)
    assert "Frog" in repr_str
    assert "5.000000e-01" in repr_str or "0.5" in repr_str
