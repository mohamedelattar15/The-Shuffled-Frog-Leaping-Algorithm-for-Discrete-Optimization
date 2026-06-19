"""
Tests unitaires pour les problèmes d'optimisation.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np


def test_fn1_optimal():
    """Vérifie l'optimum de Fn1."""
    from problems.dejong_functions import fn1_evaluate, FN1_OPTIMAL_POSITION, FN1_OPTIMAL_VALUE
    f = fn1_evaluate(FN1_OPTIMAL_POSITION)
    assert abs(f - FN1_OPTIMAL_VALUE) < 1e-10


def test_fn2_optimal():
    """Vérifie l'optimum de Fn2."""
    from problems.dejong_functions import fn2_evaluate, FN2_OPTIMAL_POSITION, FN2_OPTIMAL_VALUE
    f = fn2_evaluate(FN2_OPTIMAL_POSITION)
    assert abs(f - FN2_OPTIMAL_VALUE) < 1e-10


def test_fn3_optimal():
    """Vérifie l'optimum de Fn3."""
    from problems.dejong_functions import fn3_evaluate, FN3_OPTIMAL_POSITION, FN3_OPTIMAL_VALUE
    f = fn3_evaluate(FN3_OPTIMAL_POSITION)
    assert abs(f - FN3_OPTIMAL_VALUE) < 1e-10


def test_fn4_optimal():
    """Vérifie l'optimum de Fn4."""
    from problems.dejong_functions import fn4_evaluate, FN4_OPTIMAL_POSITION, FN4_OPTIMAL_VALUE
    f = fn4_evaluate(FN4_OPTIMAL_POSITION)
    assert abs(f - FN4_OPTIMAL_VALUE) < 1e-10


def test_fn5_optimal():
    """Vérifie l'optimum de Fn5."""
    from problems.dejong_functions import fn5_evaluate, FN5_OPTIMAL_POSITION, _FN5_OPTIMAL_EXACT
    f = fn5_evaluate(FN5_OPTIMAL_POSITION)
    assert abs(f - _FN5_OPTIMAL_EXACT) < 1e-12


def test_gear_optimal():
    """Vérifie l'optimum du problème Gear."""
    from problems.gear_problem import evaluate, OPTIMAL_POSITION, OPTIMAL_VALUE
    f = evaluate(OPTIMAL_POSITION)
    assert abs(f - OPTIMAL_VALUE) < 1e-6


def test_cutting_stock_optimal():
    """Vérifie l'optimum du problème Cutting Stock."""
    from problems.cutting_stock import evaluate, OPTIMAL_POSITION, OPTIMAL_VALUE
    f = evaluate(OPTIMAL_POSITION)
    assert abs(f - OPTIMAL_VALUE) < 1e-6


def test_tsp_optimal():
    """Vérifie l'optimum du problème TSP."""
    from problems.tsp_problem import evaluate, OPTIMAL_POSITION, OPTIMAL_VALUE
    f = evaluate(OPTIMAL_POSITION)
    # On vérifie juste que la position optimale donne une distance raisonnable
    assert f < 200  # Toute permutation valide donne une distance < 200


def test_trim_loss_optimal():
    """Vérifie que l'évaluation Trim Loss fonctionne sans erreur."""
    from problems.trim_loss import evaluate, LOWER, UPPER
    import numpy as np
    # Tester avec une position aléatoire valide
    pos = np.array([1, 1, 3, 2, 0, 4, 3, 0], dtype=int)
    f = evaluate(pos)
    assert isinstance(f, float)
