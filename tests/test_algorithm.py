"""
Tests d'intégration pour l'algorithme SFLA complet.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from config import SFLAConfig
from sfla.algorithm import SFLA


def test_sfla_on_fn1():
    """Test d'intégration : SFLA sur Fn1 (paraboloïde simple)."""
    from problems.dejong_functions import fn1_evaluate, FN1_LOWER, FN1_UPPER

    config = SFLAConfig(
        m=20,
        n=10,
        q=5,
        N=10,
        Smax=1.0,
        max_evaluations=5000,
        tolerance=1e-4,
        verbose=False,
        seed=42,
    )

    sfla = SFLA(config, fn1_evaluate, FN1_LOWER, FN1_UPPER)
    best = sfla.run()

    # Vérifier que l'algorithme s'est exécuté sans erreur
    assert sfla.n_evaluations > 0
    assert sfla.n_evaluations <= config.max_evaluations + 10  # petite marge pour fin de boucle
    assert best.fitness >= 0
    assert len(best.position) == 3


def test_sfla_convergence_history():
    """Vérifie que l'historique de convergence est enregistré."""
    from problems.dejong_functions import fn1_evaluate, FN1_LOWER, FN1_UPPER

    config = SFLAConfig(
        m=10, n=5, q=3, N=5, Smax=1.0,
        max_evaluations=1000, verbose=False, seed=42,
    )

    sfla = SFLA(config, fn1_evaluate, FN1_LOWER, FN1_UPPER)
    sfla.run()

    assert len(sfla.convergence_history) > 0
    # La meilleure fitness doit diminuer ou rester stable
    for i in range(len(sfla.convergence_history) - 1):
        assert sfla.convergence_history[i] >= sfla.convergence_history[i + 1] - 1e-10


def test_sfla_different_problems():
    """Vérifie que l'algorithme fonctionne sur différents problèmes."""
    from problems.dejong_functions import fn2_evaluate, FN2_LOWER, FN2_UPPER

    config = SFLAConfig(
        m=20, n=10, q=5, N=10, Smax=1.0,
        max_evaluations=5000, verbose=False, seed=42,
    )

    sfla = SFLA(config, fn2_evaluate, FN2_LOWER, FN2_UPPER)
    best = sfla.run()

    assert sfla.n_evaluations > 0
    assert len(best.position) == 2
