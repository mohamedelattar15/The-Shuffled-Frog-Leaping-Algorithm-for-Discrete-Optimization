"""
Fonctions de test de DeJong (Fn1 à Fn5).

Ces fonctions sont des benchmarks classiques pour l'optimisation,
telles que décrites dans l'article de Eusuff et al. (2006).

Fn1 : Paraboloïde 3D — simple, convexe, unimodal
Fn2 : Rosenbrock (selle de cheval) — crête étroite
Fn3 : Rosenbrock étendu 9D — version multi-dimensionnelle
Fn4 : Rastrigin (Schaffer F6) — 50+ minima locaux
Fn5 : Shekel (foxholes) — 25 foxholes de différentes profondeurs
"""

from __future__ import annotations
import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
# Fn1 : Paraboloïde 3D
# ═══════════════════════════════════════════════════════════════════════════════

FN1_LOWER = np.array([-512, -512, -512], dtype=int)
FN1_UPPER = np.array([512, 512, 512], dtype=int)
FN1_OPTIMAL_VALUE = 0.0
FN1_OPTIMAL_POSITION = np.array([0, 0, 0], dtype=int)


def fn1_evaluate(position: np.ndarray) -> float:
    """F(x) = sum(x_i^2), optimum global = 0 à (0,0,0)."""
    return float(np.sum(position ** 2))


# ═══════════════════════════════════════════════════════════════════════════════
# Fn2 : Rosenbrock (selle de cheval)
# ═══════════════════════════════════════════════════════════════════════════════

FN2_LOWER = np.array([-2018, -2018], dtype=int)
FN2_UPPER = np.array([2018, 2018], dtype=int)
FN2_OPTIMAL_VALUE = 0.0
FN2_OPTIMAL_POSITION = np.array([1, 1], dtype=int)


def fn2_evaluate(position: np.ndarray) -> float:
    """F(x) = 100*(x1^2 - x2)^2 + (1 - x1)^2, optimum = 0 à (1,1)."""
    x1, x2 = position
    return float(100.0 * (x1 ** 2 - x2) ** 2 + (1.0 - x1) ** 2)


# ═══════════════════════════════════════════════════════════════════════════════
# Fn3 : Rosenbrock étendu 9D
# ═══════════════════════════════════════════════════════════════════════════════

FN3_LOWER = np.array([-100] * 9, dtype=int)
FN3_UPPER = np.array([100] * 9, dtype=int)
FN3_OPTIMAL_VALUE = 0.0
FN3_OPTIMAL_POSITION = np.ones(9, dtype=int)


def fn3_evaluate(position: np.ndarray) -> float:
    """F(x) = sum_{i=1}^{9} [100*(x_i^2 - x_{i+1})^2 + (1 - x_i)^2]."""
    total = 0.0
    for i in range(len(position) - 1):
        total += 100.0 * (position[i] ** 2 - position[i + 1]) ** 2 + (1.0 - position[i]) ** 2
    return float(total)


# ═══════════════════════════════════════════════════════════════════════════════
# Fn4 : Rastrigin (Schaffer F6)
# ═══════════════════════════════════════════════════════════════════════════════

FN4_LOWER = np.array([-100, -100], dtype=int)
FN4_UPPER = np.array([100, 100], dtype=int)
FN4_OPTIMAL_VALUE = -1.0
FN4_OPTIMAL_POSITION = np.array([0, 0], dtype=int)


def fn4_evaluate(position: np.ndarray) -> float:
    """F(x) = 0.5 - (sin^2(sqrt(x1^2+x2^2)) - 0.5) / (1 + 0.001*(x1^2+x2^2))^2

    Note: l'article définit Fn4 comme une fonction à maximiser (optimum = 1 à (0,0)).
    Pour la minimisation, on maximise directement en retournant -F(x).
    L'optimum en minimisation est -1 à (0,0).
    """
    x1, x2 = float(position[0]), float(position[1])
    r = np.sqrt(x1 ** 2 + x2 ** 2)
    num = np.sin(r) ** 2 - 0.5
    denom = (1.0 + 0.001 * (x1 ** 2 + x2 ** 2)) ** 2
    f = 0.5 - num / denom
    # Minimisation : on veut maximiser f, donc on minimise -f
    return float(-f)


# ═══════════════════════════════════════════════════════════════════════════════
# Fn5 : Shekel (Inverted Foxholes)
# ═══════════════════════════════════════════════════════════════════════════════

FN5_LOWER = np.array([-66, -66], dtype=int)
FN5_UPPER = np.array([66, 66], dtype=int)
# PDF Annexe A.1.5 p.152 : "The global minimum solution is F(x) = 0.998 at (-32, -32)"
FN5_OPTIMAL_VALUE = 0.998
FN5_OPTIMAL_POSITION = np.array([-32, -32], dtype=int)


# Calcul précis de l'optimum Fn5 pour le test (calculé après définition de fn5_evaluate)
_FN5_OPTIMAL_EXACT = None


def _make_foxholes() -> list[tuple[int, int]]:
    """Génère les 25 foxholes (a_{ij}) pour Fn5.

    Les coordonnées sont les paires ordonnées de {-32, -16, 0, 16, 32}.
    """
    values = [-32, -16, 0, 16, 32]
    holes: list[tuple[int, int]] = []
    for a1 in values:
        for a2 in values:
            holes.append((a1, a2))
    return holes


_FOXHOLES = _make_foxholes()


def fn5_evaluate(position: np.ndarray) -> float:
    """Formule exacte du PDF (Annexe A.1.5, p.152) :

        F(x) = [ 1/500 + sum_{j=1}^{25} 1/(j + (x1-a1j)^6 + (x2-a2j)^6) ]^(-1)

    Domaine : -66 <= x1, x2 <= 66.
    Optimum MINIMUM : F(-32, -32) ≈ 0.998  (à MINIMISER directement).

    Note : la fonction est déjà une "Inverted Shekel's Foxholes" — on cherche
    son minimum global (≈ 0.998), qui correspond au foxhole le plus profond.
    """
    x1, x2 = float(position[0]), float(position[1])
    inner_sum = 0.0
    for j, (a1, a2) in enumerate(_FOXHOLES, start=1):
        d = (x1 - a1) ** 6 + (x2 - a2) ** 6
        inner_sum += 1.0 / (float(j) + d)
    # Formule du PDF : [1/500 + inner_sum]^(-1)  avec 1/500 = 0.002
    f = 1.0 / (0.002 + inner_sum)
    return float(f)


# ═══════════════════════════════════════════════════════════════════════════════
# Dictionnaire de correspondance pour accès par nom
# ═══════════════════════════════════════════════════════════════════════════════

FUNCTIONS = {
    "Fn1": {
        "LOWER": FN1_LOWER,
        "UPPER": FN1_UPPER,
        "evaluate": fn1_evaluate,
        "OPTIMAL_VALUE": FN1_OPTIMAL_VALUE,
        "OPTIMAL_POSITION": FN1_OPTIMAL_POSITION,
    },
    "Fn2": {
        "LOWER": FN2_LOWER,
        "UPPER": FN2_UPPER,
        "evaluate": fn2_evaluate,
        "OPTIMAL_VALUE": FN2_OPTIMAL_VALUE,
        "OPTIMAL_POSITION": FN2_OPTIMAL_POSITION,
    },
    "Fn3": {
        "LOWER": FN3_LOWER,
        "UPPER": FN3_UPPER,
        "evaluate": fn3_evaluate,
        "OPTIMAL_VALUE": FN3_OPTIMAL_VALUE,
        "OPTIMAL_POSITION": FN3_OPTIMAL_POSITION,
    },
    "Fn4": {
        "LOWER": FN4_LOWER,
        "UPPER": FN4_UPPER,
        "evaluate": fn4_evaluate,
        "OPTIMAL_VALUE": FN4_OPTIMAL_VALUE,
        "OPTIMAL_POSITION": FN4_OPTIMAL_POSITION,
    },
    "Fn5": {
        "LOWER": FN5_LOWER,
        "UPPER": FN5_UPPER,
        "evaluate": fn5_evaluate,
        "OPTIMAL_VALUE": FN5_OPTIMAL_VALUE,
        "OPTIMAL_POSITION": FN5_OPTIMAL_POSITION,
    },
}

# Calcul de la valeur exacte à l'optimum (vérification : doit être ≈ 0.998)
_FN5_OPTIMAL_EXACT = fn5_evaluate(FN5_OPTIMAL_POSITION)
