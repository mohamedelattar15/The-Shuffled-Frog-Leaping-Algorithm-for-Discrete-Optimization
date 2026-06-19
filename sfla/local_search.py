"""
Recherche locale : le saut de grenouille (Étape 4.2-4.3).

Implémente les trois stratégies d'amélioration de la pire grenouille
du sous-memeplex :

1. Saut vers la meilleure locale (PB)
2. Saut vers la meilleure globale (PX)
3. Génération d'une nouvelle solution aléatoire (censure)
"""

from __future__ import annotations
import numpy as np
from typing import Callable

from sfla.frog import Frog
from sfla.utils import rand_float, clip_to_bounds


def frog_leap(
    frog: Frog,
    target: Frog,
    Smax: float,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Calcule une nouvelle position par saut vers une cible.

    D = rand() * (X_target - X_frog)
    X_new = X_frog + D, avec |D| <= Smax * (upper - lower)

    Args:
        frog: Grenouille à déplacer.
        target: Grenouille cible (meilleure locale ou globale).
        Smax: Pas maximal (fraction du domaine, entre 0 et 1).
        lower: Bornes inférieures.
        upper: Bornes supérieures.

    Returns:
        Nouvelle position (vecteur d'entiers) limitée aux bornes.
    """
    domain_range = upper - lower
    step_max = Smax * domain_range

    # D = rand() * (target - frog)
    direction = target.position - frog.position
    step = rand_float(0.0, 1.0, size=len(direction)) * direction

    # Limiter le pas à Smax
    step = np.clip(step, -step_max, step_max)

    # Nouvelle position
    new_position = frog.position + step

    # Limiter aux bornes et arrondir à l'entier
    return clip_to_bounds(new_position, lower, upper)


def local_search(
    pw: Frog,
    pb: Frog,
    px: Frog,
    Smax: float,
    lower: np.ndarray,
    upper: np.ndarray,
    evaluate: Callable[[np.ndarray], float],
    frontier_boost: bool = False,
    frontier_threshold: float = 0.15,
) -> tuple[Frog, bool]:
    """Tente d'améliorer la pire grenouille PW (Étape 4.2-4.3).

    Stratégies dans l'ordre :
    1. Saut vers la meilleure locale PB
    2. Saut vers la meilleure globale PX
    3. Nouvelle solution aléatoire (censure)

    Args:
        pw: Pire grenouille du sous-memeplex (à améliorer).
        pb: Meilleure grenouille du sous-memeplex.
        px: Meilleure grenouille globale.
        Smax: Pas maximal (fraction du domaine).
        lower: Bornes inférieures.
        upper: Bornes supérieures.
        evaluate: Fonction d'évaluation de la fitness.
        frontier_boost: Activer le Frontier Boost.
        frontier_threshold: Seuil de détection frontière.

    Returns:
        Tuple (nouvelle_grenouille, améliorée) où améliorée indique
        si une amélioration a eu lieu.
    """
    # ── Stratégie 1 : Saut vers PB (meilleure locale) ──────────────
    new_pos = frog_leap(pw, pb, Smax, lower, upper)
    new_fitness = evaluate(new_pos)

    if new_fitness < pw.fitness:
        return Frog(new_pos, new_fitness), True

    # ── Stratégie 2 : Saut vers PX (meilleure globale) ─────────────
    new_pos = frog_leap(pw, px, Smax, lower, upper)
    new_fitness = evaluate(new_pos)

    if new_fitness < pw.fitness:
        return Frog(new_pos, new_fitness), True

    # ── Stratégie 3 : Censure (nouvelle solution aléatoire) ────────
    new_pos = _generate_random_with_boost(
        lower, upper, px, frontier_boost, frontier_threshold
    )
    new_fitness = evaluate(new_pos)

    return Frog(new_pos, new_fitness), new_fitness < pw.fitness


def _generate_random_with_boost(
    lower: np.ndarray,
    upper: np.ndarray,
    px: Frog,
    frontier_boost: bool,
    frontier_threshold: float,
) -> np.ndarray:
    """Génère une solution aléatoire, éventuellement orientée frontière.

    Si frontier_boost est activé et que PX est proche d'une frontière,
    la génération aléatoire est biaisée vers cette frontière.

    Args:
        lower: Bornes inférieures.
        upper: Bornes supérieures.
        px: Meilleure solution globale.
        frontier_boost: Activer le Frontier Boost.
        frontier_threshold: Seuil de détection frontière.

    Returns:
        Nouvelle position aléatoire.
    """
    from sfla.utils import generate_random_solution

    if not frontier_boost:
        return generate_random_solution(lower, upper)

    domain = upper - lower
    D = len(lower)
    new_pos = np.empty(D, dtype=int)

    for i in range(D):
        dist_to_lower = abs(px.position[i] - lower[i]) / domain[i]
        dist_to_upper = abs(px.position[i] - upper[i]) / domain[i]

        if dist_to_lower < frontier_threshold:
            # Biaiser vers la borne inférieure
            if rand_float() < 0.5:
                new_pos[i] = int(round(rand_float(lower[i], lower[i] + domain[i] * frontier_threshold)))
            else:
                new_pos[i] = int(round(rand_float(lower[i], upper[i] + 1)))
        elif dist_to_upper < frontier_threshold:
            # Biaiser vers la borne supérieure
            if rand_float() < 0.5:
                new_pos[i] = int(round(rand_float(upper[i] - domain[i] * frontier_threshold, upper[i] + 1)))
            else:
                new_pos[i] = int(round(rand_float(lower[i], upper[i] + 1)))
        else:
            new_pos[i] = int(round(rand_float(lower[i], upper[i] + 1)))

    return clip_to_bounds(new_pos, lower, upper)
