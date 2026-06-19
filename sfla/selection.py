"""
Sélection du sous-memeplex par distribution triangulaire.

Construit un sous-memeplex de q grenouilles tirées selon une distribution
triangulaire de probabilité : les meilleures grenouilles ont plus de chances
d'être sélectionnées, favorisant l'exploitation autour des bonnes solutions.
"""

from __future__ import annotations
import numpy as np

from sfla.frog import Frog
from sfla.utils import rand_choice


def triangular_weights(n: int) -> list[float]:
    """Calcule les poids de la distribution triangulaire.

    La j-ème meilleure grenouille (j=0 = meilleure) a un poids :
        w_j = 2 * (n - j) / (n * (n + 1))

    Args:
        n: Nombre de grenouilles dans le memeplex.

    Returns:
        Liste des poids (somme = 1.0).
    """
    weights = [2.0 * (n - j) / (n * (n + 1)) for j in range(n)]
    return weights


def select_submemeplex(
    memeplex: list[Frog],
    q: int,
) -> tuple[list[Frog], Frog, Frog]:
    """Sélectionne un sous-memeplex de q grenouilles (Étape 4.1).

    Les grenouilles sont tirées selon une distribution triangulaire :
    les meilleures ont une probabilité plus élevée d'être choisies.

    Args:
        memeplex: Memeplex trié par fitness croissante.
        q: Taille du sous-memeplex.

    Returns:
        Tuple (sous_memeplex, meilleure_PB, pire_PW) où :
            - sous_memeplex: liste des q grenouilles sélectionnées
            - meilleure_PB: la meilleure grenouille du sous-memeplex
            - pire_PW: la moins bonne grenouille du sous-memeplex
    """
    n = len(memeplex)
    weights = triangular_weights(n)

    # Sélectionner q grenouilles DISTINCTES (sans remise) selon les poids triangulaires.
    # PDF p.137 : "q distinct frogs are selected randomly from n frogs"
    selected = rand_choice(memeplex, size=q, replace=False, p=weights)

    # Trier le sous-memeplex pour identifier PB (meilleure) et PW (pire)
    sorted_sub = sorted(selected, key=lambda f: f.fitness)
    pb = sorted_sub[0]
    pw = sorted_sub[-1]

    return selected, pb, pw
