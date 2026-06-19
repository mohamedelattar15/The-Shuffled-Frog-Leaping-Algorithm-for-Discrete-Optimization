"""
Utilitaires transverses pour le SFLA.

Fournit des fonctions de génération aléatoire, clipping, et gestion de seed.
"""

import numpy as np
from typing import Sequence


_rng: np.random.Generator | None = None


def get_rng() -> np.random.Generator:
    """Retourne le générateur aléatoire global."""
    global _rng
    if _rng is None:
        _rng = np.random.default_rng()
    return _rng


def set_seed(seed: int | None = None) -> None:
    """Initialise la graine aléatoire.

    Args:
        seed: Graine. Si None, utilise une graine aléatoire.
    """
    global _rng
    _rng = np.random.default_rng(seed)


def rand_int(low: int, high: int, size: int | tuple[int, ...] = ()) -> int | np.ndarray:
    """Génère un ou des entiers aléatoires dans [low, high).

    Args:
        low: Borne inférieure (incluse).
        high: Borne supérieure (exclue).
        size: Forme du tableau de sortie.

    Returns:
        Entier ou tableau d'entiers aléatoires.
    """
    return get_rng().integers(low, high, size=size)


def rand_float(low: float = 0.0, high: float = 1.0, size: int | tuple[int, ...] = ()) -> float | np.ndarray:
    """Génère un ou des flottants aléatoires dans [low, high).

    Args:
        low: Borne inférieure (incluse).
        high: Borne supérieure (exclue).
        size: Forme du tableau de sortie.

    Returns:
        Flottant ou tableau de flottants aléatoires.
    """
    return get_rng().uniform(low, high, size=size)


def rand_choice(population: Sequence, size: int = 1, replace: bool = False, p: Sequence[float] | None = None) -> list:
    """Tire aléatoirement des éléments d'une population.

    Args:
        population: Séquence d'éléments à tirer.
        size: Nombre d'éléments à tirer.
        replace: Tirage avec ou sans remise.
        p: Probabilités associées à chaque élément.

    Returns:
        Liste des éléments tirés.
    """
    rng = get_rng()
    idx = rng.choice(len(population), size=size, replace=replace, p=p)
    return [population[i] for i in idx]


def clip_to_bounds(x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Limite les valeurs d'un vecteur aux bornes spécifiées.

    Args:
        x: Vecteur à limiter.
        lower: Bornes inférieures.
        upper: Bornes supérieures.

    Returns:
        Vecteur limité aux bornes.
    """
    return np.clip(np.round(x).astype(int), lower, upper)


def generate_random_solution(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Génère une solution aléatoire entière dans les bornes.

    Args:
        lower: Bornes inférieures (vecteur de dimension D).
        upper: Bornes supérieures (vecteur de dimension D).

    Returns:
        Vecteur de D entiers aléatoires dans [lower, upper].
    """
    return rand_int(lower, upper + 1, size=len(lower)).astype(int)
