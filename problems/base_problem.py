"""
Interface de base pour les problèmes d'optimisation.

Tout problème doit fournir :
- lower, upper : bornes des variables
- evaluate(position) : fonction objectif
- OPTIMAL_VALUE, OPTIMAL_POSITION (optionnels, pour validation)
"""

from __future__ import annotations
import numpy as np
from typing import Protocol


class Problem(Protocol):
    """Protocole définissant l'interface d'un problème d'optimisation."""

    LOWER: np.ndarray
    UPPER: np.ndarray
    OPTIMAL_VALUE: float | None = None
    OPTIMAL_POSITION: np.ndarray | None = None

    @staticmethod
    def evaluate(position: np.ndarray) -> float:
        """Évalue la fonction objectif à une position donnée.

        Args:
            position: Vecteur de D entiers.

        Returns:
            Valeur de la fonction objectif (à minimiser).
        """
        ...
