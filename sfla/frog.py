"""
Représentation d'une grenouille (frog) dans le SFLA.

Chaque grenouille est un hôte de mèmes : sa position dans l'espace de recherche
représente un memotype (une idée/solution). La performance (fitness) mesure
la qualité de cette solution.
"""

from __future__ import annotations
import numpy as np


class Frog:
    """Une grenouille dans la population SFLA.

    Attributes:
        position: Vecteur de D entiers représentant la solution.
        fitness: Valeur de la fonction objectif (plus petit = meilleur).
        dimension: Nombre de variables du problème.
    """

    def __init__(self, position: np.ndarray, fitness: float):
        """Initialise une grenouille.

        Args:
            position: Vecteur de position (solution candidate).
            fitness: Valeur de la fonction objectif.
        """
        self.position = position.copy()
        self.fitness = fitness

    @property
    def dimension(self) -> int:
        """Retourne la dimension de la position."""
        return len(self.position)

    def __lt__(self, other: Frog) -> bool:
        """Compare deux grenouilles par fitness (pour le tri croissant)."""
        return self.fitness < other.fitness

    def __le__(self, other: Frog) -> bool:
        return self.fitness <= other.fitness

    def __gt__(self, other: Frog) -> bool:
        return self.fitness > other.fitness

    def __ge__(self, other: Frog) -> bool:
        return self.fitness >= other.fitness

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Frog):
            return NotImplemented
        return abs(self.fitness - other.fitness) < 1e-12

    def __repr__(self) -> str:
        return f"Frog(fitness={self.fitness:.6e}, position={self.position})"

    def copy(self) -> Frog:
        """Crée une copie indépendante de cette grenouille.

        Returns:
            Nouvelle instance de Frog avec les mêmes position et fitness.
        """
        return Frog(self.position.copy(), self.fitness)
