"""
Configuration centralisée du SFLA.

Tous les paramètres de l'algorithme sont définis ici.
Modifier ce fichier est la seule étape nécessaire pour lancer un nouvel essai.
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class SFLAConfig:
    # ─── Paramètres de l'algorithme ───────────────────────────────────────
    m: int = 100               # Nombre de memeplexes
    n: int = 50                # Grenouilles par memeplex
    q: int = 20                # Taille du sous-memeplex
    N: int = 20                # Cycles d'évolution entre deux brassages
    Smax: float = 1.0          # Pas maximal (fraction du domaine, 1.0 = 100%)

    # ─── Critères d'arrêt ─────────────────────────────────────────────────
    max_evaluations: int = 100_000   # Nombre max d'évaluations de la fonction
    tolerance: float = 1e-6          # Tolérance pour considérer l'optimum atteint
    max_stagnation: int = 5000       # Nombre d'évaluations sans amélioration avant arrêt

    # ─── Problème ─────────────────────────────────────────────────────────
    problem_name: str = "Fn1"        # Nom du problème (voir problems/)

    # ─── Aléatoire ────────────────────────────────────────────────────────
    seed: int | None = None          # Graine aléatoire (None = aléatoire)

    # ─── Frontière boost (amélioration) ───────────────────────────────────
    frontier_boost: bool = False     # Activer le Frontier Boost
    frontier_threshold: float = 0.15 # Seuil de détection frontière (fraction du domaine)

    # ─── Sortie ───────────────────────────────────────────────────────────
    verbose: bool = True             # Afficher la progression
    plot_convergence: bool = True    # Générer le graphique de convergence
    output_dir: str = "results"      # Dossier de sortie


# Instance globale utilisée par défaut
DEFAULT_CONFIG = SFLAConfig()
