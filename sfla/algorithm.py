"""
Boucle principale de l'algorithme SFLA.

Orchestre l'exécution complète :
1. Initialisation de la population
2. Partition en memeplexes
3. Évolution locale (sauts + censure)
4. Brassage global
5. Test de convergence
"""

from __future__ import annotations
import time
import numpy as np
from typing import Callable

from sfla.frog import Frog
from sfla.population import create_initial_population, sort_population, get_best_global
from sfla.memeplex import partition_memeplexes, sort_memeplex
from sfla.selection import select_submemeplex
from sfla.local_search import local_search
from sfla.shuffle import shuffle_and_update


class SFLA:
    """Algorithme Shuffled Frog-Leaping.

    Attributes:
        config: Configuration de l'algorithme.
        evaluate: Fonction d'évaluation du problème.
        lower: Bornes inférieures des variables.
        upper: Bornes supérieures des variables.
        population: Population courante de grenouilles.
        best_global: Meilleure solution globale trouvée.
        n_evaluations: Nombre d'évaluations effectuées.
        convergence_history: Historique de la meilleure fitness.
        runtime: Temps d'exécution total (secondes).
    """

    def __init__(
        self,
        config: object,
        evaluate: Callable[[np.ndarray], float],
        lower: np.ndarray,
        upper: np.ndarray,
    ):
        """Initialise l'algorithme SFLA.

        Args:
            config: Configuration (objet avec attributs m, n, q, N, Smax, ...).
            evaluate: Fonction d'évaluation de la fitness.
            lower: Bornes inférieures.
            upper: Bornes supérieures.
        """
        self.config = config
        self.evaluate = evaluate
        self.lower = lower
        self.upper = upper

        self.population: list[Frog] = []
        self.best_global: Frog | None = None
        self.n_evaluations: int = 0
        self.convergence_history: list[float] = []
        self.runtime: float = 0.0

        # Compteur interne d'évaluations
        self._eval_count: int = 0

    def _evaluate(self, position: np.ndarray) -> float:
        """Évalue une position et incrémente le compteur.

        Args:
            position: Position à évaluer.

        Returns:
            Valeur de la fitness.
        """
        self._eval_count += 1
        return self.evaluate(position)

    def run(self) -> Frog:
        """Exécute l'algorithme SFLA complet.

        Returns:
            Meilleure grenouille trouvée.
        """
        from sfla.utils import set_seed

        # Initialiser la graine
        if self.config.seed is not None:
            set_seed(self.config.seed)

        start_time = time.time()
        m = self.config.m
        n = self.config.n
        q = self.config.q
        N = self.config.N
        Smax = self.config.Smax
        population_size = m * n

        # ── Étape 1-2 : Population initiale et tri ──────────────────
        if self.config.verbose:
            print(f"SFLA: Génération de la population initiale ({population_size} grenouilles)...")

        self.population = create_initial_population(
            population_size,
            len(self.lower),
            self.lower,
            self.upper,
            self._evaluate,
        )
        self.population = sort_population(self.population)
        self.best_global = get_best_global(self.population).copy()
        self.convergence_history.append(self.best_global.fitness)

        best_at_frontier = False
        stagnation_count = 0
        best_fitness_prev = self.best_global.fitness
        iteration = 0

        # ── Boucle principale ───────────────────────────────────────
        while self._eval_count < self.config.max_evaluations:
            iteration += 1

            # ── Étape 3 : Partition en memeplexes ───────────────────
            memeplexes = partition_memeplexes(self.population, m)

            # ── Étape 4 : Évolution locale dans chaque memeplex ─────
            for mem_idx in range(m):
                # Trier le memeplex
                memeplexes[mem_idx] = sort_memeplex(memeplexes[mem_idx])

                for _ in range(N):
                    # Étape 4.1 : Sélection du sous-memeplex
                    sub_mem, pb, pw = select_submemeplex(memeplexes[mem_idx], q)

                    # Étape 4.2-4.3 : Saut de grenouille
                    new_frog, improved = local_search(
                        pw=pw,
                        pb=pb,
                        px=self.best_global,
                        Smax=Smax,
                        lower=self.lower,
                        upper=self.upper,
                        evaluate=self._evaluate,
                        frontier_boost=self.config.frontier_boost or best_at_frontier,
                        frontier_threshold=self.config.frontier_threshold,
                    )

                    # Remplacer PW dans le memeplex
                    # On cherche l'index de PW dans le memeplex
                    pw_idx = next(
                        i for i, f in enumerate(memeplexes[mem_idx])
                        if f is pw
                    )
                    memeplexes[mem_idx][pw_idx] = new_frog

                    # Mise à jour de la meilleure globale si nécessaire
                    if new_frog.fitness < self.best_global.fitness:
                        self.best_global = new_frog.copy()

                    # Vérification des critères d'arrêt
                    if self._eval_count >= self.config.max_evaluations:
                        break

                if self._eval_count >= self.config.max_evaluations:
                    break

            # ── Étape 5 : Brassage global ───────────────────────────
            self.population, self.best_global = shuffle_and_update(
                memeplexes, self.best_global
            )

            # Enregistrer la convergence
            self.convergence_history.append(self.best_global.fitness)

            # ── Détection de stagnation ─────────────────────────────
            if abs(self.best_global.fitness - best_fitness_prev) < self.config.tolerance:
                stagnation_count += 1
            else:
                stagnation_count = 0
            best_fitness_prev = self.best_global.fitness

            # ── Détection frontière (Frontier Boost) ────────────────
            if self.config.frontier_boost:
                domain = self.upper - self.lower
                for i in range(len(self.lower)):
                    dist_lower = abs(self.best_global.position[i] - self.lower[i]) / domain[i]
                    dist_upper = abs(self.best_global.position[i] - self.upper[i]) / domain[i]
                    if dist_lower < self.config.frontier_threshold or dist_upper < self.config.frontier_threshold:
                        best_at_frontier = True
                        break
                    else:
                        best_at_frontier = False

            # ── Affichage ───────────────────────────────────────────
            if self.config.verbose and iteration % 10 == 0:
                print(
                    f"  Itération {iteration:4d} | "
                    f"Évaluations: {self._eval_count:6d} | "
                    f"Meilleure fitness: {self.best_global.fitness:.6e}"
                )

            # ── Test d'arrêt par stagnation ─────────────────────────
            if stagnation_count >= self.config.max_stagnation:
                if self.config.verbose:
                    print(f"  Arrêt par stagnation après {stagnation_count} évaluations sans amélioration.")
                break

        # ── Finalisation ────────────────────────────────────────────
        self.runtime = time.time() - start_time
        self.n_evaluations = self._eval_count

        if self.config.verbose:
            print(f"\nSFLA terminé en {self.runtime:.2f}s")
            print(f"  Itérations: {iteration}")
            print(f"  Évaluations: {self.n_evaluations}")
            print(f"  Meilleure fitness: {self.best_global.fitness:.6e}")
            print(f"  Meilleure position: {self.best_global.position}")

        return self.best_global
