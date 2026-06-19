"""
Point d'entrée du programme SFLA.

Lit la configuration, instancie le problème, exécute l'algorithme,
et affiche/sauvegarde les résultats.
"""

import os
import sys
import importlib
import time
import numpy as np

from config import SFLAConfig, DEFAULT_CONFIG


def load_problem(problem_name: str):
    """Charge un problème par son nom.

    Args:
        problem_name: Nom du problème (ex: "Fn1", "Gear", "TSP").

    Returns:
        Tuple (lower, upper, evaluate, optimal_value, optimal_position).
    """
    # Mapping des noms de problèmes vers les modules et fonctions
    PROBLEM_MAP = {
        "Fn1": ("problems.dejong_functions", "fn1_evaluate", "FN1_LOWER", "FN1_UPPER",
                "FN1_OPTIMAL_VALUE", "FN1_OPTIMAL_POSITION"),
        "Fn2": ("problems.dejong_functions", "fn2_evaluate", "FN2_LOWER", "FN2_UPPER",
                "FN2_OPTIMAL_VALUE", "FN2_OPTIMAL_POSITION"),
        "Fn3": ("problems.dejong_functions", "fn3_evaluate", "FN3_LOWER", "FN3_UPPER",
                "FN3_OPTIMAL_VALUE", "FN3_OPTIMAL_POSITION"),
        "Fn4": ("problems.dejong_functions", "fn4_evaluate", "FN4_LOWER", "FN4_UPPER",
                "FN4_OPTIMAL_VALUE", "FN4_OPTIMAL_POSITION"),
        "Fn5": ("problems.dejong_functions", "fn5_evaluate", "FN5_LOWER", "FN5_UPPER",
                "FN5_OPTIMAL_VALUE", "FN5_OPTIMAL_POSITION"),
        "Gear": ("problems.gear_problem", "evaluate", "LOWER", "UPPER",
                 "OPTIMAL_VALUE", "OPTIMAL_POSITION"),
        "CuttingStock": ("problems.cutting_stock", "evaluate", "LOWER", "UPPER",
                         "OPTIMAL_VALUE", "OPTIMAL_POSITION"),
        "TSP": ("problems.tsp_problem", "evaluate", "LOWER", "UPPER",
                "OPTIMAL_VALUE", "OPTIMAL_POSITION"),
        "TrimLoss": ("problems.trim_loss", "evaluate", "LOWER", "UPPER",
                     "OPTIMAL_VALUE", "OPTIMAL_POSITION"),
    }

    if problem_name not in PROBLEM_MAP:
        raise ValueError(f"Problème inconnu : {problem_name}. "
                         f"Disponibles : {list(PROBLEM_MAP.keys())}")

    module_path, func_name, lower_name, upper_name, opt_val_name, opt_pos_name = PROBLEM_MAP[problem_name]
    module = importlib.import_module(module_path)

    evaluate = getattr(module, func_name)
    lower = getattr(module, lower_name)
    upper = getattr(module, upper_name)
    optimal_value = getattr(module, opt_val_name, None)
    optimal_position = getattr(module, opt_pos_name, None)

    return lower, upper, evaluate, optimal_value, optimal_position


def plot_convergence(history: list[float], output_path: str, problem_name: str):
    """Génère et sauvegarde le graphique de convergence.

    Args:
        history: Historique des meilleures fitness.
        output_path: Chemin de sauvegarde.
        problem_name: Nom du problème (pour le titre).
    """
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 6))
        plt.semilogy(history, "b-", linewidth=1.5)
        plt.xlabel("Itération (brassage)")
        plt.ylabel("Meilleure fitness (échelle log)")
        plt.title(f"Convergence SFLA — {problem_name}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"  Graphique de convergence sauvegardé : {output_path}")
    except ImportError:
        print("  matplotlib non installé, impossible de générer le graphique.")


def main():
    """Point d'entrée principal."""
    # Utiliser la configuration par défaut
    config = DEFAULT_CONFIG

    # Surcharger depuis les variables d'environnement (optionnel)
    if "SFLA_PROBLEM" in os.environ:
        config.problem_name = os.environ["SFLA_PROBLEM"]
    if "SFLA_SEED" in os.environ:
        config.seed = int(os.environ["SFLA_SEED"])

    print("=" * 60)
    print("  Shuffled Frog-Leaping Algorithm (SFLA)")
    print(f"  Problème : {config.problem_name}")
    print(f"  Paramètres : m={config.m}, n={config.n}, q={config.q}, "
          f"N={config.N}, Smax={config.Smax}")
    if config.frontier_boost:
        print(f"  Frontier Boost : activé (seuil={config.frontier_threshold})")
    print("=" * 60)

    # Charger le problème
    try:
        lower, upper, evaluate, optimal_value, optimal_position = load_problem(
            config.problem_name
        )
    except (ImportError, AttributeError) as e:
        print(f"Erreur : impossible de charger le problème '{config.problem_name}'.")
        print(f"Détail : {e}")
        print("Problèmes disponibles : Fn1, Fn2, Fn3, Fn4, Fn5, Gear, CuttingStock, TSP, TrimLoss")
        sys.exit(1)

    lower = np.array(lower, dtype=int)
    upper = np.array(upper, dtype=int)

    print(f"  Dimension : {len(lower)} variables")
    print(f"  Domaine : {list(zip(lower, upper))}")
    if optimal_value is not None:
        print(f"  Optimum connu : f = {optimal_value}")
    print()

    # Créer et exécuter l'algorithme
    from sfla.algorithm import SFLA

    sfla = SFLA(config, evaluate, lower, upper)
    best_frog = sfla.run()

    # Résultats
    print("\n" + "=" * 60)
    print("  RÉSULTATS")
    print("=" * 60)
    print(f"  Meilleure fitness : {best_frog.fitness:.6e}")
    print(f"  Meilleure position : {best_frog.position}")
    print(f"  Évaluations : {sfla.n_evaluations}")
    print(f"  Temps : {sfla.runtime:.2f}s")

    if optimal_value is not None:
        error = abs(best_frog.fitness - optimal_value)
        print(f"  Erreur vs optimum : {error:.6e}")
        if error < config.tolerance:
            print("  ✓ Optimum global atteint !")
        else:
            print("  ✗ Optimum global NON atteint.")

    # Sauvegarder les résultats
    os.makedirs(config.output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(
        config.output_dir,
        f"{config.problem_name}_{timestamp}.txt",
    )

    with open(result_file, "w") as f:
        f.write(f"Problème : {config.problem_name}\n")
        f.write(f"Paramètres : m={config.m}, n={config.n}, q={config.q}, "
                f"N={config.N}, Smax={config.Smax}\n")
        if config.seed is not None:
            f.write(f"Seed : {config.seed}\n")
        f.write(f"Meilleure fitness : {best_frog.fitness:.6e}\n")
        f.write(f"Meilleure position : {best_frog.position}\n")
        f.write(f"Évaluations : {sfla.n_evaluations}\n")
        f.write(f"Temps : {sfla.runtime:.2f}s\n")
        if optimal_value is not None:
            f.write(f"Optimum connu : {optimal_value}\n")
            f.write(f"Erreur : {error:.6e}\n")
            f.write("Succès: OUI\n" if error < config.tolerance else "Succès: NON\n")

    print(f"\n  Résultats sauvegardés : {result_file}")

    # Graphique de convergence
    if config.plot_convergence:
        plot_path = os.path.join(
            config.output_dir,
            f"{config.problem_name}_{timestamp}.png",
        )
        plot_convergence(sfla.convergence_history, plot_path, config.problem_name)

    print("=" * 60)


if __name__ == "__main__":
    main()
