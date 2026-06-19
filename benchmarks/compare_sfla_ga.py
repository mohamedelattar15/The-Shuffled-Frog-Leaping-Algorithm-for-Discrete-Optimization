"""
Benchmark de comparaison SFLA vs GA.

Reproduit le type de comparaison de l'article de Eusuff et al. (2006) :
nombre d'évaluations et taux de succès pour chaque problème.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
import numpy as np
from dataclasses import dataclass

from config import SFLAConfig
from sfla.algorithm import SFLA


@dataclass
class BenchmarkResult:
    """Résultat d'un benchmark sur un problème."""
    problem_name: str
    n_runs: int
    n_success: int
    success_rate: float
    avg_evaluations: float
    min_evaluations: int
    max_evaluations: int
    avg_fitness: float
    best_fitness: float
    avg_runtime: float


# Liste des problèmes à tester avec leurs paramètres (basés sur l'article)
BENCHMARK_PROBLEMS = [
    {
        "name": "Fn1",
        "module": "problems.dejong_functions",
        "func": "fn1_evaluate",
        "lower": "FN1_LOWER",
        "upper": "FN1_UPPER",
        "optimal": "FN1_OPTIMAL_VALUE",
        "config": SFLAConfig(m=30, n=20, q=10, N=15, Smax=1.0, max_evaluations=20000, tolerance=1e-4, verbose=False),
    },
    {
        "name": "Fn2",
        "module": "problems.dejong_functions",
        "func": "fn2_evaluate",
        "lower": "FN2_LOWER",
        "upper": "FN2_UPPER",
        "optimal": "FN2_OPTIMAL_VALUE",
        "config": SFLAConfig(m=30, n=20, q=10, N=15, Smax=1.0, max_evaluations=20000, tolerance=1e-4, verbose=False),
    },
    {
        "name": "Fn5",
        "module": "problems.dejong_functions",
        "func": "fn5_evaluate",
        "lower": "FN5_LOWER",
        "upper": "FN5_UPPER",
        "optimal": "FN5_OPTIMAL_VALUE",
        "config": SFLAConfig(m=30, n=20, q=10, N=15, Smax=1.0, max_evaluations=20000, tolerance=1e-3, verbose=False),
    },
    {
        "name": "Gear",
        "module": "problems.gear_problem",
        "func": "evaluate",
        "lower": "LOWER",
        "upper": "UPPER",
        "optimal": "OPTIMAL_VALUE",
        # L'article : m=100 pour meilleur taux sur Gear
        "config": SFLAConfig(m=50, n=30, q=15, N=20, Smax=1.0, max_evaluations=50000, tolerance=1e-4, verbose=False),
    },
    {
        "name": "CuttingStock",
        "module": "problems.cutting_stock",
        "func": "evaluate",
        "lower": "LOWER",
        "upper": "UPPER",
        "optimal": "OPTIMAL_VALUE",
        # L'article : m=100, n=30-300 pour CuttingStock
        # Smax réduit pour permettre l'ajustement fin
        "config": SFLAConfig(m=100, n=50, q=20, N=25, Smax=0.3, max_evaluations=100000, tolerance=1e-4, verbose=False),
    },
    {
        "name": "TSP",
        "module": "problems.tsp_problem",
        "func": "evaluate",
        "lower": "LOWER",
        "upper": "UPPER",
        "optimal": "OPTIMAL_VALUE",
        # L'article : m=100, n=70-300 pour TSP
        "config": SFLAConfig(m=50, n=30, q=15, N=20, Smax=1.0, max_evaluations=50000, tolerance=1e-4, verbose=False),
    },
]


def _import_problem(prob_def: dict):
    """Importe un problème depuis sa définition."""
    import importlib
    module = importlib.import_module(prob_def["module"])
    evaluate = getattr(module, prob_def["func"])
    lower = getattr(module, prob_def["lower"])
    upper = getattr(module, prob_def["upper"])
    optimal = getattr(module, prob_def["optimal"])
    return evaluate, lower, upper, optimal


def run_benchmark(n_runs: int = 10, seed_start: int = 1) -> list[BenchmarkResult]:
    """Exécute le benchmark sur tous les problèmes.

    Args:
        n_runs: Nombre d'exécutions par problème.
        seed_start: Graine de départ.

    Returns:
        Liste des résultats par problème.
    """
    results: list[BenchmarkResult] = []

    for prob_def in BENCHMARK_PROBLEMS:
        name = prob_def["name"]
        config = prob_def["config"]
        evaluate, lower, upper, optimal = _import_problem(prob_def)

        print(f"\n{'='*60}")
        print(f"  Benchmark : {name}")
        print(f"  Runs : {n_runs}")
        print(f"  Optimum : {optimal}")
        print(f"{'='*60}")

        n_success = 0
        evaluations_list: list[int] = []
        fitness_list: list[float] = []
        runtime_list: list[float] = []

        for run in range(n_runs):
            config.seed = seed_start + run
            sfla = SFLA(config, evaluate, lower, upper)
            best = sfla.run()

            fitness_list.append(best.fitness)
            evaluations_list.append(sfla.n_evaluations)
            runtime_list.append(sfla.runtime)

            is_success = abs(best.fitness - optimal) < config.tolerance
            if is_success:
                n_success += 1

            status = "✓" if is_success else "✗"
            print(f"    Run {run+1:2d}/{n_runs} {status} | "
                  f"f={best.fitness:.6e} | éval={sfla.n_evaluations:5d} | "
                  f"temps={sfla.runtime:.2f}s")

        success_rate = 100.0 * n_success / n_runs
        result = BenchmarkResult(
            problem_name=name,
            n_runs=n_runs,
            n_success=n_success,
            success_rate=success_rate,
            avg_evaluations=np.mean(evaluations_list),
            min_evaluations=min(evaluations_list),
            max_evaluations=max(evaluations_list),
            avg_fitness=np.mean(fitness_list),
            best_fitness=min(fitness_list),
            avg_runtime=np.mean(runtime_list),
        )
        results.append(result)

    return results


def display_results(results: list[BenchmarkResult]):
    """Affiche les résultats du benchmark sous forme de tableau."""
    print("\n\n")
    print("=" * 90)
    print("  RÉSULTATS DU BENCHMARK SFLA")
    print("=" * 90)
    print(f"{'Problème':<15} {'Succès':<10} {'Taux':<10} {'Moy éval':<12} "
          f"{'Min éval':<10} {'Max éval':<10} {'Meilleure f':<15} {'Temps':<8}")
    print("-" * 90)

    for r in results:
        print(f"{r.problem_name:<15} {r.n_success}/{r.n_runs:<5} "
              f"{r.success_rate:<9.1f}% "
              f"{r.avg_evaluations:<12.1f} "
              f"{r.min_evaluations:<10} "
              f"{r.max_evaluations:<10} "
              f"{r.best_fitness:<15.6e} "
              f"{r.avg_runtime:<8.2f}s")

    print("=" * 90)

    # Résumé
    n_total = sum(r.n_runs for r in results)
    n_success_total = sum(r.n_success for r in results)
    print(f"\n  Total : {n_success_total}/{n_total} runs réussis "
          f"({100.0 * n_success_total / n_total:.1f}%)")


def save_results(results: list[BenchmarkResult], output_dir: str = "results"):
    """Sauvegarde les résultats dans un fichier."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"benchmark_{timestamp}.txt")

    with open(filename, "w") as f:
        f.write("BENCHMARK SFLA\n")
        f.write("=" * 60 + "\n")
        f.write(f"Date : {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"{'Problème':<15} {'Succès':<10} {'Taux':<10} {'Moy éval':<12} "
                f"{'Min éval':<10} {'Max éval':<10} {'Meilleure f':<15}\n")
        f.write("-" * 72 + "\n")

        for r in results:
            f.write(f"{r.problem_name:<15} {r.n_success}/{r.n_runs:<5} "
                    f"{r.success_rate:<9.1f}% "
                    f"{r.avg_evaluations:<12.1f} "
                    f"{r.min_evaluations:<10} "
                    f"{r.max_evaluations:<10} "
                    f"{r.best_fitness:<15.6e}\n")

        n_total = sum(r.n_runs for r in results)
        n_success_total = sum(r.n_success for r in results)
        f.write(f"\nTotal : {n_success_total}/{n_total} "
                f"({100.0 * n_success_total / n_total:.1f}%)\n")

    print(f"\n  Résultats sauvegardés : {filename}")


def main():
    """Point d'entrée du benchmark."""
    print("=" * 60)
    print("  SFLA BENCHMARK")
    print("  Comparaison multi-problèmes")
    print("=" * 60)

    results = run_benchmark(n_runs=10)
    display_results(results)
    save_results(results)


if __name__ == "__main__":
    main()
