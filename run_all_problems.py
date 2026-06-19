"""
Lance l'algorithme SFLA sur tous les problèmes disponibles, un par un.
"""

import subprocess
import sys
import os

PROBLEMS = [
    "Fn1", "Fn2", "Fn3", "Fn4", "Fn5",
    "Gear", "CuttingStock", "TSP", "TrimLoss",
]

PYTHON = sys.executable
MAIN_SCRIPT = os.path.join(os.path.dirname(__file__), "main.py")


def main():
    print("=" * 60)
    print("  SFLA — Exécution sur TOUS les problèmes")
    print("=" * 60)

    for problem in PROBLEMS:
        print(f"\n{'─' * 60}")
        print(f"  ▶ Problème : {problem}")
        print(f"{'─' * 60}")

        env = os.environ.copy()
        env["SFLA_PROBLEM"] = problem

        result = subprocess.run(
            [PYTHON, MAIN_SCRIPT],
            env=env,
            capture_output=False,
        )

        if result.returncode != 0:
            print(f"  ✗ Erreur sur {problem} (code {result.returncode})")

    print(f"\n{'=' * 60}")
    print("  ✅ Tous les problèmes ont été exécutés !")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
