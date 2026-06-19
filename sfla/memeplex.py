"""
Partitionnement de la population en memeplexes (Étape 3).

La population triée est distribuée cycliquement dans m memeplexes.
Chaque memeplex reçoit un échantillon représentatif : des meilleures
aux moins bonnes grenouilles.
"""

from __future__ import annotations
from typing import Sequence

from sfla.frog import Frog


def partition_memeplexes(
    population: Sequence[Frog],
    m: int,
) -> list[list[Frog]]:
    """Partitionne la population triée en m memeplexes (Étape 3).

    Distribution cyclique : la grenouille d'indice k va dans le memeplex
    (k mod m). Ainsi chaque memeplex contient un mélange de bonnes et
    mauvaises solutions.

    Exemple avec P=12, m=4 :
        Memeplex 0 : grenouilles 0, 4, 8
        Memeplex 1 : grenouilles 1, 5, 9
        Memeplex 2 : grenouilles 2, 6, 10
        Memeplex 3 : grenouilles 3, 7, 11

    Args:
        population: Population triée par fitness croissante.
        m: Nombre de memeplexes.

    Returns:
        Liste de m memeplexes, chacun étant une liste de grenouilles.
    """
    memeplexes: list[list[Frog]] = [[] for _ in range(m)]
    for idx, frog in enumerate(population):
        memeplex_idx = idx % m
        memeplexes[memeplex_idx].append(frog)
    return memeplexes


def sort_memeplex(memeplex: list[Frog]) -> list[Frog]:
    """Trie un memeplex par fitness croissante.

    La meilleure grenouille du memeplex est en première position.

    Args:
        memeplex: Liste de grenouilles d'un memeplex.

    Returns:
        Memeplex trié par fitness croissante.
    """
    return sorted(memeplex)
