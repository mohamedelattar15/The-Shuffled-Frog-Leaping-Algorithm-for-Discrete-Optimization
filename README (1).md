# Shuffled Frog-Leaping Algorithm (SFLA)

Implémentation modulaire du **Shuffled Frog-Leaping Algorithm**, une méta-heuristique mémétique pour l'optimisation combinatoire/discrète, combinant les principes du **Particle Swarm Optimization (PSO)** pour la recherche locale guidée et du **Shuffled Complex Evolution (SCE)** pour l'exploration globale structurée.

> Référence : Eusuff, M., Lansey, K., & Pasha, F. (2006). *Shuffled frog-leaping algorithm: a memetic meta-heuristic for discrete optimization.* Engineering Optimization, 38(2), 129–154.

---

## Structure du projet

```
sfla_project/
│
├── config.py                  # Paramètres de l'algorithme (m, n, q, N, Smax...)
├── main.py                    # Point d'entrée
│
├── sfla/
│   ├── __init__.py
│   ├── frog.py                # Représentation d'une grenouille
│   ├── population.py          # Génération et tri de la population
│   ├── memeplex.py            # Partition en memeplexes
│   ├── selection.py           # Sélection du sous-memeplex
│   ├── local_search.py        # Saut de grenouille (recherche locale)
│   ├── censorship.py          # Mécanisme de censure
│   ├── shuffle.py             # Brassage global
│   ├── algorithm.py           # Boucle principale de l'algorithme
│   └── utils.py                # Fonctions transverses
│
├── problems/
│   ├── __init__.py
│   ├── base_problem.py        # Interface commune à tous les problèmes
│   ├── dejong_functions.py    # Fn1 à Fn5 de DeJong
│   ├── gear_problem.py        # Problème d'engrenage
│   ├── cutting_stock.py       # Découpe de planches
│   ├── tsp_problem.py         # Voyageur de commerce
│   └── trim_loss.py           # Perte de matière (trim loss)
│
├── tests/
│   ├── test_frog.py
│   ├── test_population.py
│   ├── test_memeplex.py
│   ├── test_selection.py
│   ├── test_local_search.py
│   ├── test_censorship.py
│   ├── test_shuffle.py
│   ├── test_algorithm.py
│   └── test_problems.py
│
├── benchmarks/
│   ├── compare_sfla_ga.py     # Comparaison SFLA vs GA
│   └── results/
│
└── results/                   # Sorties : logs, courbes de convergence
```

---

## Description des fichiers

### `config.py`
Centralise tous les paramètres réglables : `m` (nombre de memeplexes), `n` (grenouilles par memeplex), `q` (taille du sous-memeplex), `N` (cycles locaux avant brassage), `Smax` (pas maximal), critère d'arrêt, graine aléatoire, nom du problème à résoudre. C'est le seul fichier à modifier pour lancer un nouvel essai.

### `main.py`
Point d'entrée du programme. Lit la configuration, sélectionne le problème dans `problems/`, instancie l'algorithme depuis `sfla/algorithm.py`, lance l'optimisation et affiche/sauvegarde le résultat final (meilleure solution, valeur de la fonction, nombre d'évaluations).

### `sfla/frog.py`
Définit une grenouille : sa position (le mème/memotype), sa valeur de performance, et les méthodes de comparaison entre grenouilles (meilleure/pire).

### `sfla/population.py`
Génère la population initiale aléatoire dans l'espace faisable (étape 1 de l'algorithme global), trie les grenouilles par performance décroissante (étape 2), et maintient la meilleure position globale `PX`.

### `sfla/memeplex.py`
Partitionne la population triée en `m` memeplexes selon le schéma cyclique décrit dans l'article (étape 3), et structure les `n` grenouilles d'un memeplex avec leur tri interne.

### `sfla/selection.py`
Construit le sous-memeplex : tirage de `q` grenouilles selon la distribution triangulaire de probabilité (les meilleures ont plus de chances d'être choisies), identification du meilleur (`PB`) et du pire (`PW`) élément du sous-groupe.

### `sfla/local_search.py`
Implémente le « saut de grenouille » proprement dit : calcul du pas `S` en direction de `PB`, puis en direction de `PX` si la première tentative échoue, mise à jour de la position, vérification de faisabilité et comparaison de performance avant/après le saut.

### `sfla/censorship.py`
Mécanisme de censure : génère une nouvelle grenouille aléatoire faisable lorsque le saut local échoue, pour éviter que l'algorithme reste bloqué.

### `sfla/shuffle.py`
Fusionne tous les memeplexes en une seule population, retrie globalement et met à jour `PX` (étape 5 du processus global).

### `sfla/algorithm.py`
Orchestrateur principal de l'algorithme : boucle globale complète (initialisation → génération de la population → partition → évolution locale de chaque memeplex → brassage → test de convergence), avec journalisation du nombre d'évaluations et de la courbe de convergence.

### `sfla/utils.py`
Fonctions transverses : génération de nombres aléatoires, arrondi/limitation aux bornes entières, gestion de la graine aléatoire.

### `problems/base_problem.py`
Interface commune que tout problème doit respecter : bornes des variables, dimension, fonction d'évaluation, vérification de faisabilité, valeur optimale connue (utile pour les tests). Ajouter un nouveau problème consiste à créer un seul fichier qui implémente cette interface, sans toucher au dossier `sfla/`.

### `problems/*.py`
Une implémentation par problème de test issu de l'article : fonctions de DeJong (Fn1 à Fn5), problème d'engrenage, découpe de planches, voyageur de commerce, trim loss.

### `tests/`
Un fichier de test par module source. Vérifie isolément chaque brique : respect des bornes par la population, exactitude du schéma de partition cyclique, comportement de la sélection triangulaire, respect de `Smax` dans le calcul du pas, déclenchement correct de la censure, et un test de bout en bout confirmant que l'algorithme retrouve l'optimum connu sur une fonction simple (Fn1 par exemple).

### `benchmarks/compare_sfla_ga.py`
Script exécutant plusieurs essais SFLA face à un algorithme génétique de référence, reproduisant le type de comparaison de la Figure 5 de l'article (nombre moyen d'évaluations pour atteindre l'optimum, taux de succès).

### `results/`
Dossier de sortie (pas de code) : courbes de convergence, journaux d'exécution, éventuellement des instantanés de population pour visualiser le comportement de l'algorithme au fil des cycles.

---

## Paramètres de l'algorithme

| Paramètre | Description | Plage recommandée |
|---|---|---|
| `m` | Nombre de memeplexes | 100 – 150 |
| `n` | Grenouilles par memeplex | 30 – 100 |
| `q` | Taille du sous-memeplex | 20 |
| `N` | Cycles d'évolution entre deux brassages | 20 – 30 |
| `Smax` | Pas maximal autorisé | 100 % de la plage de la variable |

*Ces valeurs sont des points de départ issus des expériences de l'article ; la sélection optimale reste dépendante du problème traité.*

---

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python main.py
```

Modifier `config.py` pour changer le problème à résoudre ou les paramètres de l'algorithme.

## Tests

```bash
pytest tests/
```

## Licence

À définir.
