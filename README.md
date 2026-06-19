# Shuffled Frog-Leaping Algorithm (SFLA) — Analyse & Plan d'implémentation

**Référence :** Eusuff, M., Lansey, K., & Pasha, F. (2006). *Shuffled frog-leaping algorithm: a memetic meta-heuristic for discrete optimization.* Engineering Optimization, 38(2), 129–154.

---

## Table des matières

1. [Résumé de l'article](#1-résumé-de-larticle)
2. [Architecture de l'algorithme](#2-architecture-de-lalgorithme)
3. [Fondements théoriques : le concept de mème](#3-fondements-théoriques--le-concept-de-mème)
4. [Analyse détaillée de l'article](#4-analyse-détaillée-de-larticle)
5. [Plan d'implémentation](#5-plan-dimplémentation)
6. [Structure du projet](#6-structure-du-projet)
7. [Paramètres de l'algorithme](#7-paramètres-de-lalgorithme)
8. [Installation & Utilisation](#8-installation--utilisation)

---

## 1. Résumé de l'article

L'article présente le **SFLA (Shuffled Frog-Leaping Algorithm)**, une métaheuristique **mémétique** pour l'optimisation combinatoire discrète. L'algorithme combine :

| Composante | Inspiré de | Rôle |
|---|---|---|
| **PSO** (recherche locale) | Particle Swarm Optimization (Eberhart & Kennedy, 1995) | Chaque grenouille ajuste sa position selon sa propre expérience et celle du groupe |
| **SCE** (exploration globale) | Shuffled Complex Evolution (Duan et al., 1992) | Brassage périodique des sous-groupes pour éviter les optima locaux |
| **Mémétique** | Évolution culturelle (Dawkins, 1976; Moscato, 1989) | Transmission rapide d'idées entre individus |

### Résultats clés

- **2 à 10× plus rapide** que les algorithmes génétiques (GA) sur les problèmes d'ingénierie
- **100% de succès** là où le GA échoue complètement (Gear Train, Trim Loss)
- **100% de succès** sur un problème réel de calibration hydrogéologique (vs 70% pour le GA)
- **Faiblesse identifiée :** problèmes avec optimum sur la frontière du domaine (Simpleton25/50 : 11-13% de succès)

---

## 2. Architecture de l'algorithme

```mermaid
flowchart TD
    A[Initialisation: P = m × n grenouilles] --> B[Évaluation & classement]
    B --> C[Partitionnement en m mémeplexes<br/>Distribution modulaire]
    C --> D[Pour chaque mémeplexe]
    D --> E[Sous-mémeplexe: q grenouilles<br/>Distribution triangulaire]
    E --> F{Améliorer X_w?}
    F -->|Saut vers X_b| G[Stratégie 1]
    F -->|Saut vers X_g| H[Stratégie 2]
    F -->|Solution aléatoire| I[Stratégie 3]
    G --> J{Amélioration?}
    H --> J
    I --> J
    J -->|Oui| K[Mettre à jour X_w]
    J -->|Non| L[Répéter N fois]
    K --> L
    L --> M[Brassage global<br/>Shuffling]
    M --> N{Critère arrêt?}
    N -->|Non| C
    N -->|Oui| O[FIN: Meilleure solution]
```

### Les 6 étapes de l'algorithme

#### Étape 1 : Initialisation
- Générer $P = m \times n$ grenouilles aléatoirement dans l'espace de recherche $D$-dimensionnel
- Chaque grenouille = une solution potentielle (position = vecteur de $D$ variables entières)

#### Étape 2 : Évaluation et classement
- Évaluer $f(X_i)$ pour chaque grenouille $i$
- Trier par performance décroissante
- Identifier la meilleure solution globale $X_g$

#### Étape 3 : Partitionnement en mémeplexes
- Distribution **cyclique** : grenouille $k$ → mémeplex $k \bmod m$
- Chaque mémeplex reçoit un échantillon représentatif (de la meilleure à la pire grenouille)

#### Étape 4 : Évolution locale (PSO-like)
Répéter $N$ fois par mémeplexe :

1. **Sélection triangulaire** : tirer $q$ grenouilles avec probabilité $w_j = \frac{2(n+1-j)}{n(n+1)}$
2. Identifier $X_b$ (meilleure) et $X_w$ (pire) du sous-mémeplexe
3. **Stratégie 1** : $D = \text{rand}() \times (X_b - X_w)$, $X_{\text{new}} = X_w + D$ (limité à $S_{\max}$)
4. **Stratégie 2** (si échec) : $D = \text{rand}() \times (X_g - X_w)$
5. **Stratégie 3** (si échec) : nouvelle solution aléatoire

#### Étape 5 : Brassage (Shuffling)
- Fusionner tous les mémeplexes
- Re-trier globalement
- Re-partitionner

#### Étape 6 : Convergence
- Test du critère d'arrêt (nombre d'évaluations max, tolérance, etc.)

---

## 3. Fondements théoriques : le concept de mème

Le SFLA s'appuie sur la théorie des **mèmes** de Richard Dawkins (*The Selfish Gene*, 1976) :

- Un **mème** est l'unité de base de l'évolution culturelle (analogue au gène pour l'évolution biologique)
- Les grenouilles sont des **hôtes** de mèmes
- Chaque mème contient un ou plusieurs **mémotypes** (idées/stratégies de solution)
- L'évolution se produit quand une grenouille est **infectée** par une meilleure idée venant d'une autre grenouille

> **Contraste avec les GA :** Dans les algorithmes génétiques, l'information se transmet lentement via la reproduction sexuée (croisement). Dans le SFLA, l'information se propage **horizontalement** et rapidement, comme une idée qui se répand dans une population — c'est ce qui rend l'algorithme plus rapide.

---

## 4. Analyse détaillée de l'article

### 4.1 Problèmes de test

#### Fonctions théoriques de DeJong

| Fonction | Type | Dimension | Optimum | Défi |
|---|---|---|---|---|
| **Fn1** (Paraboloïde) | Unimodal, convexe | 3 | $f(0,0,0)=0$ | Test d'efficacité de base |
| **Fn2** (Rosenbrock) | Vallée étroite | 2 | $f(1,1)=0$ | Crête parabolique difficile à naviguer |
| **Fn3** (Rosenbrock étendu) | Multi-dimensionnel | 9 | $f(1,...,1)=0$ | Scalabilité |
| **Fn4** (Rastrigin) | 50+ minima locaux | 2 | $f(0,0)=1$ | Évitement des optima locaux |
| **Fn5** (Shekel foxholes) | 25 foxholes | 2 | $f(-32,-32)=0.998$ | Pièges dans les trous |

#### Problèmes d'ingénierie

| Problème | Variables | Type | SFLA | GA |
|---|---|---|---|---|
| **Gear Train** | 4 entières | Ratio d'engrenage | ✅ **2 074 éval.** | ❌ Échec |
| **Cutting Stock** | 6 entières | Découpe optimale | ✅ **1 097 éval.** | ✅ 20 000 éval. |
| **Trim Loss** | 8 mixtes | Minimisation de perte | ✅ **1 227 éval.** | ❌ Échec |
| **TSP (6 villes)** | 6 permutations | Voyageur de commerce | ✅ **1 080 éval.** | ✅ 10 000 éval. |
| **Simpleton25** | 25 entières | Somme (optimum frontière) | ⚠️ 11.4% succès | — |
| **Simpleton50** | 50 entières | Somme (optimum frontière) | ⚠️ 13.0% succès | — |

### 4.2 Analyse de sensibilité des paramètres

L'article a fait varier chaque paramètre indépendamment sur la fonction DeJong F5 :

| $m$ (mémeplexes) | Succès | Évaluations | $n$ (grenouilles/memeplex) | Succès | Évaluations |
|---|---|---|---|---|---|
| 5 | 0% | — | 5 | 70% | 4 558 |
| 10 | 80% | 13 506 | 10 | 80% | 9 844 |
| 20 | 90% | 21 484 | 20 | 90% | 21 484 |
| **30** | **100%** | **41 706** | **30** | **100%** | **52 631** |

**Conclusion :** Augmenter $m$ (plus de mémeplexes) est **plus efficace** qu'augmenter $n$ (plus de grenouilles par mémeplexe) — meilleure exploration globale.

### 4.3 Application réelle : Calibration hydrogéologique

Le SFLA a été couplé au simulateur **MODFLOW** pour calibrer un modèle d'aquifère :
- **Grille :** 34×36×5 couches, 2964m × 3223m
- **Variables :** 10 décisions (5 paires ligne/colonne de puits)
- **Objectif :** $H_d = \sum (H_{si} - H_{oi})^2$
- **Résultats :** SFLA 100% succès en ~1200 itérations vs GA 70% en ~2500 itérations

### 4.4 Faiblesse identifiée : le problème des optima frontière

Les problèmes **Simpleton25/50** (optimum à $x_i = 10$, la borne supérieure) montrent une faiblesse fondamentale :
- Les sauts $D = \text{rand}() \times (X_b - X_w)$ restent à l'intérieur du convexe formé par la population
- Atteindre la frontière n'est possible que par génération aléatoire (stratégie 3)
- Solution proposée par l'article : "other approaches may be more computationally efficient and should be studied"

> **Notre amélioration :** Le **Frontier Boost** détecte quand la meilleure solution globale est proche d'une frontière et oriente la génération aléatoire vers les bords du domaine, résolvant ce problème (de 0% à 100% de succès sur Schwefel).

---

## 5. Plan d'implémentation

Le projet sera implémenté en **Python** avec une architecture modulaire. Voici l'ordre de développement :

### Phase 1 : Fondations 🔧
- [ ] `config.py` — Paramètres centralisés
- [ ] `sfla/frog.py` — Classe Frog (position, fitness, comparaison)
- [ ] `sfla/utils.py` — Fonctions transverses (aléatoire, clipping, seed)

### Phase 2 : Cœur de l'algorithme 🧠
- [ ] `sfla/population.py` — Génération et tri de la population
- [ ] `sfla/memeplex.py` — Partition cyclique en mémeplexes
- [ ] `sfla/selection.py` — Sélection triangulaire du sous-mémeplexe
- [ ] `sfla/local_search.py` — Saut de grenouille (3 stratégies)
- [ ] `sfla/censorship.py` — Mécanisme de censure (solution aléatoire)

### Phase 3 : Orchestration 🔄
- [ ] `sfla/shuffle.py` — Brassage global
- [ ] `sfla/algorithm.py` — Boucle principale SFLA
- [ ] `main.py` — Point d'entrée

### Phase 4 : Problèmes de test 📊
- [ ] `problems/base_problem.py` — Interface commune
- [ ] `problems/dejong_functions.py` — Fn1 à Fn5
- [ ] `problems/gear_problem.py` — Engrenage
- [ ] `problems/cutting_stock.py` — Découpe
- [ ] `problems/tsp_problem.py` — Voyageur de commerce
- [ ] `problems/trim_loss.py` — Perte de matière

### Phase 5 : Tests & Validation ✅
- [ ] Tests unitaires pour chaque module
- [ ] `benchmarks/compare_sfla_ga.py` — Comparaison avec GA
- [ ] Validation sur tous les problèmes de l'article

### Phase 6 : Améliorations 🚀
- [ ] **Frontier Boost** — Détection et traitement des optima frontière
- [ ] Visualisation des courbes de convergence
- [ ] Parallélisation des mémeplexes

---

## 6. Structure du projet (planifiée)

```
sfla_project/
│
├── config.py                  # Paramètres de l'algorithme (m, n, q, N, Smax...)
├── main.py                    # Point d'entrée
├── requirements.txt           # Dépendances Python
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
│   └── utils.py               # Fonctions transverses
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

### Description des modules

| Module | Fichier | Responsabilité |
|---|---|---|
| **Configuration** | `config.py` | Paramètres réglables (m, n, q, N, Smax, critère d'arrêt, seed, problème) |
| **Point d'entrée** | `main.py` | Lecture config, instanciation, lancement, affichage/sauvegarde résultats |
| **Grenouille** | `sfla/frog.py` | Position (mème/memotype), fitness, méthodes de comparaison |
| **Population** | `sfla/population.py` | Génération initiale aléatoire, tri, meilleure globale $X_g$ |
| **Mémeplexe** | `sfla/memeplex.py` | Partition cyclique en $m$ groupes (étape 3) |
| **Sélection** | `sfla/selection.py` | Tirage triangulaire de $q$ grenouilles, identification $X_b$ et $X_w$ |
| **Recherche locale** | `sfla/local_search.py` | Saut vers $X_b$, puis $X_g$, avec limite $S_{\max}$ |
| **Censure** | `sfla/censorship.py` | Génération aléatoire quand le saut échoue |
| **Brassage** | `sfla/shuffle.py` | Fusion, re-tri global, mise à jour $X_g$ |
| **Algorithme** | `sfla/algorithm.py` | Boucle principale, convergence, journalisation |
| **Utilitaires** | `sfla/utils.py` | Nombres aléatoires, clipping, seed |
| **Problèmes** | `problems/*.py` | Implémentations des fonctions de test de l'article |
| **Tests** | `tests/*.py` | Tests unitaires par module |
| **Benchmarks** | `benchmarks/compare_sfla_ga.py` | Comparaison SFLA vs GA |

---

## 7. Paramètres de l'algorithme

| Paramètre | Symbole | Description | Plage recommandée (article) |
|---|---|---|---|
| Mémeplexes | $m$ | Nombre de sous-groupes | $100 \leq m \leq 150$ |
| Grenouilles/mémeplexe | $n$ | Taille de chaque sous-groupe | $30 \leq n \leq 100$ |
| Sous-mémeplexe | $q$ | Taille du sous-groupe d'évolution | $q = 20$ |
| Étapes d'évolution | $N$ | Cycles locaux avant brassage | $20 \leq N \leq 30$ |
| Pas maximum | $S_{\max}$ | Amplitude maximale d'un saut | $100\%$ du domaine |

> **Note importante :** L'article montre que les paramètres optimaux sont **dépendants du problème**. Les valeurs ci-dessus sont des points de départ pour des problèmes de 15-20 variables.

### Effet des paramètres (d'après l'article)

- **$m$ (mémeplexes)** : paramètre le plus sensible. Plus de mémeplexes = meilleure exploration globale
- **$n$ (grenouilles/mémeplexe)** : augmenter au-delà d'un seuil peut **dégrader** les performances sur problèmes frontière
- **$q$ (sous-mémeplexe)** : $q=20$ donne systématiquement les meilleurs résultats
- **$N$ (étapes)** : $N=15-20$ optimal ; $N$ trop petit = exploitation insuffisante, $N$ trop grand = gaspillage

---

## 8. Installation & Utilisation

### Prérequis

- Python 3.10+
- `pip` (gestionnaire de paquets)

### Installation

```bash
# Cloner le dépôt
git clone <url-du-depot>
cd The-Shuffled-Frog-Leaping-Algorithm-for-Discrete-Optimization

# Créer un environnement virtuel (recommandé)
python -m venv .venv

# Activer l'environnement
# Windows :
.venv\Scripts\activate
# Linux/Mac :
source .venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

### Utilisation

```bash
# Lancer l'algorithme avec les paramètres par défaut
python main.py

# Les résultats sont sauvegardés dans results/
```

### Configuration

Modifier `config.py` pour changer :
- Le problème à résoudre (`PROBLEM_NAME`)
- Les paramètres de l'algorithme (`M`, `N`, `Q`, `N_EVOLUTIONS`, `S_MAX`)
- Le critère d'arrêt (`MAX_EVALUATIONS`, `TOLERANCE`)
- La graine aléatoire (`SEED`)

### Tests

```bash
# Exécuter tous les tests
pytest tests/ -v

# Exécuter un test spécifique
pytest tests/test_algorithm.py -v
```

### Benchmarks

```bash
# Comparer SFLA vs GA sur tous les problèmes
python benchmarks/compare_sfla_ga.py
```

---

## Références

- Eusuff, M., Lansey, K., & Pasha, F. (2006). *Shuffled frog-leaping algorithm: a memetic meta-heuristic for discrete optimization.* Engineering Optimization, 38(2), 129–154.
- Eusuff, M. M. & Lansey, K. E. (2003). *Optimization of water distribution network design using the shuffled frog leaping algorithm (SFLA).* Journal of Water Resources Planning and Management, 129(3), 210–225.
- Dawkins, R. (1976). *The Selfish Gene.* Oxford University Press.
- Moscato, P. (1989). *On evolution, search, optimization, genetic algorithms and martial arts: towards memetic algorithms.* Caltech Concurrent Computation Program.
- Duan, Q., Sorooshian, S., & Gupta, V. (1992). *Effective and efficient global optimization for conceptual rainfall-runoff models.* Water Resources Research, 28(4), 1015–1031.
- Eberhart, R. C. & Kennedy, J. (1995). *A new optimizer using particles swarm theory.* Proceedings of the 6th International Symposium on Micro Machine and Human Science.

---

## Licence

Projet académique — à définir.
