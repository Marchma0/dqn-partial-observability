# Projet PLDAC : DQN et mémoire

## Description

Ce projet explore l'utilisation de Deep Q-Networks (DQN) pour prédire la prochaine action à prendre dans un environnement partiellement observable. L'objectif principal est d'implémenter un agent capable de maintenir une mémoire des actions passées afin de mieux prédire les actions futures, même en l'absence d'une observation complète de l'état actuel. Cette approche vise à améliorer la prise de décision dans des environnements où toutes les informations nécessaires ne sont pas immédiatement accessibles.

Ce projet est réalisé dans le cadre de l'UE de Projet du Master 1 DAC (Sorbonne Université, 2024-2025) par **Alex Maloigne** et **Kamel Nehlil**, sous la supervision d'Olivier Sigaud. Les principales sources utilisées sont celles disponibles sur [osigaud.github.io](https://osigaud.github.io/).

## Objectifs et expériences
- Implémenter un agent DQN dans un environnement partiellement observable.
- Utiliser une mémoire pour stocker et exploiter les actions passées afin de prédire les actions futures.
- Tester et analyser les performances de l'agent sur différents environnements.
- Comparer l'impact de l'intégration de la mémoire sur la prise de décision de l'agent.

Les observations partielles et la mémoire sont obtenues avec des *wrappers* Gymnasium, définis dans les notebooks :

| Wrapper | Rôle |
|---|---|
| `FeatureFilterWrapper` | Retire des variables de l'observation (par exemple les vitesses) |
| `ObsTimeExtensionWrapper` | Ajoute l'observation précédente à l'observation courante (mémoire) |
| `ActionTimeExtensionWrapper` | Fait choisir à l'agent une suite de plusieurs actions d'un coup (*Action Wrapper*) |

## Résultats principaux

Détails et courbes : [docs/analyses/CartPole_v1.pdf](docs/analyses/CartPole_v1.pdf) et [docs/analyses/LunarLander.pdf](docs/analyses/LunarLander.pdf).

- **CartPole-v1 (sans les vitesses) :** sans mémoire, l'agent plafonne autour de 40/500. Garder en mémoire la valeur précédente de x aide un peu (100 à 250), garder θ ou x et θ permet d'atteindre 498 à 500/500 en moyenne. θ est l'information la plus utile, l'objectif étant de stabiliser le bâton.
- **LunarLander (sans les vitesses) :** la mémoire accélère la montée des Q-valeurs. L'*Action Wrapper* aide quand l'agent dispose de très peu d'informations, mais rend l'apprentissage instable quand il en a déjà beaucoup, et son coût augmente fortement avec le nombre d'actions regroupées.
- **PointMaze :** environnement de labyrinthe créé pour le projet (`src/PointMaze.py`), utilisé pour tester DQN et l'*Action Wrapper* dans un cadre plus simple.

## Structure du projet

```text
src/PointMaze.py          environnement PointMaze (grille avec murs, Gymnasium)
src/demo_map.py           démo : un agent aléatoire dans PointMaze, avec affichage
notebooks/                expériences DQN : CartPole_v1, LunarLander_v2, PointMaze
notebooks/graph.ipynb     courbes à partir des résultats enregistrés
notebooks/tutoriels/      notebooks du cours (BBRL, DQN) utilisés pour monter en compétence
results/data/             logs d'entraînement (TensorBoard et pickle), par environnement et par graine
results/graphs/           figures produites par graph.ipynb
docs/analyses/            analyses rédigées (CartPole, LunarLander)
docs/cr/                  comptes rendus hebdomadaires (avant et après chaque réunion)
```

## Technologies utilisées

- Python
- BBRL
- Gymnasium
- PyTorch
- NumPy
- Matplotlib

## Installation

```bash
git clone https://github.com/Marchma0/dqn-partial-observability.git
cd dqn-partial-observability
pip install -r requirements.txt
```

Les notebooks d'expériences installent eux-mêmes les dépendances BBRL avec `easypip` (pensé pour Google Colab).

## Utilisation

| Notebook | Contenu |
|---|---|
| `notebooks/CartPole_v1.ipynb` | DQN sur CartPole en observation partielle, avec et sans mémoire |
| `notebooks/LunarLander_v2.ipynb` | DQN sur LunarLander, mémoire et *Action Wrapper* |
| `notebooks/PointMaze.ipynb` | DQN sur l'environnement PointMaze |
| `notebooks/graph.ipynb` | Recharge `results/data/` et trace les courbes (moyenne, min et max des récompenses, Q-valeurs) |

Pour voir l'environnement PointMaze :

```bash
python src/demo_map.py
```

## Limites et améliorations possibles

- **Récompense de PointMaze :** dans `step`, la ligne `reward = 100 if terminated else -1` écrase les pénalités prévues juste avant (-1 contre un mur, -10 quand le temps est écoulé). La pénalité de -10 n'est donc jamais appliquée. Corriger ce point changerait l'environnement par rapport aux résultats enregistrés, il est seulement signalé ici.
- **PointMaze fixe :** le départ (5, 2) et l'arrivée (5, 8) sont toujours les mêmes ; la boucle de `reset` qui tire une nouvelle arrivée ne sert donc jamais. Des positions aléatoires testeraient mieux la généralisation.
- **Peu de graines :** 5 graines par configuration sur CartPole, mais seulement 2 utilisées dans les courbes LunarLander et une seule sur PointMaze ; les écarts sur ces deux environnements sont à prendre avec prudence.
- **Coût de l'*Action Wrapper* :** le nombre d'actions possibles est `n^k` pour `k` actions regroupées, ce qui devient vite très coûteux.
- **Sorties de notebooks :** une cellule de `PointMaze.ipynb` appelle `visualize`, qui n'existe pas dans la classe `DQN` (erreur visible dans les sorties).
- **Code dupliqué :** l'agent DQN et les wrappers sont recopiés dans chaque notebook ; ils pourraient être regroupés dans `src/`.
- **Environnement Colab :** les notebooks utilisent `easypip` pour installer leurs dépendances au lancement, pensé pour Colab plutôt que pour un environnement local.

## Corrections (2026)

- `graph.ipynb` : les chemins des résultats CartPole ne contenaient pas le dossier `cp_data/`, les courbes CartPole ne pouvaient pas être regénérées. Tous les chemins pointent maintenant vers `results/data/`.
- `PointMaze.ipynb` : ajout de `sys.path.append("../src")` pour que `from PointMaze import *` trouve le fichier.
