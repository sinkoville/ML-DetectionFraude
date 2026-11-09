# ML-DetectionFraude
## Détection de transactions bancaires frauduleuses par Machine Learning

### 1. Présentation du projet

Ce projet consiste à développer et évaluer un système de détection de transactions bancaires frauduleuses à partir de techniques de Machine Learning.

L'objectif est de construire un modèle capable d'identifier les transactions suspectes tout en maîtrisant le nombre de fausses alertes.

Le projet couvre les différentes étapes du cycle de vie d'un modèle ML : exploration des données, nettoyage, préparation, entraînement, optimisation du seuil de décision, évaluation, tests et intégration continue.

### 2. Objectifs

- Explorer et comprendre les données bancaires.
- Identifier et traiter les doublons.
- Préparer les données pour l'apprentissage.
- Comparer plusieurs algorithmes de classification.
- Optimiser le seuil de décision en tenant compte du déséquilibre des classes.
- Évaluer les performances sur un jeu de test indépendant.
- Vérifier la fiabilité technique du modèle.
- Automatiser les tests avec GitHub Actions.

### 3. Jeu de données

Le projet utilise le jeu de données Credit Card Fraud Detection.

Caractéristiques :
- 284 807 transactions initiales.
- 31 variables : Time, V1 à V28, Amount et Class.
- 492 transactions frauduleuses initialement.
- Classe 0 : transaction normale.
- Classe 1 : transaction frauduleuse.

Après suppression des doublons exacts :
- 283 726 transactions conservées.
- 473 transactions frauduleuses.
- 283 253 transactions normales.

La variable cible présente un fort déséquilibre : les fraudes représentent environ 0,167 % des transactions nettoyées.

### 4. Méthodologie

Le projet suit les étapes suivantes :

1. Exploration et analyse descriptive des données.
2. Détection et suppression des doublons exacts.
3. Analyse exploratoire et visualisations.
4. Découpage stratifié des données :
   - 70 % pour l'entraînement ;
   - 15 % pour la validation ;
   - 15 % pour le test.
5. Entraînement de deux modèles :
   - Régression logistique ;
   - Arbre de décision.
6. Comparaison des performances.
7. Optimisation du seuil de décision sur le jeu de validation.
8. Évaluation finale sur le jeu de test.
9. Tests techniques et automatisation avec GitHub Actions.

### 5. Résultats du modèle

La régression logistique a été retenue pour son meilleur pouvoir de discrimination global.

Résultats obtenus sur le jeu de test, avec le seuil optimisé sur la validation :

| Indicateur | Résultat |
|---|---:|
| Seuil de décision | 0,999993 |
| Précision (Precision) | 76,39 % |
| Rappel (Recall) | 77,46 % |
| F2-score | 77,25 % |
| Average Precision | 68,11 % |
| ROC-AUC | 96,08 % |
| Exactitude (Accuracy) | 99,92 % |

Matrice de confusion sur le jeu de test :

- Vrais négatifs (TN) : 42 471
- Faux positifs (FP) : 17
- Faux négatifs (FN) : 16
- Vrais positifs (TP) : 55

L'exactitude doit être interprétée avec prudence en raison du fort déséquilibre des classes. La précision, le rappel et le F2-score sont plus pertinents pour apprécier la détection des fraudes.

Le seuil optimisé constitue un compromis entre la détection des fraudes et la limitation des fausses alertes. Il devra être réévalué selon les coûts métier associés aux fraudes manquées et aux alertes injustifiées.

### 6. Architecture du projet

```text
ML-DetectionFraude/
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── models/
│   ├── logistic_regression.joblib
│   └── decision_tree.joblib
├── notebooks/
├── reports/
│   ├── best_threshold.json
│   └── figures/
├── src/
│   ├── exploration.py
│   ├── nettoyage.py
│   ├── eda.py
│   ├── split_data.py
│   ├── train_models.py
│   ├── optimisation_seuil.py
│   ├── evaluation_finale.py
│   └── robustesse.py
├── tests/
│   └── test_model.py
├── .github/
│   └── workflows/
│       └── tests.yml
├── requirements.txt
└── README.md
