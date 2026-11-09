# Plan de test et de qualification
## Projet : ML-DetectionFraude

### 1. Objectif

Ce plan définit les vérifications nécessaires pour évaluer la
qualité, la fiabilité et la reproductibilité de notre solution
de détection des transactions frauduleuses.

L'objectif est de s'assurer que le modèle ne se limite pas à
produire des prédictions, mais qu'il fonctionne correctement
dans les conditions prévues et que ses résultats peuvent être
expliqués et reproduits.

### 2. Périmètre des tests

Les tests couvrent :

- la qualité et la structure des données ;
- la préparation et la séparation des données ;
- le chargement des modèles entraînés ;
- la validité des prédictions ;
- la reproductibilité des résultats ;
- l'évaluation des performances ;
- la robustesse du modèle ;
- la non-régression ;
- l'intégration continue avec GitHub Actions.

### 3. Principaux risques identifiés

| ID | Risque | Conséquence |
|---|---|---|
| R01 | Données manquantes ou incorrectes | Prédictions erronées |
| R02 | Déséquilibre des classes | Fraudes insuffisamment détectées |
| R03 | Fuite de données entre apprentissage et test | Performances artificiellement élevées |
| R04 | Mauvais choix du seuil | Trop de fausses alertes ou de fraudes manquées |
| R05 | Résultats non reproductibles | Difficulté à vérifier le modèle |
| R06 | Modification du code sans contrôle | Régression fonctionnelle |
| R07 | Échec de l'intégration continue | Défaut non détecté avant livraison |

### 4. Cas de test et critères d'acceptation

| ID | Vérification | Résultat attendu | Critère d'acceptation |
|---|---|---|---|
| T01 | Structure des données | 30 variables explicatives et une cible | Structure conforme |
| T02 | Qualité des données | Absence de valeurs manquantes et de doublons après nettoyage | Aucun élément non conforme |
| T03 | Séparation des données | Ensembles train, validation et test distincts | Aucun chevauchement |
| T04 | Chargement du modèle | Modèle disponible et chargeable | Chargement sans erreur |
| T05 | Format des prédictions | Probabilités comprises entre 0 et 1 | Toutes les valeurs sont finies et valides |
| T06 | Reproductibilité | Même entrée, mêmes prédictions | Résultats identiques |
| T07 | Évaluation finale | Mesures calculées sur le jeu de test | Precision, Recall, F2, AP et ROC-AUC disponibles |
| T08 | Robustesse | Le modèle accepte les données de test prévues | Aucune erreur technique |
| T09 | Non-régression | Les résultats de référence restent comparables | Toute variation importante est analysée |
| T10 | Intégration continue | Les tests automatisés s'exécutent sur GitHub | Workflow terminé avec succès |

### 5. Stratégie de test

Les vérifications sont organisées en plusieurs niveaux :

- Tests de données : contrôle de la qualité et de la structure.
- Tests unitaires : vérification des fonctions et composants critiques.
- Tests d'intégration : vérification du fonctionnement du modèle
  avec les données attendues.
- Tests de robustesse : observation du comportement face à des
  variations raisonnables des entrées.
- Tests de non-régression : comparaison avec les résultats de référence.
- Tests automatisés : exécution des tests dans GitHub Actions.

### 6. Environnement

- Système : Ubuntu sous WSL
- Langage : Python 3.12
- Bibliothèques : Pandas, NumPy, Scikit-learn, Joblib et Pytest
- Gestion de versions : Git et GitHub
- Intégration continue : GitHub Actions

### 7. Limites et conditions de qualification

Les performances du modèle sont évaluées sur un jeu de test
qui n'a pas servi à l'apprentissage ni au choix du seuil.

Les critères de performance métier, notamment le nombre maximal
de fausses alertes et le coût des fraudes non détectées, devront
être validés par le responsable métier avant toute mise en production.

La réussite des tests techniques ne constitue donc pas, à elle seule,
une autorisation de mise en production.

### 8. Conclusion

Ce plan constitue le référentiel des vérifications réalisées
sur le projet ML-DetectionFraude. Les résultats des tests,
les éventuelles anomalies et les limites constatées seront
documentés dans les rapports de qualification.
