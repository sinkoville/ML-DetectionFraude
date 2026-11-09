# Rapport de robustesse et de non-régression
## Projet ML-DetectionFraude

### 1. Objectif

Cette vérification vise à s'assurer que le modèle conserve un
comportement technique cohérent et que les modifications du projet
ne dégradent pas silencieusement les résultats obtenus.

### 2. Contrôles techniques

La suite automatisée vérifie notamment :

- le respect du nombre de variables attendu ;
- le rejet des valeurs manquantes ;
- le rejet des valeurs infinies ;
- la validité des probabilités produites ;
- la reproductibilité des prédictions ;
- la cohérence des prédictions après rechargement du modèle ;
- l'acceptation d'une légère perturbation de la variable Amount.

Résultat : 16 tests automatisés réussis.

### 3. Résultats de référence du modèle

Le modèle retenu est la régression logistique.
Le seuil de décision a été sélectionné sur le jeu de validation,
puis appliqué au jeu de test indépendant.

| Indicateur | Résultat sur test |
|---|---:|
| Precision | 0.7639 |
| Recall | 0.7746 |
| F2-score | 0.7725 |
| Average Precision | 0.6811 |
| ROC-AUC | 0.9608 |
| Accuracy | 0.9992 |

Matrice de confusion :

- Vrais négatifs : 42 471
- Faux positifs : 17
- Faux négatifs : 16
- Vrais positifs : 55

Ces valeurs constituent la référence pour les évaluations ultérieures.

### 4. Analyse de non-régression

Les tests de reproductibilité et de rechargement confirment
que le modèle sauvegardé restitue les mêmes prédictions pour
les mêmes entrées.

Les résultats de référence devront être recalculés après toute
modification du modèle ou du pipeline, puis comparés aux valeurs
présentées dans ce rapport.

Toute dégradation devra être analysée avant validation d'une
nouvelle version.

### 5. Limites des contrôles

Le test de perturbation de 1 % sur Amount vérifie principalement
que le modèle continue à produire des probabilités valides.
Il ne démontre pas, à lui seul, la stabilité statistique des
prédictions face à cette perturbation.

La couverture globale mesurée par Pytest est de 15 %.
Les modules train_models.py et robustesse.py présentent
respectivement 73 % et 61 % de couverture. Plusieurs scripts
d'exploration et de préparation des données ne sont pas encore
couverts par les tests automatisés.

### 6. Conclusion

Les contrôles réalisés apportent des éléments favorables sur
la reproductibilité et le fonctionnement technique du modèle.
La qualification reste conditionnée à la surveillance des
performances, à l'analyse des évolutions et à la validation
des exigences métier avant toute mise en production.
