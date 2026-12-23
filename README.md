# Analyse et prédiction du succès des missions spatiales

Projet de machine learning : explorer l’historique des lancements spatiaux et prédire le succès ou l’échec d’une mission.

## Contenu

- `space_missions.ipynb` : analyse exploratoire et modélisation
- `space_missions.csv` : données des lancements

Colonnes utilisées par le modèle amélioré : `Company`, `Location`, `Date`, `Rocket`, `MissionStatus`.

## Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook space_missions.ipynb
```

`TunedThresholdClassifierCV` (essai facultatif sur le seuil) demande scikit-learn 1.5 ou plus.

## Démarche

1. **Exploration** : entreprises les plus actives, pays de lancement, évolution par année, statuts des missions.
2. **Préparation** : conversion des dates et tri chronologique. Seul `Success` compte comme une réussite.
3. **Variables** : entreprise, pays, fusée, année, mois, nombre de lancements et taux de succès passés (entreprise, fusée, site), délais depuis le lancement précédent (fusée, site).
4. **Modèles** : régression logistique et Random Forest, avec pondération des classes.
5. **Évaluation** : validation croisée temporelle (`TimeSeriesSplit`, 5 découpages). L’entraînement précède toujours le test.

## Résultats

| Modèle | Balanced accuracy | AUC |
|---|---|---|
| Régression logistique | 0,516 | 0,598 |
| Random Forest | 0,602 | 0,698 |
| Random Forest + délais | 0,613 | 0,706 |

Le Random Forest avec délais obtient les meilleurs scores, mais l’écart avec la version sans délais est faible.

Le premier modèle (arbre de décision) affichait environ 90 % d’accuracy. C’était trompeur : répondre toujours « Succès » donne le même score.

## Limites

- Les échecs sont rares, donc difficiles à apprendre.
- Le modèle n’est pas assez fiable pour prédire un échec en conditions réelles.
- Les données ne contiennent pas certains facteurs potentiellement utiles, comme la météo au lancement.

## Pistes d’amélioration

- Ajouter des données (météo, type d’orbite, numéro de vol du lanceur).
- Tester le réglage du seuil de décision.
