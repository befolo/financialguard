"""Modelisation de la fraude (split temporel, features, baseline, XGBoost, seuil, evaluation).

Sous-modules :
  split.py         Split temporel train/validation/test sur `step` (jamais aleatoire).
  features.py      Construction de la matrice de features (exclusions, encodage, is_high_amount).
  baseline.py      Regression logistique ponderee (modele de reference).
  train_xgboost.py XGBoost avec taille d'entrainement dynamique bornee par un budget de temps.
  threshold.py      Choix du seuil de decision par minimisation d'un cout metier, sur validation.
  evaluate.py       Metriques finales sur le test verrouille, comparaison baseline vs XGBoost.
"""
