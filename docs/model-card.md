# Model Card — FinancialGuard (détection de fraude)

*Rempli automatiquement à partir de `models/training_manifest.json` et `reports/latest_metrics.json`. Ne pas y écrire de chiffre à la main.*

1. **Finalité** : aide à la priorisation d'investigation de transactions suspectes ; ne bloque aucune transaction automatiquement.
2. **Population** : transactions synthétiques PaySim (mobile money simulé), un mois simulé.
3. **Cible** : `isFraud` (fraude simulée par PaySim).
4. **Variables exclues** : `isFraud`, `isFlaggedFraud`, `nameOrig`, `nameDest`, `transaction_fingerprint`.
5. **Protocole de split** : temporel sur `step` (60/20/20 train/val/test en fraction de *steps*, jamais aléatoire) — voir `reports/split_manifest.json`. Le volume de transactions par step étant très irrégulier dans PaySim, les fractions de LIGNES réalisées diffèrent fortement des fractions de temps visées (train ≈ 94,5 % des lignes, validation ≈ 3,5 %, test ≈ 2,0 % — 130 108 lignes dont 1 656 fraudes, un volume de test néanmoins suffisant pour une évaluation statistiquement significative).
6. **Modèles comparés** : régression logistique pondérée (baseline) vs XGBoost.
7. **Métriques** (test verrouillé, seuil figé par modèle — voir `reports/latest_metrics.json`) :

   | Métrique | Baseline (LogReg) | XGBoost |
   |---|---|---|
   | PR-AUC (average precision) | 0.9994 | 1.0000 |
   | ROC-AUC | 0.9998 | 1.0000 |
   | Recall (au seuil) | 0.9964 | 1.0000 |
   | Precision (au seuil) | 1.0000 | 1.0000 |
   | Precision@100 | 1.0000 | 1.0000 |
   | Brier score | 0.0001 | 0.0001 |
   | Coût total (test) | 6.00 | 0.00 |
   | Seuil retenu (validation) | 0.5923 | 0.4450 |

   Modèle gagnant sur la métrique primaire (`average_precision`, test) : **xgboost**.
8. **Calibration** : Brier score = 0.0001 (baseline) / 0.0001 (XGBoost) sur test — plus bas est meilleur ; aucune recalibration (ex. Platt/isotonic) appliquée au-delà de la sortie brute des modèles.
9. **Politique de seuil** : choisi sur validation par minimisation du coût métier (`coût_fraude_manquée × FN + coût_investigation × FP`), jamais optimisé sur le test.
10. **Limites** : jeu synthétique, une seule période simulée, pas de dérive temporelle multi-mois observable. Les scores quasi parfaits ci-dessus (PR-AUC/ROC-AUC ≈ 1.0) sont une caractéristique connue et documentée de PaySim, pas une performance attendue en production : dans ce simulateur, une fraude (TRANSFER/CASH_OUT) vide quasi systématiquement le compte d'origine (`oldbalanceOrg ≈ amount`, `newbalanceOrig ≈ 0`), un signal que capture directement la feature `origin_drained` — cette séparabilité quasi déterministe ne reflète pas la difficulté d'une détection de fraude réelle, où les signaux sont bien plus bruités. Ces chiffres mesurent donc la capacité du pipeline à apprendre le signal disponible, pas une performance transférable à un système bancaire réel.
11. **Usages interdits** : blocage automatique de transaction, décision bancaire réelle, usage sur des données personnelles réelles.
12. **Version** : `training_manifest.json` run_id=`866d9ad2-6267-4748-991b-16abac703c56`, entraîné le 2026-08-27T13:13:27+00:00, pipeline_version=0.1.0, seed=42.
