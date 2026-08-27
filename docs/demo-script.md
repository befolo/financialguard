# Script de démonstration orale (5 minutes) — FinancialGuard

## 0:00–0:30 — Contexte

« J'ai construit ce démonstrateur pour illustrer comment on peut ingérer,
qualifier et scorer plusieurs millions de transactions de mobile money. Les
données sont publiques et synthétiques — ce n'est pas un système bancaire
réel. »

## 0:30–2:15 — Parcours

1. Vue exécutive : volume réellement traité, montant analysé.
2. Qualité & gouvernance : entonnoir Bronze → Silver → Quarantaine.
3. Exploration des alertes : déplacer le curseur de seuil, observer le
   recalcul immédiat des alertes et de la charge d'investigation.
4. Ouvrir le détail d'une transaction et son explication.

Phrase clé : « Je sépare la qualité technique de la suspicion de fraude :
une anomalie de solde est un signal, pas une preuve. »

## 2:15–3:15 — Modèle

Page Performance : comparaison baseline/XGBoost, pourquoi le PR-AUC plutôt
que l'accuracy (classes déséquilibrées), comment le seuil est choisi par
coût métier.

## 3:15–4:00 — Simulation de lot

Générer 5000 transactions en direct, montrer le recalcul en quelques
secondes sans jamais réentraîner le modèle depuis l'interface.

## 4:00–5:00 — Conclusion

« Ce projet montre ma capacité à construire une chaîne de données auditable
de bout en bout : ingestion, qualité, modélisation, explication et
gouvernance — avec des limites explicitement documentées. »

## Questions probables

Voir le cahier des charges §9.2 pour les réponses type (pourquoi DuckDB,
pourquoi Polars, pourquoi pas l'accuracy, comment éviter la fuite de
données, comment sécuriser, comment passer en production).
