# Data Card — PaySim (FinancialGuard)

*Ce document est mis à jour automatiquement par le pipeline (section "Statistiques mesurées"). Ne pas y écrire de chiffre à la main.*

## Provenance

- Source : [Kaggle — ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1)
- Nature : jeu **synthétique**, généré par le simulateur PaySim à partir de comportements calibrés sur des journaux réels de mobile money — ce n'est pas un export de transactions bancaires réelles anonymisées.
- Provenance exacte (empreinte, date, taille) : voir `data/raw/manifest.json`, généré par `scripts/register_raw_data.py`.

## Schéma

| Champ | Type | Description |
|---|---|---|
| `step` | entier | heure simulée (1 = première heure) |
| `type` | catégorie | PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT |
| `amount` | float | montant de l'opération |
| `nameOrig` / `nameDest` | chaîne | identifiants de compte (hachés à l'affichage) |
| `oldbalanceOrg` / `newbalanceOrig` | float | soldes du compte émetteur |
| `oldbalanceDest` / `newbalanceDest` | float | soldes du compte destinataire |
| `isFraud` | booléen | cible de fraude simulée |
| `isFlaggedFraud` | booléen | indicateur d'une règle du simulateur (exclu des features) |

## Statistiques mesurées

*(remplies par le pipeline — `reports/data_profile.json`)*

- Nombre de lignes : `6 362 620` (source : `reports/data_profile.json`, `input_rows`)
- Répartition par type : CASH_OUT `2 237 500` (35,2 %), PAYMENT `2 151 495` (33,8 %), CASH_IN `1 399 284` (22,0 %), TRANSFER `532 909` (8,4 %), DEBIT `41 432` (0,7 %)
- Taux de fraude : `8 213` transactions frauduleuses sur `6 362 620` (`0,129 %`) ; `isFlaggedFraud` = 1 sur seulement `16` lignes (indicateur du simulateur, très partiel — voir `docs/model-card.md`)
- Taux de conformité des soldes par type (source : `data/gold/hourly_channel_metrics.parquet`, moyenne pondérée par le volume) :

  | Type | Conformité solde origine (`BALANCE_001`) | Conformité solde destination suivi (`BALANCE_002`) |
  |---|---|---|
  | CASH_IN | 92,8 % | 70,5 % |
  | CASH_OUT | 11,0 % | 77,4 % |
  | DEBIT | 69,9 % | 76,8 % |
  | PAYMENT | 45,8 % | n/a (aucun compte destinataire suivi pour ce type) |
  | TRANSFER | 4,5 % | 78,0 % |

  Ces taux de non-conformité élevés sont attendus dans PaySim (voir `reports/run_manifest.json`, `rule_failure_summary` — `BALANCE_001` en échec sur 59,4 % des lignes, `BALANCE_002` sur 24,7 % des comptes suivis) : ce sont des `WARNING`, pas des `ERROR` — les lignes correspondantes restent en Silver et sont exposées aux modèles via les colonnes `origin_balance_gap` / `dest_balance_gap`, jamais silencieusement corrigées.

## Limites

- Jeu synthétique : les typologies de fraude simulées ne couvrent pas toutes les fraudes réelles (voir `docs/business-context.md` pour les typologies réelles observées en Afrique — SIM swap, fraude agent, ingénierie sociale — non représentées telles quelles dans PaySim).
- Devise non spécifiée nativement en FCFA.
- Un seul mois simulé (`step` couvre 744 heures ≈ 31 jours).

## Licence

Licence à confirmer avant toute redistribution du fichier brut (voir `manifest.json`). Le fichier brut n'est jamais commité dans ce dépôt.
