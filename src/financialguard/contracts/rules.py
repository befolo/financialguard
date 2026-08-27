"""Regles de qualite de donnees, vectorisees Polars (aucune boucle Python ligne a ligne
sauf le hachage SHA-256, documente ci-dessous comme point chaud).

Registre des regles :
  SCHEMA_001   ERROR    Colonnes attendues presentes (verifie une fois au niveau du
                        fichier par ingest.py -- structurel, pas ligne a ligne).
  SCHEMA_002   ERROR    Aucune valeur numerique/entiere non convertible (null issu
                        d'un echec de parsing CSV).
  DOMAIN_001   ERROR    amount > 0 et fini.
  DOMAIN_002   ERROR    type dans la liste des types connus (configs/base.yaml).
  DOMAIN_003   ERROR    step >= 1.
  IDENTITY_001 ERROR    nameOrig / nameDest non nuls et non vides.
  IDENTITY_002 WARNING  nameOrig != nameDest.
  BALANCE_001  WARNING  Coherence du solde origine (tolerance = max(0.01, amount*1e-9)).
  BALANCE_002  WARNING  Coherence du solde destination, uniquement pour les comptes
                        suivis (oldbalanceDest/newbalanceDest pas tous deux a zero).
  DUP_001      WARNING  Empreinte de transaction dupliquee dans le lot admissible
                        (calculee et deduplique en aval, dans data.route, selon
                        quality.duplicate_strategy).

Hypothese documentee sur BALANCE_002 : la consigne ne precise que la condition de
non-application (comptes marchands a solde nul non suivi) mais pas le signe attendu.
Par symetrie avec BALANCE_001 (dont le signe *est* impose), on applique la regle de
conservation du montant : la destination recoit +amount pour tous les types sauf
CASH_IN (ou elle est le pourvoyeur externe de cash, donc -amount), avec exactement
le meme couple (type, signe) inverse que pour l'origine.
"""

from __future__ import annotations

import hashlib

import polars as pl

RULE_REGISTRY: list[dict[str, str]] = [
    {"rule_id": "SCHEMA_001", "severity": "ERROR", "description": "Colonnes attendues presentes"},
    {"rule_id": "SCHEMA_002", "severity": "ERROR", "description": "Valeur numerique/entiere non convertible"},
    {"rule_id": "DOMAIN_001", "severity": "ERROR", "description": "amount doit etre > 0 et fini"},
    {"rule_id": "DOMAIN_002", "severity": "ERROR", "description": "type hors du referentiel connu"},
    {"rule_id": "DOMAIN_003", "severity": "ERROR", "description": "step doit etre >= 1"},
    {"rule_id": "IDENTITY_001", "severity": "ERROR", "description": "nameOrig/nameDest vide ou manquant"},
    {"rule_id": "IDENTITY_002", "severity": "WARNING", "description": "nameOrig identique a nameDest"},
    {"rule_id": "BALANCE_001", "severity": "WARNING", "description": "Solde origine incoherent (hors tolerance)"},
    {"rule_id": "BALANCE_002", "severity": "WARNING", "description": "Solde destination incoherent (hors tolerance, comptes suivis)"},
    {"rule_id": "DUP_001", "severity": "WARNING", "description": "Empreinte de transaction dupliquee dans le lot"},
]

# Regles ERROR evaluees ligne a ligne (SCHEMA_001 est un controle structurel fait a
# l'ingestion, il n'a pas de colonne dq_ per-row correspondante ici).
ERROR_RULES: list[tuple[str, str]] = [
    ("SCHEMA_002", "dq_schema_002_ok"),
    ("DOMAIN_001", "dq_domain_001_ok"),
    ("DOMAIN_002", "dq_domain_002_ok"),
    ("DOMAIN_003", "dq_domain_003_ok"),
    ("IDENTITY_001", "dq_identity_001_ok"),
]

_NUMERIC_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

FINGERPRINT_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


def _sha256_batch(values: pl.Series) -> pl.Series:
    """Point chaud documente : Polars n'expose pas de primitive de hachage
    cryptographique vectorisee (seulement `hash()`, non cryptographique). La
    concatenation des champs est faite en vectorise (pl.format), seul le SHA-256
    final est calcule par une boucle Python (hashlib) sur la colonne texte deja
    construite -- cout mesure et rapporte dans reports/run_manifest.json."""
    return pl.Series(
        name=values.name,
        values=[hashlib.sha256((v or "").encode("utf-8")).hexdigest() for v in values.to_list()],
        dtype=pl.Utf8,
    )


def add_transaction_fingerprint(df: pl.DataFrame) -> pl.DataFrame:
    fingerprint_source = pl.format(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}",
        *[pl.col(c) for c in FINGERPRINT_COLUMNS],
    )
    return (
        df.with_columns(fingerprint_source.alias("_fingerprint_source"))
        .with_columns(
            pl.col("_fingerprint_source")
            .map_batches(_sha256_batch, return_dtype=pl.Utf8)
            .alias("transaction_fingerprint")
        )
        .drop("_fingerprint_source")
    )


def evaluate_rules(df: pl.DataFrame, config: dict) -> pl.DataFrame:
    """Annote CHAQUE ligne du lot d'entree avec une colonne booleenne par regle
    (True = regle respectee) plus `transaction_fingerprint`. Ne filtre rien : le
    routage Silver/Quarantine est fait par `data.route.route_rows`."""
    quality_cfg = config["quality"]
    known_types = quality_cfg["known_types"]
    abs_tol = quality_cfg["absolute_balance_tolerance"]
    rel_tol = quality_cfg["relative_balance_tolerance"]

    tol = pl.max_horizontal(pl.lit(abs_tol), pl.col("amount") * rel_tol)

    expected_origin = (
        pl.when(pl.col("type") == "CASH_IN")
        .then(pl.col("oldbalanceOrg") + pl.col("amount"))
        .otherwise(pl.col("oldbalanceOrg") - pl.col("amount"))
    )
    origin_gap = pl.col("newbalanceOrig") - expected_origin

    dest_tracked = ~((pl.col("oldbalanceDest") == 0) & (pl.col("newbalanceDest") == 0))
    expected_dest = (
        pl.when(pl.col("type") == "CASH_IN")
        .then(pl.col("oldbalanceDest") - pl.col("amount"))
        .otherwise(pl.col("oldbalanceDest") + pl.col("amount"))
    )
    dest_gap = pl.col("newbalanceDest") - expected_dest

    df = df.with_columns(
        pl.lit(True).alias("dq_schema_001_ok"),
        pl.all_horizontal([pl.col(c).is_not_null() for c in _NUMERIC_COLUMNS]).alias("dq_schema_002_ok"),
        (pl.col("amount").is_not_null() & pl.col("amount").is_finite() & (pl.col("amount") > 0)).alias(
            "dq_domain_001_ok"
        ),
        pl.col("type").is_in(known_types).alias("dq_domain_002_ok"),
        (pl.col("step").is_not_null() & (pl.col("step") >= 1)).alias("dq_domain_003_ok"),
        (
            pl.col("nameOrig").is_not_null()
            & (pl.col("nameOrig").str.strip_chars() != "")
            & pl.col("nameDest").is_not_null()
            & (pl.col("nameDest").str.strip_chars() != "")
        ).alias("dq_identity_001_ok"),
        dest_tracked.alias("dq_dest_tracked"),
    )

    df = df.with_columns(
        (
            (pl.col("nameOrig") != pl.col("nameDest"))
            | pl.col("nameOrig").is_null()
            | pl.col("nameDest").is_null()
        ).alias("dq_identity_002_ok"),
        origin_gap.alias("origin_balance_gap"),
        origin_gap.abs().le(tol).fill_null(False).alias("dq_balance_001_ok"),
        pl.when(pl.col("dq_dest_tracked")).then(dest_gap).otherwise(0.0).alias("dest_balance_gap"),
        (~pl.col("dq_dest_tracked") | dest_gap.abs().le(tol)).fill_null(False).alias("dq_balance_002_ok"),
    )

    df = add_transaction_fingerprint(df)

    return df
