"""Point d'entree unique du pipeline FinancialGuard.

    uv run python -m financialguard.pipeline etl
    uv run python -m financialguard.pipeline train
    uv run python -m financialguard.pipeline evaluate

`etl` enchaine les etapes 1 a 5 (ingestion Bronze -> regles de qualite -> routage
Silver/Quarantine -> feature engineering -> agregats Gold) et ecrit :
  - reports/data_profile.json  : profil des donnees d'entree.
  - reports/run_manifest.json  : tracabilite de l'execution (run_id, empreinte
    source, volumetrie, duree, bilan qualite).

`train` calcule le split temporel, construit les features, entraine la baseline
(regression logistique ponderee) et XGBoost (taille d'entrainement dynamique
bornee par un budget de temps), et ecrit :
  - reports/split_manifest.json, models/feature_schema.json,
    models/fraud_model.ubj, models/baseline_model.joblib,
    models/training_manifest.json.

`evaluate` choisit le seuil de decision sur validation (cout metier, jamais sur
le test) puis mesure les metriques finales sur le test verrouille pour la
baseline et XGBoost, et ecrit :
  - models/threshold_config.yaml, models/baseline_metrics.json,
    reports/latest_metrics.json, et met a jour docs/model-card.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

import joblib
import xgboost as xgb

from financialguard.data.route import run_etl_route
from financialguard.features.aggregate import build_gold
from financialguard.features.engineer import engineer_features
from financialguard.modeling.baseline import predict_proba as baseline_predict_proba
from financialguard.modeling.baseline import train_baseline
from financialguard.modeling.evaluate import evaluate_at_threshold
from financialguard.modeling.features import (
    build_feature_frame,
    feature_schema_payload,
    fit_high_amount_threshold,
    to_xy,
)
from financialguard.modeling.split import compute_split_boundaries, load_split_frames
from financialguard.modeling.threshold import select_threshold
from financialguard.modeling.train_xgboost import train_xgboost
from financialguard.utils.config import load_config, resolve_path
from financialguard.utils.io import new_run_id, utcnow_iso, write_json, write_yaml

PIPELINE_VERSION = "0.1.0"


def _source_sha256() -> str | None:
    manifest_path = resolve_path("data/raw/manifest.json")
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest.get("sha256")


def run_etl() -> dict:
    config = load_config()
    run_id = new_run_id()
    started_at_utc = utcnow_iso()
    t_start = time.perf_counter()

    print(f"[financialguard.pipeline] run_id={run_id} demarre a {started_at_utc}")

    print("\n== Etape 1-3 : ingestion Bronze + regles de qualite + routage Silver/Quarantine ==")
    t0 = time.perf_counter()
    route_result = run_etl_route(config, run_id=run_id)
    t_route = time.perf_counter() - t0
    print(
        f"  input_rows={route_result.input_rows} silver_rows={route_result.silver_rows} "
        f"quarantine_rows={route_result.quarantine_rows} "
        f"duplicate_rows_dropped={route_result.duplicate_rows_dropped} "
        f"({t_route:.1f}s, dont {route_result.fingerprint_seconds:.1f}s de hachage SHA-256)"
    )

    print("\n== Etape 4 : feature engineering (Silver enrichi en place) ==")
    t0 = time.perf_counter()
    silver_path = engineer_features(config)
    t_features = time.perf_counter() - t0
    print(f"  {silver_path} ({t_features:.1f}s)")

    print("\n== Etape 5 : agregats Gold ==")
    t0 = time.perf_counter()
    gold_paths = build_gold(config, route_result.rule_failure_counts)
    t_gold = time.perf_counter() - t0
    for name, path in gold_paths.items():
        print(f"  {name} -> {path} ({t_gold:.1f}s au total pour l'etape)")

    finished_at_utc = utcnow_iso()
    total_seconds = time.perf_counter() - t_start

    reports_dir = resolve_path("reports")
    write_json(reports_dir / "data_profile.json", route_result.profile)

    manifest = {
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "source_sha256": _source_sha256(),
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "total_duration_seconds": total_seconds,
        "input_rows": route_result.input_rows,
        "silver_rows": route_result.silver_rows,
        "quarantine_rows": route_result.quarantine_rows,
        "duplicate_rows_dropped": route_result.duplicate_rows_dropped,
        "row_balance_check_passed": route_result.balance_check_passed,
        "rule_failure_summary": route_result.rule_failure_counts,
        "stage_durations_seconds": {
            "ingest_rules_route": t_route,
            "feature_engineering": t_features,
            "gold_aggregation": t_gold,
        },
        "fingerprint_hash_seconds": route_result.fingerprint_seconds,
        "artifacts": {
            "bronze_path": str(route_result.ingest_result.bronze_path),
            "silver_path": str(route_result.silver_path),
            "quarantine_path": str(route_result.quarantine_path),
            **{name: str(path) for name, path in gold_paths.items()},
        },
    }
    write_json(reports_dir / "run_manifest.json", manifest)

    print(f"\n[financialguard.pipeline] termine en {total_seconds:.1f}s -> reports/run_manifest.json")
    return manifest


def run_train() -> dict:
    config = load_config()
    run_id = new_run_id()
    started_at_utc = utcnow_iso()
    t_start = time.perf_counter()

    print(f"[financialguard.pipeline] train run_id={run_id} demarre a {started_at_utc}")

    print("\n== Etape 1 : split temporel train/validation/test sur 'step' ==")
    split_manifest = compute_split_boundaries(config)
    frames = load_split_frames(config, split_manifest)
    train_df, val_df = frames["train"], frames["validation"]
    print(
        f"  train steps={split_manifest['boundaries']['train']} rows={split_manifest['row_counts']['train']} "
        f"| validation steps={split_manifest['boundaries']['validation']} rows={split_manifest['row_counts']['validation']} "
        f"| test (verrouille) steps={split_manifest['boundaries']['test']} rows={split_manifest['row_counts']['test']}"
    )

    print("\n== Etape 2 : construction des features (is_high_amount appris sur train) ==")
    high_amount_threshold = fit_high_amount_threshold(train_df, config)
    train_feat, feature_columns = build_feature_frame(train_df, config, high_amount_threshold)
    val_feat, _ = build_feature_frame(val_df, config, high_amount_threshold)
    X_train, y_train = to_xy(train_feat, train_df["isFraud"])
    X_val, y_val = to_xy(val_feat, val_df["isFraud"])
    print(f"  {len(feature_columns)} features -> {feature_columns}")
    print(f"  is_high_amount threshold (quantile {config['model']['high_amount_quantile']} sur train) = {high_amount_threshold:.4f}")

    print("\n== Etape 3 : baseline -- regression logistique ponderee (class_weight=balanced) ==")
    t0 = time.perf_counter()
    scaler, baseline_model, baseline_info = train_baseline(X_train, y_train)
    print(f"  entrainee en {time.perf_counter() - t0:.1f}s (n_iter={baseline_info['converged_n_iter']})")

    print("\n== Etape 4 : XGBoost -- taille d'entrainement dynamique bornee par le budget de temps ==")
    booster, xgb_manifest = train_xgboost(X_train, y_train, X_val, y_val, feature_columns, config)
    sizing = xgb_manifest["dynamic_sizing"]
    print(
        f"  sous-echantillonnage dynamique declenche={sizing['sampling_triggered']} "
        f"(estimation={sizing['estimated_full_train_seconds']:.1f}s, budget cible={sizing['budget_target_seconds']:.1f}s) "
        f"-> {sizing['train_rows_used']}/{sizing['total_rows_available']} lignes utilisees"
    )
    print(f"  entrainement reel : {xgb_manifest['real_train_seconds']:.1f}s, best_iteration={xgb_manifest['best_iteration']}")

    print("\n== Export des artefacts modele ==")
    models_dir = resolve_path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    booster.save_model(str(models_dir / "fraud_model.ubj"))
    write_json(models_dir / "feature_schema.json", feature_schema_payload(feature_columns, config, high_amount_threshold))
    joblib.dump({"scaler": scaler, "model": baseline_model}, models_dir / "baseline_model.joblib")

    finished_at_utc = utcnow_iso()
    total_seconds = time.perf_counter() - t_start

    training_manifest = {
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "total_duration_seconds": total_seconds,
        "random_seed": config["model"]["random_seed"],
        "split_manifest_ref": "reports/split_manifest.json",
        "feature_schema_ref": "models/feature_schema.json",
        "n_features": len(feature_columns),
        "baseline": baseline_info,
        "xgboost": xgb_manifest,
        "artifacts": {
            "fraud_model": str(models_dir / "fraud_model.ubj"),
            "baseline_model": str(models_dir / "baseline_model.joblib"),
            "feature_schema": str(models_dir / "feature_schema.json"),
        },
    }
    write_json(models_dir / "training_manifest.json", training_manifest)

    print(f"\n[financialguard.pipeline] train termine en {total_seconds:.1f}s -> models/training_manifest.json")
    return training_manifest


def _replace_numbered_item(text: str, item_number: int, new_content: str) -> str:
    """Remplace TOUT le bloc de l'item numerote `item_number` (ex: '7. **Titre** :
    ...') jusqu'au prochain item numerote (ou la fin du fichier), pas seulement un
    placeholder litteral -- rend la mise a jour idempotente : un `evaluate` reexecute
    rafraichit toujours les chiffres (nouveau run_id, nouvelles metriques), il ne se
    contente pas de remplacer un texte de premiere execution qui n'existe plus."""
    pattern = re.compile(rf"{item_number}\.\s\*\*.*?(?=\n{item_number + 1}\.\s\*\*|\Z)", re.DOTALL)
    new_text, n_subs = pattern.subn(new_content, text, count=1)
    if n_subs == 0:
        raise ValueError(f"docs/model-card.md : item {item_number}. introuvable, mise a jour impossible.")
    return new_text


def _update_model_card(training_manifest: dict, latest_metrics: dict) -> None:
    card_path = resolve_path("docs/model-card.md")
    if not card_path.exists():
        return
    text = card_path.read_text(encoding="utf-8")

    xgb_test = latest_metrics["models"]["xgboost"]["test"]
    base_test = latest_metrics["models"]["baseline_logistic_regression"]["test"]
    k = latest_metrics["precision_at_k"]
    precision_at_k_key = f"precision_at_k{k}"

    metriques_line = (
        "7. **Métriques** (test verrouillé, seuil figé par modèle — voir `reports/latest_metrics.json`) :\n"
        "\n"
        "   | Métrique | Baseline (LogReg) | XGBoost |\n"
        "   |---|---|---|\n"
        f"   | PR-AUC (average precision) | {base_test['average_precision_pr_auc']:.4f} | {xgb_test['average_precision_pr_auc']:.4f} |\n"
        f"   | ROC-AUC | {base_test['roc_auc']:.4f} | {xgb_test['roc_auc']:.4f} |\n"
        f"   | Recall (au seuil) | {base_test['recall']:.4f} | {xgb_test['recall']:.4f} |\n"
        f"   | Precision (au seuil) | {base_test['precision']:.4f} | {xgb_test['precision']:.4f} |\n"
        f"   | Precision@{k} | {base_test[precision_at_k_key]:.4f} | {xgb_test[precision_at_k_key]:.4f} |\n"
        f"   | Brier score | {base_test['brier_score']:.4f} | {xgb_test['brier_score']:.4f} |\n"
        f"   | Coût total (test) | {base_test['cost_total']:.2f} | {xgb_test['cost_total']:.2f} |\n"
        f"   | Seuil retenu (validation) | {base_test['threshold']:.4f} | {xgb_test['threshold']:.4f} |\n"
        "\n"
        f"   Modèle gagnant sur la métrique primaire (`{latest_metrics['primary_metric']}`, test) : "
        f"**{latest_metrics['winner_on_test_primary_metric']}**."
    )
    text = _replace_numbered_item(text, 7, metriques_line)

    calibration_line = (
        f"8. **Calibration** : Brier score = {base_test['brier_score']:.4f} (baseline) / "
        f"{xgb_test['brier_score']:.4f} (XGBoost) sur test — plus bas est meilleur ; aucune recalibration "
        "(ex. Platt/isotonic) appliquée au-delà de la sortie brute des modèles."
    )
    text = _replace_numbered_item(text, 8, calibration_line)

    version_line = (
        f"12. **Version** : `training_manifest.json` run_id=`{training_manifest['run_id']}`, "
        f"entraîné le {training_manifest['finished_at_utc']}, pipeline_version={training_manifest['pipeline_version']}, "
        f"seed={training_manifest['random_seed']}."
    )
    text = _replace_numbered_item(text, 12, version_line)

    card_path.write_text(text.rstrip("\n") + "\n", encoding="utf-8")


def run_evaluate() -> dict:
    config = load_config()
    models_dir = resolve_path("models")
    reports_dir = resolve_path("reports")

    feature_schema = json.loads((models_dir / "feature_schema.json").read_text(encoding="utf-8"))
    feature_columns = feature_schema["feature_columns"]
    high_amount_threshold = feature_schema["is_high_amount"]["threshold_value"]

    print("\n== Recalcul du split temporel et des features (validation + test) ==")
    split_manifest = compute_split_boundaries(config)
    frames = load_split_frames(config, split_manifest)
    val_df, test_df = frames["validation"], frames["test"]

    val_feat, _ = build_feature_frame(val_df, config, high_amount_threshold)
    test_feat, _ = build_feature_frame(test_df, config, high_amount_threshold)
    X_val, y_val = to_xy(val_feat, val_df["isFraud"])
    X_test, y_test = to_xy(test_feat, test_df["isFraud"])

    print("\n== Chargement des modeles entraines ==")
    booster = xgb.Booster()
    booster.load_model(str(models_dir / "fraud_model.ubj"))
    baseline_bundle = joblib.load(models_dir / "baseline_model.joblib")
    scaler, baseline_model = baseline_bundle["scaler"], baseline_bundle["model"]

    d_val = xgb.DMatrix(X_val, feature_names=feature_columns)
    d_test = xgb.DMatrix(X_test, feature_names=feature_columns)
    xgb_val_proba = booster.predict(d_val)
    xgb_test_proba = booster.predict(d_test)
    baseline_val_proba = baseline_predict_proba(scaler, baseline_model, X_val)
    baseline_test_proba = baseline_predict_proba(scaler, baseline_model, X_test)

    costs = config["model"]["costs"]
    k = config["model"]["precision_at_k"]

    print("\n== Etape 5 : choix du seuil par cout metier, sur VALIDATION uniquement ==")
    xgb_threshold_info = select_threshold(y_val, xgb_val_proba, costs["missed_fraud"], costs["investigation"])
    baseline_threshold_info = select_threshold(y_val, baseline_val_proba, costs["missed_fraud"], costs["investigation"])
    print(f"  XGBoost   : seuil={xgb_threshold_info['selected_threshold']:.4f} cout(val)={xgb_threshold_info['cost_at_threshold']:.2f}")
    print(f"  Baseline  : seuil={baseline_threshold_info['selected_threshold']:.4f} cout(val)={baseline_threshold_info['cost_at_threshold']:.2f}")

    print("\n== Etape 6 : evaluation finale sur le TEST verrouille (seuil fige) ==")
    xgb_val_metrics = evaluate_at_threshold(y_val, xgb_val_proba, xgb_threshold_info["selected_threshold"], k, costs["missed_fraud"], costs["investigation"])
    xgb_test_metrics = evaluate_at_threshold(y_test, xgb_test_proba, xgb_threshold_info["selected_threshold"], k, costs["missed_fraud"], costs["investigation"])
    baseline_val_metrics = evaluate_at_threshold(y_val, baseline_val_proba, baseline_threshold_info["selected_threshold"], k, costs["missed_fraud"], costs["investigation"])
    baseline_test_metrics = evaluate_at_threshold(y_test, baseline_test_proba, baseline_threshold_info["selected_threshold"], k, costs["missed_fraud"], costs["investigation"])
    print(
        f"  XGBoost   test : PR-AUC={xgb_test_metrics['average_precision_pr_auc']:.4f} recall={xgb_test_metrics['recall']:.4f} "
        f"precision={xgb_test_metrics['precision']:.4f} cout={xgb_test_metrics['cost_total']:.2f}"
    )
    print(
        f"  Baseline  test : PR-AUC={baseline_test_metrics['average_precision_pr_auc']:.4f} recall={baseline_test_metrics['recall']:.4f} "
        f"precision={baseline_test_metrics['precision']:.4f} cout={baseline_test_metrics['cost_total']:.2f}"
    )

    print("\n== Export des rapports ==")
    threshold_config = {
        "model": "xgboost",
        "artifact": "models/fraud_model.ubj",
        "selected_threshold": xgb_threshold_info["selected_threshold"],
        "costs": costs,
        "selection_method": xgb_threshold_info["search_method"],
        "selected_on": "validation",
        "never_tuned_on": "test",
        "validation_metrics_at_threshold": {
            "precision": xgb_threshold_info["precision_at_threshold"],
            "recall": xgb_threshold_info["recall_at_threshold"],
            "confusion_matrix": xgb_threshold_info["confusion_at_threshold"],
            "cost_total": xgb_threshold_info["cost_at_threshold"],
        },
    }
    write_yaml(models_dir / "threshold_config.yaml", threshold_config)

    baseline_metrics_payload = {
        "model": "logistic_regression_baseline",
        "artifact": "models/baseline_model.joblib",
        "threshold_selection_validation": baseline_threshold_info,
        "validation": baseline_val_metrics,
        "test": baseline_test_metrics,
    }
    write_json(models_dir / "baseline_metrics.json", baseline_metrics_payload)

    training_manifest = json.loads((models_dir / "training_manifest.json").read_text(encoding="utf-8"))

    primary_metric_key = "average_precision_pr_auc"
    winner = (
        "xgboost"
        if xgb_test_metrics[primary_metric_key] >= baseline_test_metrics[primary_metric_key]
        else "baseline_logistic_regression"
    )

    latest_metrics = {
        "generated_at_utc": utcnow_iso(),
        "pipeline_version": PIPELINE_VERSION,
        "primary_metric": config["model"]["primary_metric"],
        "precision_at_k": k,
        "costs": costs,
        "split": {
            "manifest_ref": "reports/split_manifest.json",
            "boundaries": split_manifest["boundaries"],
            "row_counts": split_manifest["row_counts"],
            "fraud_row_counts": split_manifest["fraud_row_counts"],
        },
        "feature_schema_ref": "models/feature_schema.json",
        "n_features": len(feature_columns),
        "models": {
            "baseline_logistic_regression": {
                "training_info": training_manifest["baseline"],
                "threshold_selection_validation": baseline_threshold_info,
                "validation": baseline_val_metrics,
                "test": baseline_test_metrics,
            },
            "xgboost": {
                "training_info": training_manifest["xgboost"],
                "threshold_selection_validation": xgb_threshold_info,
                "validation": xgb_val_metrics,
                "test": xgb_test_metrics,
            },
        },
        "winner_on_test_primary_metric": winner,
    }
    write_json(reports_dir / "latest_metrics.json", latest_metrics)

    _update_model_card(training_manifest, latest_metrics)

    print("\n[financialguard.pipeline] evaluate termine -> reports/latest_metrics.json, models/threshold_config.yaml, models/baseline_metrics.json, docs/model-card.md")
    return latest_metrics


def main(argv: list[str] | None = None) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass  # flux non reconfigurable (deja redirige, etc.) : on garde l'encodage par defaut

    parser = argparse.ArgumentParser(prog="python -m financialguard.pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("etl", help="Ingestion -> regles -> Silver/Quarantine -> features -> Gold")
    subparsers.add_parser("train", help="Split temporel -> features -> baseline + XGBoost")
    subparsers.add_parser("evaluate", help="Seuil (validation) -> metriques finales (test verrouille)")
    args = parser.parse_args(argv)

    if args.command == "etl":
        run_etl()
    elif args.command == "train":
        run_train()
    elif args.command == "evaluate":
        run_evaluate()


if __name__ == "__main__":
    main()
