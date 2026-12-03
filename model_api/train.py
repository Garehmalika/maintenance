"""Entraîne les modèles de risque de panne (24 h et 72 h) et les enregistre dans MLflow.

Usage : python -m model_api.train [--promote]

- Découpage temporel : on entraîne sur le passé, on teste sur le futur.
- Chaque modèle est enregistré dans le registre MLflow (failure-risk-24h, failure-risk-72h).
- L'alias « champion » (celui que sert l'API) n'est déplacé que si la PR-AUC de test
  bat celle du champion actuel, ou si --promote est passé.
"""

from __future__ import annotations

import argparse
import sys
import time

import mlflow
import pandas as pd
import psycopg
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from model_api.data import load_all
from model_api.features import COMPONENTS, FEATURE_COLUMNS, LOOKBACK, add_labels, build_features
from model_api.settings import get_settings

HORIZONS = [24, 72]
EXPERIMENT = "failure-risk"
SAMPLE_EVERY_HOURS = 3   # un point toutes les 3 h : assez de données, entraînement rapide
TEST_FRACTION = 0.25     # les 3 derniers mois servent de test
CHAMPION = "champion"

PARAMS = {
    "n_estimators": 400,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "tree_method": "hist",
    "eval_metric": "aucpr",
    "random_state": 42,
}


def registered_name(horizon: int) -> str:
    return f"failure-risk-{horizon}h"


def build_dataset() -> pd.DataFrame:
    with psycopg.connect(get_settings().reader_conninfo()) as conn:
        frames = load_all(conn)
    tel = frames["telemetry"]
    start = tel["ts"].min() + LOOKBACK  # il faut 24 h d'historique pour les variables
    points = tel.loc[
        (tel["ts"] >= start) & (tel["ts"].dt.hour % SAMPLE_EVERY_HOURS == 0),
        ["machine_id", "ts"],
    ]
    feats = build_features(
        frames["telemetry"], frames["errors"], frames["maintenance"], frames["machines"], points
    )
    data = add_labels(feats, frames["failures"], HORIZONS)
    # Les derniers instants n'ont pas d'avenir observé : leurs étiquettes seraient fausses
    data = data[data["ts"] <= tel["ts"].max() - pd.Timedelta(hours=max(HORIZONS))]
    return data.reset_index(drop=True)


def temporal_split(data: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    t_min, t_max = data["ts"].min(), data["ts"].max()
    cutoff = t_min + (t_max - t_min) * (1 - TEST_FRACTION)
    # Écart = horizon : une étiquette d'entraînement ne peut pas « voir » la période de test
    train = data[data["ts"] <= cutoff - pd.Timedelta(hours=horizon)]
    test = data[data["ts"] > cutoff]
    return train, test


def evaluate(y: pd.Series, proba: pd.Series, components: pd.Series) -> dict[str, float]:
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "test_pr_auc": float(average_precision_score(y, proba)),
        "test_roc_auc": float(roc_auc_score(y, proba)),
        "test_precision_at_0.5": float(precision_score(y, pred, zero_division=0)),
        "test_recall_at_0.5": float(recall_score(y, pred, zero_division=0)),
        # PR-AUC d'un modèle qui tirerait au hasard = taux de positifs
        "test_baseline_pr_auc": float(y.mean()),
    }
    for comp in COMPONENTS:
        mask = components == comp
        if y[mask].sum() > 0:
            metrics[f"test_pr_auc_{comp}"] = float(average_precision_score(y[mask], proba[mask]))
    return metrics


def current_champion_score(client: MlflowClient, name: str) -> float | None:
    try:
        version = client.get_model_version_by_alias(name, CHAMPION)
    except mlflow.exceptions.MlflowException:
        return None
    if version.run_id is None:
        return None
    run = client.get_run(version.run_id)
    return run.data.metrics.get("test_pr_auc")


def train_horizon(data: pd.DataFrame, horizon: int, force_promote: bool) -> dict[str, float]:
    label = f"label_{horizon}h"
    train, test = temporal_split(data, horizon)
    x_train, y_train = train[FEATURE_COLUMNS], train[label]
    x_test, y_test = test[FEATURE_COLUMNS], test[label]

    # Classes très déséquilibrées : on donne plus de poids aux pannes
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    model = XGBClassifier(**PARAMS, scale_pos_weight=pos_weight)

    name = registered_name(horizon)
    with mlflow.start_run(run_name=f"xgb-{horizon}h") as run:
        started = time.perf_counter()
        model.fit(x_train, y_train)
        proba = pd.Series(model.predict_proba(x_test)[:, 1], index=x_test.index)
        metrics = evaluate(y_test, proba, test["component"])
        metrics["train_seconds"] = time.perf_counter() - started

        mlflow.log_params({**PARAMS, "scale_pos_weight": round(pos_weight, 2),
                           "horizon_hours": horizon, "sample_every_hours": SAMPLE_EVERY_HOURS,
                           "n_features": len(FEATURE_COLUMNS),
                           "train_rows": len(train), "test_rows": len(test),
                           "train_end": str(train["ts"].max()),
                           "test_start": str(test["ts"].min())})
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"features": FEATURE_COLUMNS}, "features.json")
        importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
        mlflow.log_dict(importance.sort_values(ascending=False).round(4).to_dict(),
                        "feature_importance.json")
        info = mlflow.xgboost.log_model(
            model, name="model", input_example=x_test.head(5), registered_model_name=name
        )

    client = MlflowClient()
    version = info.registered_model_version
    previous = current_champion_score(client, name)
    promote = force_promote or previous is None or metrics["test_pr_auc"] > previous
    if promote:
        client.set_registered_model_alias(name, CHAMPION, str(version))
    status = "promu champion" if promote else f"non promu (champion : {previous:.3f})"
    print(f"  {name} v{version} — {status} — run {run.info.run_id}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne les modèles de risque de panne")
    parser.add_argument("--promote", action="store_true",
                        help="promouvoir champion même sans amélioration")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)

    print("Construction du jeu de données…")
    data = build_dataset()
    print(f"  {len(data):,} lignes, {data['ts'].min()} → {data['ts'].max()}")

    for horizon in HORIZONS:
        print(f"Entraînement horizon {horizon} h…")
        m = train_horizon(data, horizon, args.promote)
        print(
            f"  PR-AUC {m['test_pr_auc']:.3f} (hasard : {m['test_baseline_pr_auc']:.3f}) · "
            f"ROC-AUC {m['test_roc_auc']:.3f} · précision {m['test_precision_at_0.5']:.2f} · "
            f"rappel {m['test_recall_at_0.5']:.2f}"
        )
        per_comp = " · ".join(
            f"{c} {m[f'test_pr_auc_{c}']:.2f}" for c in COMPONENTS if f"test_pr_auc_{c}" in m
        )
        print(f"  PR-AUC par composant : {per_comp}")


if __name__ == "__main__":
    main()
