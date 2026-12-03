"""Calcul des variables du modèle de risque de panne.

Ce module est le SEUL endroit où les variables sont calculées. L'entraînement
(train.py) et l'API (main.py) l'appellent tous les deux : impossible que le
modèle voie en production des variables calculées différemment qu'à l'entraînement.

Règle anti-fuite : une variable au temps t n'utilise que des données <= t.
"""

from __future__ import annotations

import pandas as pd

SIGNALS = ["volt", "rotate", "pressure", "vibration"]
ERRORS = ["error1", "error2", "error3", "error4", "error5"]
COMPONENTS = ["comp1", "comp2", "comp3", "comp4"]
MACHINE_MODELS = ["model1", "model2", "model3", "model4"]
WINDOWS = ["3h", "24h"]
# Historique de télémétrie nécessaire pour calculer les variables en un point
LOOKBACK = pd.Timedelta(hours=24)

FEATURE_COLUMNS = (
    [f"{s}_{stat}_{w}" for w in WINDOWS for stat in ("mean", "std") for s in SIGNALS]
    + [f"{e}_count_24h" for e in ERRORS]
    + ["hours_since_replacement", "component_code", "machine_model_code", "age"]
)

TS_DTYPE = "datetime64[ns, UTC]"


def _telemetry_rolling(telemetry: pd.DataFrame) -> pd.DataFrame:
    """Moyenne et écart-type glissants de chaque signal, par machine."""
    tel = telemetry.sort_values(["machine_id", "ts"]).set_index("ts")
    grouped = tel.groupby("machine_id")[SIGNALS]
    parts = []
    for w in WINDOWS:
        rolling = grouped.rolling(w, min_periods=1)
        parts.append(rolling.mean().rename(columns=lambda s, w=w: f"{s}_mean_{w}"))
        parts.append(rolling.std().rename(columns=lambda s, w=w: f"{s}_std_{w}"))
    return pd.concat(parts, axis=1).reset_index()


def _error_counts(grid: pd.DataFrame, errors: pd.DataFrame) -> pd.DataFrame:
    """Nombre d'erreurs de chaque type sur les 24 dernières heures, aux instants de grid."""
    dummies = pd.get_dummies(errors["error_id"]).reindex(columns=ERRORS, fill_value=0)
    dummies = dummies.astype("int64")
    dummies["machine_id"] = errors["machine_id"].to_numpy()
    dummies["ts"] = errors["ts"].dt.floor("h").to_numpy()
    hourly = dummies.groupby(["machine_id", "ts"], as_index=False)[ERRORS].sum()

    g = grid[["machine_id", "ts"]].merge(hourly, how="left", on=["machine_id", "ts"])
    g[ERRORS] = g[ERRORS].fillna(0)
    rolled = (
        g.sort_values(["machine_id", "ts"])
        .set_index("ts")
        .groupby("machine_id")[ERRORS]
        .rolling("24h", min_periods=1)
        .sum()
        .reset_index()
    )
    return rolled.rename(columns={e: f"{e}_count_24h" for e in ERRORS})


def _hours_since_replacement(
    points: pd.DataFrame, maintenance: pd.DataFrame, component: str
) -> pd.Series:
    """Heures écoulées depuis le dernier remplacement de `component` (NaN si jamais)."""
    pts = points[["machine_id", "ts"]].reset_index().sort_values("ts")
    maint = (
        maintenance.loc[maintenance["component"] == component, ["machine_id", "ts"]]
        .rename(columns={"ts": "last_replacement"})
        .sort_values("last_replacement")
    )
    merged = pd.merge_asof(
        pts,
        maint,
        left_on="ts",
        right_on="last_replacement",
        by="machine_id",
        direction="backward",  # dernier remplacement <= t : pas de fuite
    ).set_index("index")
    hours = (merged["ts"] - merged["last_replacement"]).dt.total_seconds() / 3600
    return hours.reindex(points.index)


def build_features(
    telemetry: pd.DataFrame,
    errors: pd.DataFrame,
    maintenance: pd.DataFrame,
    machines: pd.DataFrame,
    points: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Construit une ligne de variables par (machine, instant, composant).

    telemetry   : machine_id, ts, volt, rotate, pressure, vibration
    errors      : machine_id, ts, error_id
    maintenance : machine_id, ts, component
    machines    : machine_id, model, age
    points      : (machine_id, ts) où calculer les variables. Par défaut, toutes
                  les mesures de télémétrie. Chaque point doit correspondre à une
                  mesure, et la télémétrie doit couvrir les 24 h qui précèdent.

    Retourne machine_id, ts, component + FEATURE_COLUMNS (4 lignes par point).
    """
    grid = _telemetry_rolling(telemetry)
    grid = grid.merge(_error_counts(grid, errors), on=["machine_id", "ts"], how="left")

    if points is not None:
        grid = grid.merge(points[["machine_id", "ts"]], on=["machine_id", "ts"], how="inner")

    grid = grid.merge(machines[["machine_id", "model", "age"]], on="machine_id", how="left")
    grid["machine_model_code"] = grid["model"].map(
        {m: i for i, m in enumerate(MACHINE_MODELS, start=1)}
    )
    grid = grid.reset_index(drop=True)

    per_component = []
    for code, comp in enumerate(COMPONENTS, start=1):
        part = grid.copy()
        part["component"] = comp
        part["component_code"] = code
        part["hours_since_replacement"] = _hours_since_replacement(grid, maintenance, comp)
        per_component.append(part)

    out = pd.concat(per_component, ignore_index=True)
    return out[["machine_id", "ts", "component", *FEATURE_COLUMNS]]


def add_labels(
    features: pd.DataFrame, failures: pd.DataFrame, horizons_hours: list[int]
) -> pd.DataFrame:
    """Ajoute label_{h}h = 1 si le composant tombe en panne dans ]t, t + h]."""
    out = features.reset_index(drop=True).copy()
    out["next_failure"] = pd.Series(pd.NaT, index=out.index, dtype=TS_DTYPE)
    for comp in COMPONENTS:
        mask = out["component"] == comp
        pts = out.loc[mask, ["machine_id", "ts"]].reset_index().sort_values("ts")
        fails = (
            failures.loc[failures["component"] == comp, ["machine_id", "ts"]]
            .rename(columns={"ts": "next_failure"})
            .sort_values("next_failure")
        )
        merged = pd.merge_asof(
            pts,
            fails,
            left_on="ts",
            right_on="next_failure",
            by="machine_id",
            direction="forward",
            allow_exact_matches=False,  # une panne à t n'est pas « à venir »
        ).set_index("index")
        out.loc[merged.index, "next_failure"] = merged["next_failure"]

    delay = out["next_failure"] - out["ts"]
    for h in horizons_hours:
        out[f"label_{h}h"] = (delay <= pd.Timedelta(hours=h)).astype("int8")
    return out.drop(columns="next_failure")
