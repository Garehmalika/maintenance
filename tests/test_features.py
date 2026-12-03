import numpy as np
import pandas as pd
import pytest

from model_api.features import FEATURE_COLUMNS, LOOKBACK, add_labels, build_features

T0 = pd.Timestamp("2026-01-01 00:00", tz="UTC")


def make_data(hours: int = 72) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(0)
    ts = pd.date_range(T0, periods=hours, freq="h")
    telemetry = pd.DataFrame(
        {
            "machine_id": 1,
            "ts": ts,
            "volt": rng.normal(170, 5, hours),
            "rotate": rng.normal(450, 20, hours),
            "pressure": rng.normal(100, 5, hours),
            "vibration": rng.normal(40, 2, hours),
        }
    )
    errors = pd.DataFrame(
        {
            "machine_id": [1, 1],
            "ts": [T0 + pd.Timedelta(hours=30), T0 + pd.Timedelta(hours=50)],
            "error_id": ["error1", "error1"],
        }
    )
    maintenance = pd.DataFrame(
        {"machine_id": [1], "ts": [T0 + pd.Timedelta(hours=10)], "component": ["comp2"]}
    )
    machines = pd.DataFrame({"machine_id": [1], "model": ["model3"], "age": [12]})
    return {"telemetry": telemetry, "errors": errors, "maintenance": maintenance,
            "machines": machines}


def row(df: pd.DataFrame, hour: int, comp: str) -> pd.Series:
    sel = df[(df["ts"] == T0 + pd.Timedelta(hours=hour)) & (df["component"] == comp)]
    assert len(sel) == 1
    return sel.iloc[0]


def test_four_rows_per_point_with_all_features() -> None:
    d = make_data()
    feats = build_features(**d)
    assert len(feats) == 72 * 4
    assert list(feats.columns[3:]) == FEATURE_COLUMNS


def test_no_future_leakage() -> None:
    """Modifier les données après t ne doit pas changer les variables à t."""
    d = make_data()
    before = row(build_features(**d), 40, "comp2")

    d2 = make_data()
    future = d2["telemetry"]["ts"] > T0 + pd.Timedelta(hours=40)
    d2["telemetry"].loc[future, "vibration"] = 999.0
    d2["errors"] = pd.concat([d2["errors"], pd.DataFrame(
        {"machine_id": [1], "ts": [T0 + pd.Timedelta(hours=41)], "error_id": ["error5"]})])
    after = row(build_features(**d2), 40, "comp2")

    pd.testing.assert_series_equal(before[FEATURE_COLUMNS], after[FEATURE_COLUMNS])


def test_error_counts_and_hours_since_replacement() -> None:
    feats = build_features(**make_data())
    r = row(feats, 51, "comp2")
    assert r["error1_count_24h"] == 2          # erreurs à 30 h et 50 h
    assert row(feats, 55, "comp2")["error1_count_24h"] == 1  # celle de 30 h est sortie
    assert r["hours_since_replacement"] == 41  # remplacé à 10 h
    assert np.isnan(row(feats, 51, "comp1")["hours_since_replacement"])


def test_serving_window_matches_training() -> None:
    """Variables calculées sur 24 h d'historique (API) == sur tout l'historique (entraînement)."""
    d = make_data()
    t = T0 + pd.Timedelta(hours=60)
    full = build_features(**d)
    full = full[full["ts"] == t].reset_index(drop=True)

    window = dict(d)
    tel = d["telemetry"]
    window["telemetry"] = tel[(tel["ts"] > t - LOOKBACK) & (tel["ts"] <= t)]
    err = d["errors"]
    window["errors"] = err[(err["ts"] > t - LOOKBACK) & (err["ts"] <= t)]
    served = build_features(**window, points=pd.DataFrame({"machine_id": [1], "ts": [t]}))

    pd.testing.assert_frame_equal(full[FEATURE_COLUMNS], served[FEATURE_COLUMNS])


@pytest.mark.parametrize(("hour", "expected_24", "expected_72"),
                         [(29, 0, 1), (30, 1, 1), (53, 1, 1), (54, 0, 0)])
def test_labels(hour: int, expected_24: int, expected_72: int) -> None:
    d = make_data()
    failures = pd.DataFrame(
        {"machine_id": [1], "ts": [T0 + pd.Timedelta(hours=54)], "component": ["comp4"]}
    )
    labeled = add_labels(build_features(**d), failures, [24, 72])
    r = row(labeled, hour, "comp4")
    assert (r["label_24h"], r["label_72h"]) == (expected_24, expected_72)
    assert row(labeled, hour, "comp1")["label_24h"] == 0  # autre composant
