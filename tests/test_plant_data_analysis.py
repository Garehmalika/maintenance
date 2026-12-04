"""Calculs de plant-data sur données synthétiques (sans base)."""

import numpy as np
import pandas as pd

from mcp_servers.plant_data.analysis import detect_anomalies, summarize, trend_per_day

T0 = pd.Timestamp("2026-01-01", tz="UTC")


def make_telemetry(days: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 24
    return pd.DataFrame({
        "ts": pd.date_range(T0, periods=n, freq="h"),
        "volt": rng.normal(170, 15, n),
        "rotate": rng.normal(450, 50, n),
        "pressure": rng.normal(100, 10, n),
        "vibration": rng.normal(40, 5, n),
    })


def test_trend_sign_and_short_window() -> None:
    idx = pd.date_range(T0, periods=72, freq="h")
    rising = pd.Series(np.arange(72, dtype=float), index=idx)  # +1 par heure
    assert trend_per_day(rising) == pytest_approx(24.0)
    assert trend_per_day(rising.iloc[:5]) is None  # moins de 24 h : pas de tendance


def pytest_approx(x: float) -> object:
    import pytest
    return pytest.approx(x, rel=1e-6)


def test_summarize_daily_series_length() -> None:
    tel = make_telemetry(days=10)
    out = summarize(tel, ["vibration"], "day")
    assert list(out) == ["vibration"]
    assert len(out["vibration"]["series"]) == 10  # type: ignore[arg-type]


def test_noise_alone_gives_no_anomaly() -> None:
    tel = make_telemetry()
    end = tel["ts"].max()
    assert detect_anomalies(tel, end - pd.Timedelta(hours=24), end) == []


def test_injected_vibration_rise_is_detected() -> None:
    tel = make_telemetry()
    end = tel["ts"].max()
    last_day = tel["ts"] > end - pd.Timedelta(hours=24)
    tel.loc[last_day, "vibration"] += 15  # +3 écarts-types bruts, bien plus sur la moyenne 24 h

    found = detect_anomalies(tel, end - pd.Timedelta(hours=24), end)

    assert found, "la hausse de vibration aurait dû être détectée"
    top = found[0]
    assert top["signal"] == "vibration"
    assert top["direction"] == "hausse"
    assert float(top["deviation_sigma"]) >= 3.5  # type: ignore[arg-type]
    assert {a["signal"] for a in found} == {"vibration"}  # aucun faux positif


def test_not_enough_history_returns_nothing() -> None:
    tel = make_telemetry(days=3)
    end = tel["ts"].max()
    assert detect_anomalies(tel, end - pd.Timedelta(hours=24), end) == []
