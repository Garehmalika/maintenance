"""Calculs purs sur la télémétrie : résumés statistiques et détection d'anomalies.

Aucun accès à la base ici : tout se teste sur des données synthétiques.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

SIGNALS = ["volt", "rotate", "pressure", "vibration"]
Signal = Literal["volt", "rotate", "pressure", "vibration"]
Aggregation = Literal["hour", "day"]

# Détection d'anomalies : moyenne glissante sur 24 h comparée aux 30 jours précédents.
# Réglage mesuré sur le jeu complet (761 pannes) :
#   seuil 3,0 σ -> 89 % des pannes précédées d'une alerte, alertes sur 20 % des jours normaux
#   seuil 3,5 σ -> 83 %, 14 %   (valeur par défaut)
#   seuil 4,0 σ -> 73 %, 11 %
ROLLING_WINDOW = pd.Timedelta(hours=24)
BASELINE_PERIOD = pd.Timedelta(days=30)
DEFAULT_MIN_SIGMA = 3.5
MAX_EPISODES = 20


MIN_TREND_SPAN = pd.Timedelta(hours=24)


def trend_per_day(series: pd.Series) -> float | None:
    """Pente de la régression linéaire, en unités du signal par jour.

    None si la période fait moins de 24 h : extrapoler quelques heures de bruit à une
    journée donnerait une « tendance » trompeuse.
    """
    s = series.dropna()
    if len(s) < 2 or s.index[-1] - s.index[0] < MIN_TREND_SPAN:
        return None
    days = (s.index - s.index[0]).total_seconds() / 86400
    slope = np.polyfit(np.asarray(days, dtype=float), s.to_numpy(dtype=float), 1)[0]
    return float(slope)


def summarize(
    telemetry: pd.DataFrame, signals: list[str], aggregation: Aggregation
) -> dict[str, dict[str, object]]:
    """Statistiques par signal + série agrégée (heure ou jour).

    telemetry : colonnes ts + signaux, une ligne par heure.
    """
    data = telemetry.set_index("ts").sort_index()
    rule = "h" if aggregation == "hour" else "D"
    out: dict[str, dict[str, object]] = {}
    for sig in signals:
        s = data[sig]
        agg = s.resample(rule).mean().dropna()
        out[sig] = {
            "mean": round(float(s.mean()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "std": round(float(s.std()), 2) if len(s) > 1 else 0.0,
            "trend_per_day": None if (t := trend_per_day(s)) is None else round(t, 3),
            "series": [
                {"ts": ts.isoformat(), "value": round(float(v), 2)} for ts, v in agg.items()
            ],
        }
    return out


def detect_anomalies(
    telemetry: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    min_sigma: float = DEFAULT_MIN_SIGMA,
) -> list[dict[str, object]]:
    """Épisodes où la moyenne 24 h d'un signal s'écarte de sa normale.

    telemetry doit couvrir [window_start - 30 j - 24 h, window_end] : la « normale » est
    calculée sur les moyennes 24 h des 30 jours qui précèdent la fenêtre analysée.
    Retourne au plus MAX_EPISODES épisodes, du plus marqué au moins marqué.
    """
    data = telemetry.set_index("ts").sort_index()[SIGNALS]
    rolling = data.rolling(ROLLING_WINDOW, min_periods=24).mean()

    baseline = rolling[(rolling.index >= window_start - BASELINE_PERIOD)
                       & (rolling.index < window_start)]
    window = rolling[(rolling.index >= window_start) & (rolling.index <= window_end)]
    if len(baseline.dropna()) < 24 * 7 or window.empty:
        return []  # pas assez d'historique pour définir une normale fiable

    episodes: list[dict[str, object]] = []
    for sig in SIGNALS:
        mu, sd = float(baseline[sig].mean()), float(baseline[sig].std())
        if not np.isfinite(sd) or sd == 0:
            continue
        z = (window[sig] - mu) / sd
        flagged = z.abs() >= min_sigma
        # Regroupe les heures consécutives au-dessus du seuil en un épisode
        group_id = (flagged != flagged.shift()).cumsum()
        for _, block in z[flagged].groupby(group_id[flagged]):
            peak_ts = block.abs().idxmax()
            peak_z = float(block[peak_ts])
            episodes.append({
                "signal": sig,
                "start": block.index[0].isoformat(),
                "end": block.index[-1].isoformat(),
                "duration_hours": len(block),
                "peak_time": peak_ts.isoformat(),
                "deviation_sigma": round(peak_z, 1),
                "direction": "hausse" if peak_z > 0 else "baisse",
                "rolling_mean_24h_at_peak": round(float(window.loc[peak_ts, sig]), 2),
                "normal_mean": round(mu, 2),
                "normal_std": round(sd, 2),
            })
    episodes.sort(key=lambda e: abs(float(e["deviation_sigma"])), reverse=True)  # type: ignore[arg-type]
    return episodes[:MAX_EPISODES]
