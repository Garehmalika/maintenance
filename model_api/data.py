"""Lecture des données depuis PostgreSQL (rôle en lecture seule, requêtes paramétrées)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import psycopg

from model_api.features import LOOKBACK, TS_DTYPE


def fetch_df(conn: psycopg.Connection[Any], sql: str, params: dict[str, Any] | None = None
             ) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql, params)  # requêtes constantes du module, paramètres liés
        cols = [d.name for d in cur.description or []]
        df = pd.DataFrame(cur.fetchall(), columns=cols)
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], utc=True).astype(TS_DTYPE)
    for col in ("volt", "rotate", "pressure", "vibration"):
        if col in df.columns:
            df[col] = df[col].astype("float64")
    return df


def load_all(conn: psycopg.Connection[Any]) -> dict[str, pd.DataFrame]:
    """Toutes les tables utiles à l'entraînement."""
    return {
        "machines": fetch_df(conn, "SELECT machine_id, model, age FROM machines"),
        "telemetry": fetch_df(
            conn, "SELECT machine_id, ts, volt, rotate, pressure, vibration FROM telemetry"
        ),
        "errors": fetch_df(conn, "SELECT machine_id, ts, error_id FROM errors"),
        "maintenance": fetch_df(conn, "SELECT machine_id, ts, component FROM maintenance"),
        "failures": fetch_df(conn, "SELECT machine_id, ts, component FROM failures"),
    }


def load_machine_window(
    conn: psycopg.Connection[Any], machine_id: int, as_of: datetime
) -> dict[str, pd.DataFrame]:
    """Le strict nécessaire pour prédire sur une machine à l'instant as_of."""
    p = {"m": machine_id, "t": as_of, "start": as_of - LOOKBACK.to_pytimedelta()}
    return {
        "machines": fetch_df(
            conn, "SELECT machine_id, model, age FROM machines WHERE machine_id = %(m)s", p
        ),
        "telemetry": fetch_df(
            conn,
            "SELECT machine_id, ts, volt, rotate, pressure, vibration FROM telemetry "
            "WHERE machine_id = %(m)s AND ts > %(start)s AND ts <= %(t)s",
            p,
        ),
        "errors": fetch_df(
            conn,
            "SELECT machine_id, ts, error_id FROM errors "
            "WHERE machine_id = %(m)s AND ts > %(start)s AND ts <= %(t)s",
            p,
        ),
        "maintenance": fetch_df(
            conn,
            "SELECT machine_id, ts, component FROM maintenance "
            "WHERE machine_id = %(m)s AND ts <= %(t)s",
            p,
        ),
    }


def latest_measure(conn: psycopg.Connection[Any], machine_id: int) -> datetime | None:
    with conn.cursor() as cur:
        cur.execute("SELECT max(ts) FROM telemetry WHERE machine_id = %(m)s", {"m": machine_id})
        row = cur.fetchone()
    return row[0] if row else None
