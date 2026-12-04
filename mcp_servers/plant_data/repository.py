"""Accès à la base pour plant-data : requêtes paramétrées uniquement, aucun SQL libre."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import psycopg
from psycopg.rows import dict_row

from mcp_servers.plant_data.settings import get_settings


def connect() -> psycopg.Connection[dict[str, Any]]:
    return psycopg.connect(get_settings().conninfo(), row_factory=dict_row)


def get_machine(conn: psycopg.Connection[dict[str, Any]], machine_id: int
                ) -> dict[str, Any] | None:
    return conn.execute(
        "SELECT machine_id, model, age FROM machines WHERE machine_id = %(m)s",
        {"m": machine_id},
    ).fetchone()


def machine_id_range(conn: psycopg.Connection[dict[str, Any]]) -> tuple[int, int]:
    row = conn.execute("SELECT min(machine_id) AS lo, max(machine_id) AS hi FROM machines"
                       ).fetchone()
    assert row is not None
    return int(row["lo"]), int(row["hi"])


def telemetry_bounds(conn: psycopg.Connection[dict[str, Any]], machine_id: int
                     ) -> tuple[datetime, datetime] | None:
    row = conn.execute(
        "SELECT min(ts) AS first, max(ts) AS last FROM telemetry WHERE machine_id = %(m)s",
        {"m": machine_id},
    ).fetchone()
    if row is None or row["first"] is None:
        return None
    return row["first"], row["last"]


def fleet_reference_time(conn: psycopg.Connection[dict[str, Any]]) -> datetime:
    """Dernière mesure de toute la flotte : le « maintenant » des données."""
    row = conn.execute("SELECT max(ts) AS now FROM telemetry").fetchone()
    assert row is not None
    return row["now"]  # type: ignore[no-any-return]


def get_telemetry(conn: psycopg.Connection[dict[str, Any]], machine_id: int,
                  start: datetime, end: datetime) -> pd.DataFrame:
    rows = conn.execute(
        "SELECT ts, volt, rotate, pressure, vibration FROM telemetry "
        "WHERE machine_id = %(m)s AND ts >= %(s)s AND ts <= %(e)s ORDER BY ts",
        {"m": machine_id, "s": start, "e": end},
    ).fetchall()
    df = pd.DataFrame(rows, columns=["ts", "volt", "rotate", "pressure", "vibration"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def last_replacements(conn: psycopg.Connection[dict[str, Any]], machine_id: int
                      ) -> list[dict[str, Any]]:
    return conn.execute(
        "SELECT DISTINCT ON (component) component, ts FROM maintenance "
        "WHERE machine_id = %(m)s ORDER BY component, ts DESC",
        {"m": machine_id},
    ).fetchall()


def last_failure(conn: psycopg.Connection[dict[str, Any]], machine_id: int
                 ) -> dict[str, Any] | None:
    return conn.execute(
        "SELECT component, ts FROM failures WHERE machine_id = %(m)s "
        "ORDER BY ts DESC LIMIT 1",
        {"m": machine_id},
    ).fetchone()


_EVENT_QUERIES = {
    "error": "SELECT 'error' AS type, ts, error_id AS detail FROM errors",
    "maintenance": "SELECT 'maintenance' AS type, ts, component AS detail FROM maintenance",
    "failure": "SELECT 'failure' AS type, ts, component AS detail FROM failures",
}


def get_events(conn: psycopg.Connection[dict[str, Any]], machine_id: int,
               event_types: list[str], since: datetime | None, until: datetime,
               limit: int) -> list[dict[str, Any]]:
    """Événements les plus récents, tous types confondus. Les types viennent d'une liste fermée."""
    parts = [
        f"{_EVENT_QUERIES[t]} WHERE machine_id = %(m)s "
        "AND ts <= %(until)s AND (%(since)s::timestamptz IS NULL OR ts >= %(since)s)"
        for t in event_types
    ]
    sql = " UNION ALL ".join(parts) + " ORDER BY ts DESC, type LIMIT %(limit)s"
    return conn.execute(
        sql, {"m": machine_id, "since": since, "until": until, "limit": limit}
    ).fetchall()


def count_events(conn: psycopg.Connection[dict[str, Any]], machine_id: int,
                 since: datetime | None, until: datetime) -> dict[str, int]:
    row = conn.execute(
        "SELECT "
        " (SELECT count(*) FROM errors WHERE machine_id = %(m)s AND ts <= %(u)s"
        "   AND (%(s)s::timestamptz IS NULL OR ts >= %(s)s)) AS errors,"
        " (SELECT count(*) FROM maintenance WHERE machine_id = %(m)s AND ts <= %(u)s"
        "   AND (%(s)s::timestamptz IS NULL OR ts >= %(s)s)) AS maintenance,"
        " (SELECT count(*) FROM failures WHERE machine_id = %(m)s AND ts <= %(u)s"
        "   AND (%(s)s::timestamptz IS NULL OR ts >= %(s)s)) AS failures",
        {"m": machine_id, "s": since, "u": until},
    ).fetchone()
    assert row is not None
    return {k: int(v) for k, v in row.items()}
