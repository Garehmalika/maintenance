"""Charge le jeu Azure Predictive Maintenance dans PostgreSQL.

Les dates sont décalées pour que la dernière mesure de télémétrie tombe sur
l'heure courante : la démo paraît « en direct ».

Prérequis : les 5 fichiers CSV de Kaggle dans data/raw/
    PdM_machines.csv, PdM_telemetry.csv, PdM_errors.csv,
    PdM_maint.csv, PdM_failures.csv

Usage : python data/load_dataset.py [--raw-dir data/raw]
Le script est idempotent : il vide les tables avant de les recharger.
"""

from __future__ import annotations

import argparse
import io
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv

RAW_FILES = {
    "machines": "PdM_machines.csv",
    "telemetry": "PdM_telemetry.csv",
    "errors": "PdM_errors.csv",
    "maintenance": "PdM_maint.csv",
    "failures": "PdM_failures.csv",
}

# Colonnes Kaggle -> colonnes de la base, dans l'ordre de la table
COLUMN_MAPS: dict[str, dict[str, str]] = {
    "machines": {"machineID": "machine_id", "model": "model", "age": "age"},
    "telemetry": {
        "machineID": "machine_id",
        "datetime": "ts",
        "volt": "volt",
        "rotate": "rotate",
        "pressure": "pressure",
        "vibration": "vibration",
    },
    "errors": {"machineID": "machine_id", "datetime": "ts", "errorID": "error_id"},
    "maintenance": {"machineID": "machine_id", "datetime": "ts", "comp": "component"},
    "failures": {"machineID": "machine_id", "datetime": "ts", "failure": "component"},
}

LOAD_ORDER = ["machines", "telemetry", "errors", "maintenance", "failures"]


def read_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    missing = [f for f in RAW_FILES.values() if not (raw_dir / f).exists()]
    if missing:
        raise SystemExit(
            f"Fichiers manquants dans {raw_dir} : {', '.join(missing)}\n"
            "Télécharge le jeu « Microsoft Azure Predictive Maintenance » sur Kaggle."
        )
    frames: dict[str, pd.DataFrame] = {}
    for table, filename in RAW_FILES.items():
        df = pd.read_csv(raw_dir / filename)
        df = df.rename(columns=COLUMN_MAPS[table])[list(COLUMN_MAPS[table].values())]
        if "ts" in df.columns:
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
        frames[table] = df
    return frames


def compute_shift(telemetry: pd.DataFrame, now: datetime | None = None) -> pd.Timedelta:
    """Décalage à appliquer pour que la dernière mesure tombe sur l'heure courante."""
    now = now or datetime.now(timezone.utc)
    target = pd.Timestamp(now).floor("h")
    last = pd.Timestamp(telemetry["ts"].max())
    return pd.Timedelta(target - last)


def shift_dates(frames: dict[str, pd.DataFrame], delta: pd.Timedelta) -> None:
    for df in frames.values():
        if "ts" in df.columns:
            df["ts"] = df["ts"] + delta


def copy_frame(cur: psycopg.Cursor[tuple[object, ...]], table: str, df: pd.DataFrame) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, date_format="%Y-%m-%d %H:%M:%S+00")
    buf.seek(0)
    cols = ", ".join(df.columns)
    with cur.copy(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv)") as copy:
        while chunk := buf.read(1 << 20):
            copy.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path(__file__).parent / "raw")
    args = parser.parse_args()

    load_dotenv()
    frames = read_raw(args.raw_dir)
    delta = compute_shift(frames["telemetry"])
    shift_dates(frames, delta)
    print(f"Décalage des dates : {delta}")

    conninfo = (
        f"host={os.environ.get('POSTGRES_HOST', 'localhost')} "
        f"port={os.environ.get('POSTGRES_PORT', '5434')} "
        f"dbname={os.environ['POSTGRES_DB']} "
        f"user={os.environ['POSTGRES_USER']} "
        f"password={os.environ['POSTGRES_PASSWORD']}"
    )
    with psycopg.connect(conninfo) as conn, conn.cursor() as cur:
        # work_orders dépend de machines : on le vide aussi (données de démo uniquement)
        cur.execute(
            "TRUNCATE work_orders, failures, maintenance, errors, telemetry, machines "
            "RESTART IDENTITY"
        )
        for table in LOAD_ORDER:
            copy_frame(cur, table, frames[table])
            print(f"  {table:<12} {len(frames[table]):>9,} lignes")
        cur.execute("ANALYZE")
    print("Chargement terminé.")


if __name__ == "__main__":
    main()
