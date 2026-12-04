"""Configuration du serveur MCP plant-data."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PlantDataSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    postgres_host: str = "localhost"
    postgres_port: int = 5434
    postgres_db: str = "maintenance"
    plant_reader_password: str

    model_api_url: str = "http://localhost:8001"

    # Garde-fous : délai maximal par requête SQL et par appel à l'API du modèle
    sql_timeout_ms: int = 5000
    http_timeout_seconds: float = 10.0

    def conninfo(self) -> str:
        # Rôle en lecture seule : même un bug ne peut rien modifier dans la base
        return (
            f"host={self.postgres_host} port={self.postgres_port} "
            f"dbname={self.postgres_db} user=plant_reader "
            f"password={self.plant_reader_password} "
            f"options='-c statement_timeout={self.sql_timeout_ms} "
            f"-c default_transaction_read_only=on'"
        )


@lru_cache
def get_settings() -> PlantDataSettings:
    return PlantDataSettings()  # type: ignore[call-arg]  # valeurs lues dans l'environnement
