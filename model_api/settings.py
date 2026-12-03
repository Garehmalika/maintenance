"""Configuration du service de prédiction, lue depuis l'environnement (ou .env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Chemins absolus : le service marche quel que soit le dossier d'où on le lance
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    postgres_host: str = "localhost"
    postgres_port: int = 5434
    postgres_db: str = "maintenance"
    # Le modèle ne fait que lire : il utilise le rôle en lecture seule
    plant_reader_password: str

    mlflow_tracking_uri: str = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"

    def reader_conninfo(self) -> str:
        return (
            f"host={self.postgres_host} port={self.postgres_port} "
            f"dbname={self.postgres_db} user=plant_reader "
            f"password={self.plant_reader_password}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # valeurs fournies par l'environnement
