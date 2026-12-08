"""Configuration de l'agent (lue dans .env)."""

from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from agent.graph import DEFAULT_MAX_STEPS
from agent.llm import Provider

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    llm_provider: Provider = "google"
    llm_model: str | None = None

    # Clés d'API (SecretStr : jamais affichées dans les logs ni les messages d'erreur)
    google_api_key: SecretStr | None = None
    nvidia_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    sambanova_api_key: SecretStr | None = None

    # URL du serveur MCP plant-data (ex. http://localhost:8101/mcp). Vide : le serveur est
    # lancé dans le même processus, pratique en local et dans les tests.
    plant_data_mcp_url: str | None = None

    # Garde-fous
    max_steps: int = DEFAULT_MAX_STEPS
    tool_timeout_seconds: float = 30.0
    request_timeout_seconds: float = 240.0

    def api_key(self) -> str | None:
        key = getattr(self, f"{self.llm_provider}_api_key")
        return key.get_secret_value() if key else None
