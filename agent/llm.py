"""Choix du modèle de langage : un seul point d'entrée pour tous les fournisseurs.

Changer de modèle = changer LLM_PROVIDER (et éventuellement LLM_MODEL) dans .env.
Le reste de l'agent ne sait pas quel fournisseur il utilise.

Comparaison prévue (choix vérifiés le 2026-12-07) :
- google : gemini-4-hydrogen            propriétaire, offre gratuite Google AI Studio
- groq   : openai/gpt-oss-120b          open-weight (OpenAI), offre gratuite Groq
- nvidia : nemotron-3-ultra-550b-a55b   open-weight (NVIDIA), gratuit pour le prototypage
SambaNova reste disponible mais exige un moyen de paiement (erreur 402 sans carte).
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

Provider = Literal["google", "groq", "nvidia", "sambanova"]

DEFAULT_MODELS: dict[Provider, str] = {
    # gemini-3.8-flash était saturé (503 / délais) lors des tests du 2026-12-07
    "google": "gemini-4-hydrogen",
    "groq": "openai/gpt-oss-120b",
    "nvidia": "nvidia/nemotron-3-ultra-550b-a55b",
    "sambanova": "gpt-oss-120b",
}

TIMEOUT_SECONDS = 60   # garde-fou : un fournisseur saturé ne bloque pas l'agent
MAX_RETRIES = 2


def make_llm(provider: Provider, model: str | None = None, temperature: float = 0.0,
             api_key: str | None = None) -> BaseChatModel:
    """Instancie le modèle de chat. La clé est passée explicitement (AgentSettings) ;
    à défaut, chaque bibliothèque cherche GOOGLE_API_KEY, NVIDIA_API_KEY, etc."""
    name = model or DEFAULT_MODELS[provider]
    secret = SecretStr(api_key) if api_key else None
    # gpt-oss appelle mieux les outils avec un effort de raisonnement élevé
    effort: Any = "high" if "gpt-oss" in name else None

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=name, temperature=temperature, api_key=api_key,
                                      timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES)
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=name, temperature=temperature, api_key=secret,
                        timeout=TIMEOUT_SECONDS,
                        max_retries=MAX_RETRIES, reasoning_effort=effort)
    if provider == "nvidia":
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
        return ChatNVIDIA(model=name, temperature=temperature, api_key=api_key)
    if provider == "sambanova":
        from langchain_sambanova import ChatSambaNova
        return ChatSambaNova(model=name, temperature=temperature, api_key=secret,
                             reasoning_effort=effort)
    raise ValueError(f"Fournisseur inconnu : {provider}")
