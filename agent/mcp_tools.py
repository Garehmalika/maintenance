"""Adaptateur MCP -> outils LangChain.

Pourquoi un adaptateur maison : langchain-mcp-adapters (0.3.x) exige mcp<2, alors que nos
serveurs utilisent le SDK MCP v2. Le besoin est simple : exposer chaque outil MCP comme
un outil LangChain qui appelle le serveur via une session MCP ouverte.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from mcp import Client

ERROR_PREFIX = "ERREUR DE L'OUTIL : "


def _result_text(result: Any) -> str:
    if result.structured_content is not None:
        return json.dumps(result.structured_content, ensure_ascii=False)
    return "\n".join(getattr(c, "text", "") for c in result.content)


def portable_schema(schema: Any) -> Any:
    """Rend un schéma JSON acceptable par tous les fournisseurs.

    Gemini n'accepte que des `enum` de chaînes : un `enum` numérique (ex. horizon 24 ou 72)
    est retiré et ses valeurs passent dans la description. Le serveur MCP continue de
    valider strictement les arguments : seule la présentation au modèle change.
    """
    if isinstance(schema, list):
        return [portable_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: portable_schema(v) for k, v in schema.items()}
    enum = out.get("enum")
    if isinstance(enum, list) and not all(isinstance(v, str) for v in enum):
        del out["enum"]
        allowed = ", ".join(str(v) for v in enum)
        desc = out.get("description", "")
        out["description"] = f"{desc} Valeurs possibles : {allowed}.".strip()
    return out


def _make_tool(client: Client, name: str, description: str, schema: dict[str, Any],
               timeout_seconds: float) -> BaseTool:
    async def call(**kwargs: Any) -> str:
        # Les arguments absents ne sont pas envoyés : le serveur applique ses défauts
        args = {k: v for k, v in kwargs.items() if v is not None}
        try:
            result = await asyncio.wait_for(client.call_tool(name, args), timeout_seconds)
        except asyncio.TimeoutError:
            return (f"{ERROR_PREFIX}l'outil {name} n'a pas répondu en {timeout_seconds:.0f} s. "
                    "Poursuis sans ce résultat et signale-le.")
        text = _result_text(result)
        # Une erreur est renvoyée au modèle comme texte : il peut corriger et réessayer
        return f"{ERROR_PREFIX}{text}" if result.is_error else text

    return StructuredTool(
        name=name,
        description=description,
        args_schema=portable_schema(schema),
        coroutine=call,
    )


async def load_mcp_tools(client: Client, timeout_seconds: float = 30.0) -> list[BaseTool]:
    """Outils LangChain pour une session MCP déjà ouverte (async with Client(...))."""
    listed = (await client.list_tools()).tools
    return [_make_tool(client, t.name, t.description or "", t.input_schema, timeout_seconds)
            for t in listed]
