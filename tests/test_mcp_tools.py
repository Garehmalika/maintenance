"""Adaptateur MCP -> LangChain, avec le vrai serveur plant-data en mémoire."""

from typing import Any

import pytest
from mcp import Client

from agent.mcp_tools import ERROR_PREFIX, load_mcp_tools, portable_schema
from mcp_servers.plant_data.server import mcp


def test_numeric_enum_moves_to_description() -> None:
    schema = {"type": "object", "properties": {
        "horizon_hours": {"type": "integer", "enum": [24, 72], "description": "Horizon"},
        "signal": {"type": "string", "enum": ["volt", "rotate"]}}}
    out = portable_schema(schema)
    horizon = out["properties"]["horizon_hours"]
    assert "enum" not in horizon
    assert horizon["description"] == "Horizon Valeurs possibles : 24, 72."
    assert out["properties"]["signal"]["enum"] == ["volt", "rotate"]  # chaînes : inchangé
    assert schema["properties"]["horizon_hours"]["enum"] == [24, 72]  # original intact


def test_nested_schemas_are_cleaned() -> None:
    schema: dict[str, Any] = {"anyOf": [{"enum": [1, 2]}, {"type": "null"}]}
    assert "enum" not in portable_schema(schema)["anyOf"][0]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_tools_are_exposed_and_errors_returned_as_text() -> None:
    async with Client(mcp) as client:
        tools = {t.name: t for t in await load_mcp_tools(client)}
        assert len(tools) == 5
        # Une erreur de l'outil n'interrompt pas l'agent : elle lui est renvoyée en texte
        out = await tools["get_machine_info"].ainvoke({"machine_id": 999})
    assert out.startswith(ERROR_PREFIX)
    assert "inconnue" in out
