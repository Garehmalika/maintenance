"""Outils MCP plant-data, appelés via un vrai client MCP.

Ces tests utilisent la base locale (docker compose) : ils sont ignorés si elle est éteinte.
L'API du modèle est simulée, pour tester le serveur MCP seul.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import psycopg
import pytest
from mcp import Client

from mcp_servers.plant_data import server
from mcp_servers.plant_data.repository import connect


def _db_available() -> bool:
    try:
        with connect():
            return True
    except (psycopg.OperationalError, Exception):
        return False


pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(not _db_available(), reason="base PostgreSQL locale non démarrée"),
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def call(name: str, args: dict[str, Any]) -> tuple[bool, Any]:
    async with Client(server.mcp) as client:
        result = await client.call_tool(name, args)
    if result.is_error:
        return True, result.content[0].text  # type: ignore[union-attr]
    return False, result.structured_content


async def test_five_read_only_tools() -> None:
    async with Client(server.mcp) as client:
        tools = (await client.list_tools()).tools
    assert sorted(t.name for t in tools) == sorted([
        "get_machine_info", "query_telemetry", "detect_anomalies",
        "get_maintenance_history", "predict_failure_risk"])
    assert all(t.annotations and t.annotations.read_only_hint for t in tools)


async def test_machine_info() -> None:
    err, out = await call("get_machine_info", {"machine_id": 42})
    assert not err
    assert out["model"].startswith("model")
    assert out["reference_time"] >= out["telemetry_to"]
    assert len(out["last_replacement_by_component"]) <= 4


@pytest.mark.parametrize(("tool", "args", "message"), [
    ("get_machine_info", {"machine_id": 999}, "inconnue"),
    ("get_machine_info", {"machine_id": 0}, "greater"),
    ("query_telemetry", {"machine_id": 42, "start": "2026-01-01T00:00:00Z",
                         "end": "2026-03-01T00:00:00Z"}, "72 h"),
    ("query_telemetry", {"machine_id": 42, "start": "2026-03-02T00:00:00Z",
                         "end": "2026-03-01T00:00:00Z"}, "doit précéder"),
    ("query_telemetry", {"machine_id": 42, "start": "2010-01-01T00:00:00Z",
                         "end": "2010-01-02T00:00:00Z"}, "Données disponibles"),
    ("query_telemetry", {"machine_id": 42, "signals": ["temperature"]}, "validation"),
    ("detect_anomalies", {"machine_id": 42, "window_hours": 5000}, "validation"),
    ("get_maintenance_history", {"machine_id": 42, "limit": 1000}, "validation"),
])
async def test_clear_errors(tool: str, args: dict[str, Any], message: str) -> None:
    err, text = await call(tool, args)
    assert err
    assert message in text


async def test_telemetry_is_summarized() -> None:
    err, out = await call("query_telemetry", {"machine_id": 42, "aggregation": "day",
                                              "start": "2026-10-01T00:00:00Z",
                                              "end": "2026-10-31T00:00:00Z"})
    assert not err
    assert set(out["signals"]) == {"volt", "rotate", "pressure", "vibration"}
    assert len(out["signals"]["volt"]["series"]) <= 31


SIGNATURE = {"comp1": "volt", "comp2": "rotate", "comp3": "pressure", "comp4": "vibration"}


async def test_anomaly_before_real_failures() -> None:
    """Sur 40 pannes réelles, le signal caractéristique du composant doit être signalé
    dans les 24 h précédentes. Mesuré : 83 % ; garde-fou de non-régression : 70 %."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT machine_id, ts, component FROM failures "
            "WHERE ts > (SELECT min(ts) FROM telemetry) + interval '40 days' "
            "ORDER BY ts DESC LIMIT 40").fetchall()
    detected = 0
    for row in rows:
        err, out = await call("detect_anomalies", {
            "machine_id": row["machine_id"], "end": row["ts"].isoformat()})
        assert not err
        detected += any(a["signal"] == SIGNATURE[row["component"]] for a in out["anomalies"])
    rate = detected / len(rows)
    assert rate >= 0.70, f"signal attendu détecté avant {detected}/{len(rows)} pannes"


async def test_history_is_sorted_and_counted() -> None:
    err, out = await call("get_maintenance_history",
                          {"machine_id": 42, "limit": 10, "event_types": ["failure"]})
    assert not err
    assert all(e["type"] == "failure" for e in out["events"])
    dates = [e["ts"] for e in out["events"]]
    assert dates == sorted(dates, reverse=True)
    assert out["truncated"] == (out["totals"]["failures"] > len(out["events"]))


@pytest.fixture
def fake_model_api() -> Iterator[list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if body["machine_id"] == 999:
            return httpx.Response(404, json={"detail": "Machine 999 inconnue"})
        return httpx.Response(200, json={
            "machine_id": body["machine_id"], "horizon_hours": body["horizon_hours"],
            "as_of": "2026-12-02T11:00:00Z", "model_name": "failure-risk-24h",
            "model_version": "3",
            "risks": [{"component": "comp2", "probability": 0.8},
                      {"component": "comp1", "probability": 0.1}]})

    server.HTTP_TRANSPORT = httpx.MockTransport(handler)
    yield calls
    server.HTTP_TRANSPORT = None


async def test_predict_forwards_to_model_api(fake_model_api: list[dict[str, Any]]) -> None:
    err, out = await call("predict_failure_risk", {"machine_id": 42, "horizon_hours": 72})
    assert not err
    assert fake_model_api == [{"machine_id": 42, "horizon_hours": 72}]
    assert out["model_version"] == "3"
    assert out["risks"][0]["component"] == "comp2"

    err, text = await call("predict_failure_risk", {"machine_id": 999})
    assert err and "Machine 999 inconnue" in text


async def test_predict_when_model_api_is_down() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    server.HTTP_TRANSPORT = httpx.MockTransport(down)
    try:
        err, text = await call("predict_failure_risk", {"machine_id": 42})
    finally:
        server.HTTP_TRANSPORT = None
    assert err and "indisponible" in text
