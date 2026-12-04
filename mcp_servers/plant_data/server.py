"""Serveur MCP plant-data : capteurs, anomalies, historique et risque de panne.

Cinq outils, tous en LECTURE SEULE. L'agent ne voit jamais la base directement :
chaque outil exécute une requête paramétrée et renvoie un résumé, pas des milliers de lignes.

Lancement :
    python -m mcp_servers.plant_data.server                    # stdio (client local)
    python -m mcp_servers.plant_data.server --transport http   # http://localhost:8101/mcp
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from typing import Annotated, Any, Literal

import httpx
import pandas as pd
import psycopg
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

from mcp_servers.plant_data import analysis, repository
from mcp_servers.plant_data.analysis import Aggregation, Signal
from mcp_servers.plant_data.settings import get_settings

INSTRUCTIONS = """\
Données d'usine (flotte de machines industrielles), en lecture seule.
- Les données s'arrêtent à la dernière mesure disponible (`reference_time` renvoyé par
  get_machine_info) : c'est le « maintenant » à utiliser pour « cette nuit », « hier », etc.
- Toutes les dates sont en UTC, au format ISO 8601.
- Signaux : volt (tension), rotate (rotation), pressure (pression), vibration.
- Composants : comp1 à comp4. Codes d'erreur : error1 à error5.
"""

mcp = MCPServer("plant-data", instructions=INSTRUCTIONS)
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

MachineId = Annotated[int, Field(ge=1, description="Identifiant de la machine, ex. 42")]
MAX_HOURLY_SPAN = timedelta(hours=72)
MAX_SPAN = timedelta(days=90)

# Remplaçable dans les tests pour simuler l'API du modèle
HTTP_TRANSPORT: httpx.BaseTransport | None = None


# --------------------------------------------------------------------------- utilitaires

def _utc(dt: datetime) -> datetime:
    ts = pd.Timestamp(dt)
    utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    result: datetime = utc.to_pydatetime()
    return result


def _iso(dt: datetime | None) -> str | None:
    return None if dt is None else pd.Timestamp(dt).tz_convert("UTC").isoformat()


def _connect() -> psycopg.Connection[dict[str, Any]]:
    try:
        return repository.connect()
    except psycopg.OperationalError as exc:
        raise ToolError("Base de données injoignable. Réessaie plus tard.") from exc


def _require_machine(conn: psycopg.Connection[dict[str, Any]], machine_id: int
                     ) -> tuple[dict[str, Any], datetime, datetime]:
    machine = repository.get_machine(conn, machine_id)
    if machine is None:
        lo, hi = repository.machine_id_range(conn)
        raise ToolError(f"Machine {machine_id} inconnue. Identifiants valides : {lo} à {hi}.")
    bounds = repository.telemetry_bounds(conn, machine_id)
    if bounds is None:
        raise ToolError(f"Aucune télémétrie pour la machine {machine_id}.")
    return machine, bounds[0], bounds[1]


# --------------------------------------------------------------------------- schémas de sortie

class ComponentDate(BaseModel):
    component: str
    ts: str


class MachineInfo(BaseModel):
    machine_id: int
    model: str
    age_years: int
    reference_time: str = Field(description="Dernière mesure de la flotte : le « maintenant »")
    telemetry_from: str
    telemetry_to: str
    last_replacement_by_component: list[ComponentDate]
    last_failure: ComponentDate | None


class SignalSummary(BaseModel):
    mean: float
    min: float
    max: float
    std: float
    trend_per_day: float | None = Field(
        description="Pente de la régression linéaire, par jour (null si période < 24 h)")
    series: list[dict[str, Any]] = Field(description="Moyennes par heure ou par jour")


class TelemetrySummary(BaseModel):
    machine_id: int
    start: str
    end: str
    aggregation: Aggregation
    n_measures: int
    signals: dict[str, SignalSummary]


class Anomaly(BaseModel):
    signal: str
    start: str
    end: str
    duration_hours: int
    peak_time: str
    deviation_sigma: float = Field(description="Écart à la normale, en écarts-types")
    direction: Literal["hausse", "baisse"]
    rolling_mean_24h_at_peak: float
    normal_mean: float
    normal_std: float


class AnomalyReport(BaseModel):
    machine_id: int
    window_start: str
    window_end: str
    method: str
    min_sigma: float
    anomalies: list[Anomaly]


class Event(BaseModel):
    type: Literal["error", "maintenance", "failure"]
    ts: str
    detail: str = Field(description="Code d'erreur ou composant concerné")


class MaintenanceHistory(BaseModel):
    machine_id: int
    since: str | None
    until: str
    totals: dict[str, int] = Field(description="Nombre total d'événements sur la période")
    events: list[Event] = Field(description="Du plus récent au plus ancien")
    truncated: bool = Field(description="Vrai si d'autres événements existent au-delà de limit")


class ComponentRisk(BaseModel):
    component: str
    probability: float


class FailureRisk(BaseModel):
    machine_id: int
    horizon_hours: int
    as_of: str
    model_name: str
    model_version: str
    risks: list[ComponentRisk] = Field(description="Du plus risqué au moins risqué")


# --------------------------------------------------------------------------- outils

@mcp.tool(annotations=READ_ONLY)
def get_machine_info(machine_id: MachineId) -> MachineInfo:
    """Fiche d'une machine : modèle, âge, période de données, derniers remplacements de
    chaque composant et dernière panne. À appeler en premier pour connaître `reference_time`."""
    with _connect() as conn:
        machine, first, last = _require_machine(conn, machine_id)
        failure = repository.last_failure(conn, machine_id)
        return MachineInfo(
            machine_id=machine_id,
            model=machine["model"],
            age_years=machine["age"],
            reference_time=_iso(repository.fleet_reference_time(conn)) or "",
            telemetry_from=_iso(first) or "",
            telemetry_to=_iso(last) or "",
            last_replacement_by_component=[
                ComponentDate(component=r["component"], ts=_iso(r["ts"]) or "")
                for r in repository.last_replacements(conn, machine_id)
            ],
            last_failure=None if failure is None else ComponentDate(
                component=failure["component"], ts=_iso(failure["ts"]) or ""),
        )


@mcp.tool(annotations=READ_ONLY)
def query_telemetry(
    machine_id: MachineId,
    start: Annotated[datetime | None, Field(
        description="Début (UTC, ISO 8601). Défaut : 24 h avant `end`.")] = None,
    end: Annotated[datetime | None, Field(
        description="Fin (UTC, ISO 8601). Défaut : dernière mesure de la machine.")] = None,
    signals: Annotated[list[Signal] | None, Field(
        description="Signaux voulus. Défaut : les quatre.")] = None,
    aggregation: Annotated[Aggregation, Field(
        description="'hour' (période <= 72 h) ou 'day' (période <= 90 jours)")] = "hour",
) -> TelemetrySummary:
    """Résumé des capteurs d'une machine sur une période : moyenne, min, max, écart-type,
    tendance par jour, et série agrégée par heure ou par jour."""
    with _connect() as conn:
        _, first, last = _require_machine(conn, machine_id)
        end_ = _utc(end) if end else last
        start_ = _utc(start) if start else end_ - timedelta(hours=24)
        if start_ >= end_:
            raise ToolError(f"`start` ({_iso(start_)}) doit précéder `end` ({_iso(end_)}).")
        if end_ - start_ > MAX_SPAN:
            raise ToolError("Période trop longue : 90 jours maximum.")
        if aggregation == "hour" and end_ - start_ > MAX_HOURLY_SPAN:
            raise ToolError("Avec aggregation='hour', la période est limitée à 72 h. "
                            "Utilise aggregation='day' ou réduis la période.")
        if end_ < first or start_ > last:
            raise ToolError(f"Aucune donnée sur cette période. Données disponibles "
                            f"du {_iso(first)} au {_iso(last)}.")
        tel = repository.get_telemetry(conn, machine_id, start_, end_)

    if tel.empty:
        raise ToolError("Aucune mesure sur cette période.")
    wanted: list[str] = list(signals) if signals else analysis.SIGNALS
    summary = analysis.summarize(tel, wanted, aggregation)
    return TelemetrySummary(
        machine_id=machine_id,
        start=_iso(tel["ts"].min()) or "",
        end=_iso(tel["ts"].max()) or "",
        aggregation=aggregation,
        n_measures=len(tel),
        signals={k: SignalSummary.model_validate(v) for k, v in summary.items()},
    )


@mcp.tool(annotations=READ_ONLY)
def detect_anomalies(
    machine_id: MachineId,
    window_hours: Annotated[int, Field(
        ge=1, le=720, description="Durée analysée en heures, se terminant à `end`")] = 24,
    end: Annotated[datetime | None, Field(
        description="Fin de la fenêtre (UTC). Défaut : dernière mesure de la machine.")] = None,
    min_sigma: Annotated[float, Field(
        ge=2.0, le=6.0, description="Seuil d'alerte en écarts-types (défaut 3,5)")
    ] = analysis.DEFAULT_MIN_SIGMA,
) -> AnomalyReport:
    """Repère les périodes où un capteur s'écarte de sa normale : la moyenne glissante sur
    24 h est comparée à celle des 30 jours précédant la fenêtre. Une anomalie est un indice,
    pas un diagnostic : croise-la avec l'historique et le risque de panne."""
    with _connect() as conn:
        _, first, last = _require_machine(conn, machine_id)
        end_ = _utc(end) if end else last
        start_ = end_ - timedelta(hours=window_hours)
        if end_ < first or start_ > last:
            raise ToolError(f"Aucune donnée sur cette période. Données disponibles "
                            f"du {_iso(first)} au {_iso(last)}.")
        history_start = start_ - analysis.BASELINE_PERIOD - analysis.ROLLING_WINDOW
        if history_start < first:
            raise ToolError(f"Il faut 31 jours d'historique avant la fenêtre pour définir la "
                            f"normale ; les données commencent le {_iso(first)}.")
        tel = repository.get_telemetry(conn, machine_id, history_start, end_)

    found = analysis.detect_anomalies(tel, pd.Timestamp(start_), pd.Timestamp(end_), min_sigma)
    return AnomalyReport(
        machine_id=machine_id,
        window_start=_iso(start_) or "",
        window_end=_iso(end_) or "",
        method="moyenne glissante 24 h comparée aux 30 jours précédant la fenêtre",
        min_sigma=min_sigma,
        anomalies=[Anomaly.model_validate(a) for a in found],
    )


@mcp.tool(annotations=READ_ONLY)
def get_maintenance_history(
    machine_id: MachineId,
    limit: Annotated[int, Field(ge=1, le=100, description="Nombre max d'événements")] = 20,
    event_types: Annotated[list[Literal["error", "maintenance", "failure"]] | None, Field(
        description="Types voulus. Défaut : les trois.")] = None,
    since: Annotated[datetime | None, Field(
        description="Ne garder que les événements après cette date (UTC)")] = None,
) -> MaintenanceHistory:
    """Historique d'une machine : erreurs (error1-5), remplacements de composants
    (maintenance) et pannes (failure), du plus récent au plus ancien."""
    types: list[str] = list(dict.fromkeys(event_types)) if event_types else [
        "error", "maintenance", "failure"]
    since_ = _utc(since) if since else None
    with _connect() as conn:
        _, _, last = _require_machine(conn, machine_id)
        rows = repository.get_events(conn, machine_id, types, since_, last, limit)
        totals = repository.count_events(conn, machine_id, since_, last)

    key = {"error": "errors", "maintenance": "maintenance", "failure": "failures"}
    selected_total = sum(totals[key[t]] for t in types)
    return MaintenanceHistory(
        machine_id=machine_id,
        since=_iso(since_),
        until=_iso(last) or "",
        totals=totals,
        events=[Event(type=r["type"], ts=_iso(r["ts"]) or "", detail=r["detail"]) for r in rows],
        truncated=selected_total > len(rows),
    )


@mcp.tool(annotations=READ_ONLY)
def predict_failure_risk(
    machine_id: MachineId,
    horizon_hours: Annotated[Literal[24, 72], Field(description="Horizon : 24 ou 72 h")] = 24,
    as_of: Annotated[datetime | None, Field(
        description="Instant de la prédiction (UTC). Défaut : dernière mesure.")] = None,
) -> FailureRisk:
    """Probabilité de panne de chaque composant dans l'horizon donné, calculée par le modèle
    prédictif (XGBoost). La réponse indique la version du modèle utilisée."""
    settings = get_settings()
    payload: dict[str, Any] = {"machine_id": machine_id, "horizon_hours": horizon_hours}
    if as_of:
        payload["as_of"] = _utc(as_of).isoformat()
    try:
        with httpx.Client(base_url=settings.model_api_url, transport=HTTP_TRANSPORT,
                          timeout=settings.http_timeout_seconds) as client:
            resp = client.post("/predict", json=payload)
    except httpx.HTTPError as exc:
        raise ToolError("Le service de prédiction est indisponible. Réponds sans le risque "
                        "de panne et signale-le.") from exc
    if resp.status_code in (404, 422):
        detail = resp.json().get("detail", resp.text)
        raise ToolError(f"Prédiction impossible : {detail}")
    if resp.status_code != 200:
        raise ToolError(f"Le service de prédiction a répondu {resp.status_code}.")
    return FailureRisk.model_validate(resp.json())


def main() -> None:
    parser = argparse.ArgumentParser(description="Serveur MCP plant-data")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8101)
    args = parser.parse_args()
    if args.transport == "http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
