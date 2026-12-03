"""API du modèle de risque de panne.

Lancement : uvicorn model_api.main:app --port 8001

Les modèles servis sont ceux qui portent l'alias « champion » dans le registre MLflow.
Chaque réponse indique la version du modèle qui l'a produite (traçabilité).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import mlflow
import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from model_api.data import latest_measure, load_machine_window
from model_api.features import FEATURE_COLUMNS, build_features
from model_api.settings import get_settings
from model_api.train import CHAMPION, HORIZONS, registered_name


@dataclass
class LoadedModel:
    name: str
    version: str
    model: Any


MODELS: dict[int, LoadedModel] = {}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    client = MlflowClient()
    for horizon in HORIZONS:
        name = registered_name(horizon)
        version = client.get_model_version_by_alias(name, CHAMPION)
        model = mlflow.xgboost.load_model(f"models:/{name}@{CHAMPION}")
        MODELS[horizon] = LoadedModel(name=name, version=str(version.version), model=model)
    yield
    MODELS.clear()


app = FastAPI(title="Maintenance copilot — modèle de risque de panne", lifespan=lifespan)


class PredictRequest(BaseModel):
    machine_id: int = Field(ge=1, description="Identifiant de la machine")
    horizon_hours: Literal[24, 72] = Field(24, description="Horizon de prédiction")
    as_of: datetime | None = Field(
        None, description="Instant de la prédiction (UTC). Par défaut : dernière mesure."
    )


class ComponentRisk(BaseModel):
    component: str
    probability: float = Field(ge=0, le=1)


class PredictResponse(BaseModel):
    machine_id: int
    horizon_hours: int
    as_of: datetime
    model_name: str
    model_version: str
    risks: list[ComponentRisk] = Field(description="Triés du plus risqué au moins risqué")


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if len(MODELS) == len(HORIZONS) else "degraded",
        "models": {f"{h}h": f"{m.name} v{m.version}" for h, m in MODELS.items()},
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    loaded = MODELS[req.horizon_hours]
    with psycopg.connect(get_settings().reader_conninfo()) as conn:
        last = latest_measure(conn, req.machine_id)
        if last is None:
            raise HTTPException(404, f"Machine {req.machine_id} inconnue ou sans télémétrie.")
        as_of = pd.Timestamp(req.as_of or last)
        as_of = (as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of).floor("h")
        if as_of > pd.Timestamp(last):
            raise HTTPException(
                422, f"as_of ({as_of}) est après la dernière mesure disponible ({last})."
            )
        frames = load_machine_window(conn, req.machine_id, as_of.to_pydatetime())

    point = pd.DataFrame({"machine_id": [req.machine_id], "ts": [as_of]})
    feats = build_features(**frames, points=point)
    if feats.empty:
        raise HTTPException(
            422, f"Pas de mesure pour la machine {req.machine_id} à {as_of} (hors période ?)."
        )

    proba = loaded.model.predict_proba(feats[FEATURE_COLUMNS])[:, 1]
    risks = sorted(
        (ComponentRisk(component=c, probability=round(float(p), 4))
         for c, p in zip(feats["component"], proba, strict=True)),
        key=lambda r: r.probability,
        reverse=True,
    )
    return PredictResponse(
        machine_id=req.machine_id,
        horizon_hours=req.horizon_hours,
        as_of=as_of.to_pydatetime(),
        model_name=loaded.name,
        model_version=loaded.version,
        risks=risks,
    )
