"""Validation des entrées de l'API (sans base ni modèle : le lifespan n'est pas lancé)."""

import pytest
from fastapi.testclient import TestClient

from model_api.main import app

client = TestClient(app)


@pytest.mark.parametrize(
    "payload",
    [
        {"machine_id": 0},                        # identifiant invalide
        {"machine_id": "abc"},                    # mauvais type
        {"machine_id": 42, "horizon_hours": 48},  # horizon non supporté
        {"machine_id": 42, "as_of": "hier"},      # date illisible
        {},                                       # machine_id manquant
    ],
)
def test_invalid_requests_are_rejected(payload: dict[str, object]) -> None:
    assert client.post("/predict", json=payload).status_code == 422
