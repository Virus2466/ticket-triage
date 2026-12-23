"""Pytest smoke tests for the Support Ticket Triage FastAPI service."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    log_path = tmp_path / "predictions.jsonl"
    db_path = tmp_path / "predictions.db"
    monkeypatch.setenv("PREDICTIONS_LOG_PATH", str(log_path))
    monkeypatch.setenv("PREDICTIONS_DB_PATH", str(db_path))
    monkeypatch.delenv("CONFIDENCE_THRESHOLD", raising=False)
    api.reset_predictor()
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert isinstance(data["model_version"], str) and len(data["model_version"]) > 0
    assert 0.0 <= data["confidence_threshold"] <= 1.0


def test_triage_schema_and_types(client: TestClient) -> None:
    payload = {
        "ticket_id": "T-104",
        "subject": "Card charged twice on invoice",
        "body": "Checkout kept failing and my card was charged twice. Please refund the duplicate charge.",
        "channel": "email",
        "plan_tier": "pro",
    }
    resp = client.post("/triage", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    expected_keys = {
        "ticket_id", "team", "priority", "confidence",
        "needs_review", "top_terms", "latency_ms",
    }
    assert set(data.keys()) == expected_keys
    assert data["ticket_id"] == "T-104"
    assert isinstance(data["team"], str) and data["team"]
    assert isinstance(data["priority"], str) and data["priority"]
    assert isinstance(data["confidence"], float) and 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["needs_review"], bool)
    assert isinstance(data["top_terms"], list)
    assert isinstance(data["latency_ms"], float) and data["latency_ms"] >= 0.0


def test_empty_inputs_handled_gracefully(client: TestClient) -> None:
    for body_payload in [
        {"ticket_id": "T-EMPTY-1", "subject": "", "body": ""},
        {"ticket_id": "T-EMPTY-2", "subject": "   ", "body": "\n\t  "},
    ]:
        resp = client.post("/triage", json=body_payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["needs_review"] is True
        assert data["top_terms"] == []


def test_needs_review_low_confidence_trigger(client: TestClient) -> None:
    resp = client.post(
        "/triage",
        json={
            "ticket_id": "T-VAGUE",
            "subject": "blorp flibber",
            "body": "xyzzy quux wobble unclear request maybe later",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["confidence"] < 0.70
    assert data["needs_review"] is True


def test_needs_review_urgent_p0_trigger(client: TestClient) -> None:
    resp = client.post(
        "/triage",
        json={
            "ticket_id": "T-P0",
            "subject": "Complete production outage - API returning 503",
            "body": "Service down for all users in our workspace right now. Critical crash loop.",
            "channel": "email",
            "plan_tier": "enterprise",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["priority"] == "urgent"
    assert data["needs_review"] is True


def test_latency_p95_within_budget(client: TestClient) -> None:
    latencies: list[float] = []
    for i in range(20):
        resp = client.post(
            "/triage",
            json={
                "ticket_id": f"T-LAT-{i}",
                "subject": "App crashes on export to PDF",
                "body": "Every time I export a large report the app crashes with a 500 error.",
            },
        )
        assert resp.status_code == 200
        latencies.append(float(resp.json()["latency_ms"]))
    p95 = float(np.percentile(latencies, 95))
    assert p95 < 150.0, f"p95 latency too high: {p95:.2f} ms"


def test_predictions_logged_to_jsonl_and_sqlite_without_pii(
    client: TestClient,
    tmp_path: Path,
) -> None:
    secret_email = "alice.secret@privatecorp.io"
    secret_token = "sk_fake_SuperSecretToken1234567890"
    resp = client.post(
        "/triage",
        json={
            "ticket_id": "T-PII-1",
            "subject": f"API token returning 401 for {secret_email}",
            "body": f"My token {secret_token} stopped working immediately.",
            "channel": "api",
            "plan_tier": "enterprise",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    for term in data["top_terms"]:
        assert secret_email not in term
        assert secret_token not in term

    log_path = tmp_path / "predictions.jsonl"
    assert log_path.exists()
    raw_log = log_path.read_text(encoding="utf-8")
    assert secret_email not in raw_log
    assert secret_token not in raw_log
    parsed = json.loads(raw_log.strip().splitlines()[-1])
    assert parsed["ticket_id"] == "T-PII-1"

    db_path = tmp_path / "predictions.db"
    assert db_path.exists()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT ticket_id, team, priority FROM predictions").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "T-PII-1"
