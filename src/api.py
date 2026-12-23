"""FastAPI REST service for Support Ticket Triage & Routing.

Environment variables:
    MODEL_PATH: Path to joblib model bundle (default: models/triage_bundle.joblib)
    PREDICTIONS_LOG_PATH: Path to JSONL prediction log (default: logs/predictions.jsonl)
    PREDICTIONS_DB_PATH: Path to SQLite prediction DB (default: logs/predictions.db)
    CONFIDENCE_THRESHOLD: Optional float override in [0.0, 1.0]
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.predict import TicketPredictor

logger = logging.getLogger("ticket_triage.api")

DEFAULT_MODEL_PATH = "models/triage_bundle.joblib"
DEFAULT_LOG_PATH = "logs/predictions.jsonl"
DEFAULT_DB_PATH = "logs/predictions.db"

_model_lock = threading.Lock()
_log_lock = threading.Lock()
_db_lock = threading.Lock()

_predictor: TicketPredictor | None = None
_predictor_key: tuple[str, float | None] | None = None
_initialized_dbs: set[Path] = set()


def _get_model_path() -> str:
    return os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)


def _get_log_path() -> Path:
    return Path(os.getenv("PREDICTIONS_LOG_PATH", DEFAULT_LOG_PATH))


def _get_db_path() -> Path:
    return Path(os.getenv("PREDICTIONS_DB_PATH", DEFAULT_DB_PATH))


def _get_confidence_threshold() -> float | None:
    raw = os.getenv("CONFIDENCE_THRESHOLD")
    if raw is None or raw.strip() == "":
        return None
    value = float(raw)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"CONFIDENCE_THRESHOLD must be between 0.0 and 1.0, got {value}")
    return value


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool
    model_version: str
    confidence_threshold: float


class TriageRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=False)

    ticket_id: str = Field(..., min_length=1, examples=["T-104"])
    subject: str = Field(default="", examples=["Card charged twice"])
    body: str = Field(
        default="",
        examples=["Checkout kept failing and my card was charged twice for invoice #4421."],
    )
    channel: str | None = Field(default=None, examples=["email"])
    plan_tier: str | None = Field(default=None, examples=["enterprise"])


class TriageResponse(BaseModel):
    ticket_id: str
    team: str
    priority: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_review: bool
    top_terms: list[str]
    latency_ms: float = Field(..., ge=0.0)


def get_predictor() -> TicketPredictor:
    global _predictor, _predictor_key
    model_path = _get_model_path()
    threshold = _get_confidence_threshold()
    key = (model_path, threshold)

    if _predictor is not None and _predictor_key == key:
        return _predictor

    with _model_lock:
        if _predictor is not None and _predictor_key == key:
            return _predictor
        predictor = TicketPredictor(model_path=model_path, confidence_threshold=threshold)
        _predictor = predictor
        _predictor_key = key
        return predictor


def reset_predictor() -> None:
    global _predictor, _predictor_key
    with _model_lock:
        _predictor = None
        _predictor_key = None


def _ensure_sqlite_schema(db_path: Path) -> None:
    resolved = db_path.resolve()
    if resolved in _initialized_dbs and db_path.exists():
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path, timeout=10.0) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                ticket_id TEXT NOT NULL,
                channel TEXT,
                plan_tier TEXT,
                team TEXT NOT NULL,
                priority TEXT NOT NULL,
                confidence REAL NOT NULL,
                needs_review INTEGER NOT NULL,
                top_terms TEXT NOT NULL,
                latency_ms REAL NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions (timestamp_utc)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_team ON predictions (team)")
        conn.commit()
    _initialized_dbs.add(resolved)


def _record_prediction(
    response: TriageResponse,
    channel: str | None,
    plan_tier: str | None,
) -> None:
    """Persist prediction metadata to JSONL and SQLite without raw subject/body PII."""
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "channel": channel,
        "plan_tier": plan_tier,
        "ticket_id": response.ticket_id,
        "team": response.team,
        "priority": response.priority,
        "confidence": response.confidence,
        "needs_review": response.needs_review,
        "top_terms": response.top_terms,
        "latency_ms": response.latency_ms,
    }

    log_path = _get_log_path()
    serialized = json.dumps(record, ensure_ascii=False)
    with _log_lock:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(serialized + "\n")

    db_path = _get_db_path()
    with _db_lock:
        _ensure_sqlite_schema(db_path)
        with sqlite3.connect(db_path, timeout=10.0) as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    timestamp_utc, ticket_id, channel, plan_tier,
                    team, priority, confidence, needs_review, top_terms, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["timestamp_utc"],
                    record["ticket_id"],
                    record["channel"],
                    record["plan_tier"],
                    record["team"],
                    record["priority"],
                    record["confidence"],
                    1 if record["needs_review"] else 0,
                    json.dumps(record["top_terms"], ensure_ascii=False),
                    record["latency_ms"],
                ),
            )
            conn.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        get_predictor()
    except FileNotFoundError:
        logger.warning("Model bundle not found at %s during startup.", _get_model_path())
    try:
        with _db_lock:
            _ensure_sqlite_schema(_get_db_path())
    except sqlite3.Error as exc:
        logger.warning("SQLite init skipped: %s", exc)
    yield


app = FastAPI(
    title="Support Ticket Triage & Routing API",
    description=(
        "Classifies incoming customer support tickets by team and priority, "
        "applies confidence-based human-review routing, and logs PII-free predictions."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    try:
        predictor = get_predictor()
    except FileNotFoundError:
        return HealthResponse(
            status="ok",
            model_loaded=False,
            model_version="unavailable",
            confidence_threshold=_get_confidence_threshold() or 0.0,
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=str(predictor.version),
        confidence_threshold=float(predictor.confidence_threshold),
    )


@app.post("/triage", response_model=TriageResponse, tags=["triage"])
def triage(payload: TriageRequest) -> TriageResponse:
    try:
        predictor = get_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model bundle not found at {_get_model_path()}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    raw_result = predictor.predict_one(
        ticket_id=payload.ticket_id,
        subject=payload.subject,
        body=payload.body,
        channel=payload.channel,
        plan_tier=payload.plan_tier,
    )

    response = TriageResponse(
        ticket_id=str(raw_result["ticket_id"]),
        team=str(raw_result["team"]),
        priority=str(raw_result["priority"]),
        confidence=float(raw_result["confidence"]),
        needs_review=bool(raw_result["needs_review"]),
        top_terms=[str(t) for t in raw_result.get("top_terms", [])],
        latency_ms=float(raw_result["latency_ms"]),
    )

    try:
        _record_prediction(response=response, channel=payload.channel, plan_tier=payload.plan_tier)
    except Exception as exc:
        logger.exception("Failed to persist prediction log: %s", exc)

    return response
