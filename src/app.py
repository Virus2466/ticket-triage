"""Streamlit UI for Support Ticket Triage & Routing.

Run from the repo root:
    streamlit run src/app.py
"""

from __future__ import annotations

import html
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import streamlit as st
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


from src.predict import TicketPredictor

DEFAULT_MODEL_PATH = os.getenv("MODEL_PATH", "models/triage_bundle.joblib")
DEFAULT_LOG_PATH = Path(os.getenv("PREDICTIONS_LOG_PATH", "logs/predictions.jsonl"))
DEFAULT_DB_PATH = Path(os.getenv("PREDICTIONS_DB_PATH", "logs/predictions.db"))
DEFAULT_API_URL = os.getenv("TRIAGE_API_URL", "http://127.0.0.1:8000")

CHANNELS = ["", "email", "chat", "web", "mobile"]
PLAN_TIERS = ["", "free", "pro", "enterprise"]

PRESETS: dict[str, dict[str, str]] = {
    "Double Charge": {
        "ticket_id": "T-104",
        "subject": "Card charged twice for monthly invoice",
        "body": "Checkout kept failing yesterday and now my card shows two charges for the same invoice. Please issue a refund.",
        "channel": "email",
        "plan_tier": "pro",
    },
    "App Crash": {
        "ticket_id": "T-209",
        "subject": "Mobile app crashes on CSV export",
        "body": "Every time I click Export to CSV in analytics, the app freezes and crashes back to the home screen.",
        "channel": "web",
        "plan_tier": "pro",
    },
    "Vague Ticket": {
        "ticket_id": "T-312",
        "subject": "Weird thing happened",
        "body": "Something looks a bit off today. Can someone check?",
        "channel": "chat",
        "plan_tier": "free",
    },
    "Security Outage": {
        "ticket_id": "T-911",
        "subject": "URGENT: production outage and unauthorized login alert",
        "body": "Our entire team is locked out right now and SSO is down across all production workspaces.",
        "channel": "email",
        "plan_tier": "enterprise",
    },
}

st.set_page_config(page_title="Support Ticket Triage & Routing", page_icon="🎫", layout="wide")

st.markdown(
    """
    <style>
    .term-tag {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
        border-radius: 999px;
        background-color: #EEF2FF;
        color: #1E3A8A;
        font-size: 0.85rem;
        font-weight: 500;
        border: 1px solid #C7D2FE;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def _load_local_predictor(model_path: str) -> TicketPredictor:
    return TicketPredictor(model_path=model_path)


def _predict_single(
    *,
    mode: str,
    model_path: str,
    api_url: str,
    threshold: float,
    ticket_id: str,
    subject: str,
    body: str,
    channel: str | None,
    plan_tier: str | None,
) -> dict[str, Any]:
    if mode == "FastAPI endpoint":
        endpoint = f"{api_url.rstrip('/')}/triage"
        payload = {
            "ticket_id": ticket_id,
            "subject": subject,
            "body": body,
            "channel": channel or None,
            "plan_tier": plan_tier or None,
        }
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(endpoint, json=payload)
            resp.raise_for_status()
            return resp.json()

    predictor = _load_local_predictor(model_path)
    original_threshold = predictor.confidence_threshold
    predictor.confidence_threshold = threshold
    try:
        return predictor.predict_one(
            ticket_id=ticket_id,
            subject=subject,
            body=body,
            channel=channel or None,
            plan_tier=plan_tier or None,
        )
    finally:
        predictor.confidence_threshold = original_threshold


def _load_logs_jsonl(log_path: Path) -> pd.DataFrame:
    if not log_path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return pd.DataFrame(rows)


def _load_logs_sqlite(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    with sqlite3.connect(db_path, timeout=5.0) as conn:
        try:
            df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
        except Exception:
            return pd.DataFrame()
    if "needs_review" in df.columns:
        df["needs_review"] = df["needs_review"].astype(bool)
    return df


def _render_result(result: dict[str, Any], threshold: float) -> None:
    needs_review = bool(result["needs_review"])
    confidence = float(result["confidence"])
    priority = str(result["priority"])
    team = str(result["team"])
    latency_ms = float(result["latency_ms"])
    top_terms = result.get("top_terms", [])

    if needs_review:
        st.warning(
            f"**Human Review Queue** — Flagged for verification "
            f"(confidence `{confidence:.2f}` vs threshold `{threshold:.2f}`, or P0/urgent rule)."
        )
    else:
        st.success(
            f"**Auto-Route** — Confidence `{confidence:.2f}` meets threshold `{threshold:.2f}`. "
            f"Routing to `{team}`."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Team", team)
    c2.metric("Priority", priority.upper())
    c3.metric("Confidence", f"{confidence:.1%}")
    c4.metric("Latency", f"{latency_ms:.1f} ms")

    st.progress(min(max(confidence, 0.0), 1.0), text="Model Confidence")

    st.markdown("**Top Contributing Terms (PII-masked)**")
    if top_terms:
        tags_html = "".join(
            f'<span class="term-tag">{html.escape(str(term))}</span>' for term in top_terms
        )
        st.markdown(tags_html, unsafe_allow_html=True)
    else:
        st.caption("No informative terms extracted.")

    with st.expander("Raw JSON response"):
        st.json(result)


with st.sidebar:
    st.header("Configuration")
    mode = st.radio("Inference Mode", ["Direct local model", "FastAPI endpoint"], index=0)
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.70, 0.01)
    model_path = DEFAULT_MODEL_PATH
    api_url = DEFAULT_API_URL
    if mode == "Direct local model":
        model_path = st.text_input("Model Bundle Path", value=DEFAULT_MODEL_PATH)
    else:
        api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)

st.title("Support Ticket Triage & Routing")
st.caption("First-pass classification by team and priority with confidence-based human-review routing.")

tab_live, tab_batch, tab_monitor = st.tabs(["Live Triage", "Batch CSV Triage", "Monitoring & Logs"])

with tab_live:
    st.subheader("Example Presets")
    preset_cols = st.columns(len(PRESETS))
    for col, (label, values) in zip(preset_cols, PRESETS.items()):
        if col.button(label, use_container_width=True):
            for k, v in values.items():
                st.session_state[f"live_{k}"] = v

    st.session_state.setdefault("live_ticket_id", "T-104")
    st.session_state.setdefault("live_subject", "")
    st.session_state.setdefault("live_body", "")
    st.session_state.setdefault("live_channel", "email")
    st.session_state.setdefault("live_plan_tier", "pro")

    with st.form("live_triage_form"):
        r1c1, r1c2, r1c3 = st.columns(3)
        ticket_id = r1c1.text_input("Ticket ID", key="live_ticket_id")
        channel = r1c2.selectbox("Channel", CHANNELS, key="live_channel")
        plan_tier = r1c3.selectbox("Plan Tier", PLAN_TIERS, key="live_plan_tier")
        subject = st.text_input("Subject", key="live_subject")
        body = st.text_area("Message Body", height=130, key="live_body")
        submitted = st.form_submit_button("Triage Ticket", type="primary")

    if submitted:
        if not ticket_id.strip():
            st.error("Please provide a non-empty Ticket ID.")
        else:
            try:
                res = _predict_single(
                    mode=mode,
                    model_path=model_path,
                    api_url=api_url,
                    threshold=confidence_threshold,
                    ticket_id=ticket_id.strip(),
                    subject=subject,
                    body=body,
                    channel=channel or None,
                    plan_tier=plan_tier or None,
                )
                _render_result(res, threshold=confidence_threshold)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

with tab_batch:
    st.subheader("Upload Tickets CSV")
    st.caption("Required columns: `ticket_id`, `subject`, `body`. Optional: `channel`, `plan_tier`.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        input_df = pd.read_csv(uploaded)
        missing = {"ticket_id", "subject", "body"} - set(input_df.columns)
        if missing:
            st.error(f"Missing required column(s): {', '.join(sorted(missing))}")
        elif st.button("Run Batch Triage", type="primary"):
            results = []
            progress = st.progress(0.0, text="Processing tickets...")
            total = max(len(input_df), 1)
            for idx, row in input_df.iterrows():
                res = _predict_single(
                    mode=mode,
                    model_path=model_path,
                    api_url=api_url,
                    threshold=confidence_threshold,
                    ticket_id=str(row["ticket_id"]),
                    subject="" if pd.isna(row["subject"]) else str(row["subject"]),
                    body="" if pd.isna(row["body"]) else str(row["body"]),
                    channel=None if "channel" not in input_df.columns or pd.isna(row["channel"]) else str(row["channel"]),
                    plan_tier=None if "plan_tier" not in input_df.columns or pd.isna(row["plan_tier"]) else str(row["plan_tier"]),
                )
                results.append(res)
                progress.progress((idx + 1) / total)
            out_df = pd.DataFrame(results)
            review_rate = float(out_df["needs_review"].mean()) if len(out_df) else 0.0
            k1, k2, k3 = st.columns(3)
            k1.metric("Total Triaged", len(out_df))
            k2.metric("Auto-Routed", f"{(1.0 - review_rate):.1%}")
            k3.metric("Human Review", f"{review_rate:.1%}")
            queue_filter = st.radio("Filter Queue", ["All", "Auto-Route", "Human Review"], horizontal=True)
            view_df = out_df
            if queue_filter == "Auto-Route":
                view_df = out_df[~out_df["needs_review"]]
            elif queue_filter == "Human Review":
                view_df = out_df[out_df["needs_review"]]
            st.dataframe(view_df, use_container_width=True)
            st.download_button(
                "Download Predictions CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="triage_predictions.csv",
                mime="text/csv",
            )

with tab_monitor:
    st.subheader("Prediction Logs & Monitoring")
    source = st.radio("Log Source", ["JSONL (logs/predictions.jsonl)", "SQLite (logs/predictions.db)"], horizontal=True)
    log_df = _load_logs_jsonl(DEFAULT_LOG_PATH) if source.startswith("JSONL") else _load_logs_sqlite(DEFAULT_DB_PATH)
    if log_df.empty:
        st.info("No logged predictions yet. Send requests to `/triage` to populate logs.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Logged", len(log_df))
        m2.metric("Human Review Rate", f"{float(log_df['needs_review'].mean()):.1%}")
        p95 = float(np.percentile(log_df["latency_ms"].astype(float), 95))
        m3.metric("p95 Latency", f"{p95:.2f} ms")
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("**Team Distribution**")
            st.bar_chart(log_df["team"].value_counts())
        with ch2:
            st.markdown("**Priority Distribution**")
            st.bar_chart(log_df["priority"].value_counts())
        st.markdown("**Recent Predictions**")
        st.dataframe(log_df.tail(50), use_container_width=True)
