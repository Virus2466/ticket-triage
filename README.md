# Support Ticket Triage & Routing Service

A clean, reproducible Python service that classifies incoming customer support tickets by **team** and **priority**, applies **confidence-based human-review routing** (including a P0/`urgent` safety rule), and exposes a typed **FastAPI** REST endpoint and **Streamlit** UI.

## Architecture

```text
Ticket -> Clean & Mask PII -> TF-IDF (word + char n-grams) + Calibrated LogisticRegression -> Confidence Check
                                                                                              |-- high & non-P0 -> Auto-route
                                                                                              |-- low / P0 / empty -> Human queue
                                                                                              All cases -> PII-free JSONL + SQLite log
```

## Repo Layout

```text
ticket-triage/
├── data/
│   ├── tickets.csv              # Synthetic dataset with PII, noise, rare class, and leakage fields
│   └── test_split.csv           # Held-out stratified test split
├── models/
│   ├── triage_bundle.joblib     # Serialized team + priority calibrated pipelines
│   └── metadata.json            # Training splits, class distributions, validation metrics
├── logs/
│   ├── predictions.jsonl        # Append-only PII-free prediction log
│   └── predictions.db           # SQLite prediction store
├── reports/
│   ├── error_analysis.md        # Macro-F1, per-class recall, calibration, coverage curve, 5 failures
│   └── metrics.json             # Machine-readable evaluation report
├── scripts/
│   └── generate_sample_data.py  # Deterministic synthetic data generator
├── src/
│   ├── features.py              # PII masking, leakage dropping, rare-class merging, TF-IDF pipeline
│   ├── train.py                 # Stratified train/val/test split + calibrated LogisticRegression
│   ├── evaluate.py              # Full metrics + error analysis report generator
│   ├── predict.py               # TicketPredictor inference wrapper + top_terms explainability
│   ├── api.py                   # FastAPI GET /health and POST /triage
│   └── app.py                   # 3-tab Streamlit UI (Live Triage, Batch CSV, Monitoring)
├── tests/
│   └── test_api.py              # Pytest smoke suite (schema, empty inputs, needs_review, latency, PII)
├── requirements.txt
└── README.md
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate realistic synthetic dataset (1,200 rows)
python3 scripts/generate_sample_data.py

# 2. Train baseline TF-IDF + calibrated LogisticRegression models
python3 -m src.train --data data/tickets.csv --out-dir models

# Optional: include channel + plan_tier metadata features
python3 -m src.train --data data/tickets.csv --out-dir models --use-metadata

# 3. Evaluate on held-out test split and generate reports/error_analysis.md
python3 -m src.evaluate

# 4. Run pytest smoke tests
pytest -v tests/test_api.py

# 5. Start the FastAPI server
uvicorn src.api:app --reload --port 8000

# 6. Launch the Streamlit UI (in a second terminal)
streamlit run src/app.py
```

## API Data Contract

### `GET /health`
Returns service readiness, model version, and active confidence threshold.

### `POST /triage`
```bash
curl -X POST http://127.0.0.1:8000/triage \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "T-104",
    "subject": "Card charged twice",
    "body": "Checkout keeps failing and I was billed twice on invoice #4421.",
    "channel": "email",
    "plan_tier": "pro"
  }'
```

Response:
```json
{
  "ticket_id": "T-104",
  "team": "billing",
  "priority": "high",
  "confidence": 0.91,
  "needs_review": false,
  "top_terms": ["charged", "invoice", "billed"],
  "latency_ms": 18.4
}
```
