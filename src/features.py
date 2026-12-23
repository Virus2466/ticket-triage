"""Feature engineering, PII masking, leakage removal, and sklearn pipeline builders.

Exports:
- ``LEAKAGE_COLUMNS``
- ``mask_pii(text: str) -> str``
- ``clean_text(text: str) -> str``
- ``combine_subject_body(subject: str, body: str) -> str``
- ``normalize_and_filter_df(df, min_class_count=10, leakage_cols=None) -> pd.DataFrame``
- ``build_feature_pipeline(use_metadata: bool = False)``

Extension hook for dense sentence embeddings:
    Replace or augment ``text_features`` inside ``build_feature_pipeline`` with a
    scikit-learn-compatible ``BaseEstimator, TransformerMixin`` wrapping
    ``sentence_transformers.SentenceTransformer`` and combine it inside ``FeatureUnion``.
"""

from __future__ import annotations


import math
import re
from typing import List, Optional, Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import OneHotEncoder

LEAKAGE_COLUMNS: List[str] = [
    "assigned_agent",
    "resolved_by",
    "resolution_notes",
    "resolution_time_hrs",
    "first_response_time_min",
    "closed_at",
    "resolved_at",
    "internal_notes",
    "sla_breached",
    "csat_score",
    "escalation_level",
    "reopened_count",
    "queue_assigned",
    "agent_email",
]

OPTIONAL_METADATA_COLUMNS: List[str] = ["channel", "plan_tier"]
TARGET_COLUMNS: List[str] = ["team", "priority"]

# Strict precedence order prevents collisions across PII patterns.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", flags=re.IGNORECASE)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\b")
_API_KEY_RE = re.compile(
    r"\b(?:sk_live_|sk_test_|sk_fake_|pk_live_|pk_test_|ghp_|gho_|xox[baprs]-|AKIA)[A-Za-z0-9_\-]{8,}\b"
)
_HEX_TOKEN_RE = re.compile(r"\b[0-9a-fA-F]{24,}\b")
_ORDER_ID_RE = re.compile(r"(?:\bORD-\d{4,12}\b|(?<!\w)#\d{4,12}\b)", flags=re.IGNORECASE)
_TICKET_ID_RE = re.compile(r"\b(?:TICKET|T)-\d{2,10}\b", flags=re.IGNORECASE)
_CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?|\d{2,5}[\s.\-])\d{3,5}[\s.\-]?\d{4,5}(?!\w)"
)
_WHITESPACE_RE = re.compile(r"\s+")


def _to_safe_str(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def mask_pii(text: str) -> str:
    """Mask emails, auth/API/JWT/hex tokens, order/ticket IDs, cards, and phones."""
    s = _to_safe_str(text)
    if not s:
        return ""
    s = _EMAIL_RE.sub("[EMAIL]", s)
    s = _BEARER_RE.sub("[TOKEN]", s)
    s = _JWT_RE.sub("[TOKEN]", s)
    s = _API_KEY_RE.sub("[TOKEN]", s)
    s = _HEX_TOKEN_RE.sub("[TOKEN]", s)
    s = _ORDER_ID_RE.sub("[ORDER_ID]", s)
    s = _TICKET_ID_RE.sub("[TICKET_ID]", s)
    s = _CARD_RE.sub("[CARD]", s)
    s = _PHONE_RE.sub("[PHONE]", s)
    return s


def clean_text(text: str) -> str:
    """Handle None/NaN, mask PII, and normalize whitespace safely."""
    s = mask_pii(text)
    if not s:
        return ""
    return _WHITESPACE_RE.sub(" ", s).strip()


def combine_subject_body(subject: str, body: str) -> str:
    """Combine subject and body while emphasizing subject signal."""
    subj = _to_safe_str(subject).strip()
    bdy = _to_safe_str(body).strip()
    if subj and bdy:
        # Repeating the subject once gives headline cues modest extra TF weight.
        return f"{subj}. {subj} — {bdy}"
    return subj or bdy


def _normalize_column_name(col: str) -> str:
    col = re.sub(r"[^a-zA-Z0-9]+", "_", str(col).strip().lower())
    return col.strip("_")


def normalize_and_filter_df(
    df: pd.DataFrame,
    min_class_count: int = 10,
    leakage_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Normalize columns, drop leakage fields, merge rare team classes, fill defaults."""
    out = df.copy()
    out.columns = [_normalize_column_name(c) for c in out.columns]

    cols_to_drop = set(LEAKAGE_COLUMNS)
    if leakage_cols:
        cols_to_drop.update(_normalize_column_name(c) for c in leakage_cols)
    present_leakage = [c for c in out.columns if c in cols_to_drop]
    if present_leakage:
        out = out.drop(columns=present_leakage)

    for col in ("ticket_id", "subject", "body"):
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)

    for col in OPTIONAL_METADATA_COLUMNS:
        if col not in out.columns:
            out[col] = "unknown"
        else:
            out[col] = (
                out[col]
                .fillna("unknown")
                .astype(str)
                .str.strip()
                .str.lower()
                .replace("", "unknown")
            )

    if "team" in out.columns and "priority" in out.columns:
        out["team"] = out["team"].astype(str).str.strip().str.lower()
        out["priority"] = out["priority"].astype(str).str.strip().str.lower()
        out = out[
            (out["team"] != "")
            & (out["team"] != "nan")
            & (out["priority"] != "")
            & (out["priority"] != "nan")
        ].copy()

        team_counts = out["team"].value_counts()
        rare_teams = team_counts[team_counts < min_class_count].index.tolist()
        if rare_teams:
            out.loc[out["team"].isin(rare_teams), "team"] = "other"

    out["text"] = [
        clean_text(combine_subject_body(s, b))
        for s, b in zip(out["subject"].tolist(), out["body"].tolist())
    ]
    return out.reset_index(drop=True)


def build_feature_pipeline(use_metadata: bool = False):
    """Build TF-IDF (word + char_wb) feature union, with optional metadata branch."""
    text_union = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=15000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=20000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    if not use_metadata:
        return text_union

    return ColumnTransformer(
        transformers=[
            ("text", text_union, "text"),
            (
                "metadata",
                OneHotEncoder(handle_unknown="ignore"),
                OPTIONAL_METADATA_COLUMNS,
            ),
        ],
        remainder="drop",
    )
