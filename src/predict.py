"""Inference engine for the Support Ticket Triage & Routing Service."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from src.features import clean_text, combine_subject_body

_PLACEHOLDER_RE = re.compile(r"\[[A-Za-z0-9_]+\]")
_BLOCKED_EXACT_TERMS = frozenset(
    {
        "pii", "redacted", "masked", "order_id", "ticket_id",
        "api_key", "card_number", "ip_address", "auth_token",
    }
)
_WORD_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_HAS_ALPHA_RE = re.compile(r"[a-zA-Z]")

DEFAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_TOKENS_FOR_AUTO_ROUTE = 3
MAX_TOP_TERMS = 5


def _strip_placeholders(text: str) -> str:
    return _PLACEHOLDER_RE.sub(" ", text)


def _tokenize_non_placeholder(text: str) -> list[str]:
    stripped = _strip_placeholders(text)
    return [tok.lower() for tok in _WORD_TOKEN_RE.findall(stripped)]


def _is_clean_term(term: str, non_placeholder_tokens: set[str]) -> bool:
    candidate = term.strip().lower()
    if not candidate or len(candidate) < 2:
        return False
    if "[" in candidate or "]" in candidate or candidate in _BLOCKED_EXACT_TERMS:
        return False
    if not _HAS_ALPHA_RE.search(candidate):
        return False
    parts = _WORD_TOKEN_RE.findall(candidate)
    if not parts:
        return False
    return all(part in non_placeholder_tokens for part in parts)


def _extract_underlying_pipelines(estimator: Any) -> list[Any]:
    if isinstance(estimator, CalibratedClassifierCV):
        fitted = getattr(estimator, "calibrated_classifiers_", None) or []
        inner: list[Any] = []
        for cc in fitted:
            base = getattr(cc, "estimator", None)
            if base is None:
                base = getattr(cc, "base_estimator", None)
            if base is not None:
                inner.append(base)
        return inner
    return [estimator]


def _estimate_transformer_width(transformer: Any) -> int | None:
    if isinstance(transformer, TfidfVectorizer):
        if hasattr(transformer, "vocabulary_") and transformer.vocabulary_:
            return len(transformer.vocabulary_)
        try:
            return len(transformer.get_feature_names_out())
        except Exception:
            return None
    if isinstance(transformer, FeatureUnion):
        total = 0
        for _, sub in transformer.transformer_list:
            if sub == "drop":
                continue
            width = _estimate_transformer_width(sub)
            if width is None:
                return None
            total += width
        return total
    if isinstance(transformer, Pipeline):
        return _estimate_transformer_width(transformer.steps[-1][1])
    if hasattr(transformer, "get_feature_names_out"):
        try:
            return len(transformer.get_feature_names_out())
        except Exception:
            pass
    if hasattr(transformer, "n_features_out_"):
        return int(transformer.n_features_out_)
    return None


def _find_word_tfidf_and_slice(
    transformer: Any,
    offset: int = 0,
) -> tuple[TfidfVectorizer | None, int, int]:
    if transformer is None or transformer in ("drop", "passthrough"):
        return None, 0, 0
    if isinstance(transformer, TfidfVectorizer):
        if getattr(transformer, "analyzer", "word") == "word":
            width = len(transformer.vocabulary_)
            return transformer, offset, offset + width
        return None, 0, 0
    if isinstance(transformer, Pipeline):
        return _find_word_tfidf_and_slice(transformer.steps[-1][1], offset=offset)
    if isinstance(transformer, FeatureUnion):
        cursor = offset
        for _, sub in transformer.transformer_list:
            if sub == "drop":
                continue
            vec, start, end = _find_word_tfidf_and_slice(sub, offset=cursor)
            if vec is not None:
                return vec, start, end
            width = _estimate_transformer_width(sub)
            if width is None:
                return None, 0, 0
            cursor += width
        return None, 0, 0
    if isinstance(transformer, ColumnTransformer):
        cursor = offset
        for name, sub, cols in transformer.transformers_:
            if sub == "drop" or (name == "remainder" and sub == "drop"):
                continue
            vec, start, end = _find_word_tfidf_and_slice(sub, offset=cursor)
            if vec is not None:
                return vec, start, end
            if sub == "passthrough":
                if isinstance(cols, (list, tuple)):
                    cursor += len(cols)
                else:
                    return None, 0, 0
            else:
                width = _estimate_transformer_width(sub)
                if width is None:
                    return None, 0, 0
                cursor += width
        return None, 0, 0
    return None, 0, 0


def _pipeline_expects_dataframe(estimator: Any) -> bool:
    for inner in _extract_underlying_pipelines(estimator):
        if isinstance(inner, Pipeline):
            for _, step in inner.steps[:-1]:
                if isinstance(step, ColumnTransformer):
                    return True
    return False


class TicketPredictor:
    """Production inference wrapper for the ticket triage model bundle."""

    def __init__(
        self,
        model_path: str | Path = "models/triage_bundle.joblib",
        confidence_threshold: float | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {self.model_path}")

        bundle: dict[str, Any] = joblib.load(self.model_path)
        required_keys = {
            "team_pipeline", "priority_pipeline", "team_classes",
            "priority_classes", "confidence_threshold", "use_metadata",
            "version", "trained_at", "feature_config",
        }
        missing = required_keys - set(bundle.keys())
        if missing:
            raise ValueError(
                f"Model bundle {self.model_path} is missing required keys: {sorted(missing)}"
            )

        self.bundle = bundle
        self.team_pipeline = bundle["team_pipeline"]
        self.priority_pipeline = bundle["priority_pipeline"]
        self.team_classes: list[str] = list(bundle["team_classes"])
        self.priority_classes: list[str] = list(bundle["priority_classes"])
        self.use_metadata: bool = bool(bundle["use_metadata"])
        self.version: str = str(bundle["version"])
        self.trained_at: str = str(bundle["trained_at"])
        self.feature_config: dict[str, Any] = dict(bundle["feature_config"])

        default_thresh = float(bundle.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
        self.confidence_threshold: float = (
            float(confidence_threshold) if confidence_threshold is not None else default_thresh
        )

        self._team_expects_df = self.use_metadata or _pipeline_expects_dataframe(self.team_pipeline)
        self._priority_expects_df = self.use_metadata or _pipeline_expects_dataframe(
            self.priority_pipeline
        )
        self._team_explainers = self._build_team_explainers()

    def _build_team_explainers(self) -> list[dict[str, Any]]:
        explainers: list[dict[str, Any]] = []
        for inner in _extract_underlying_pipelines(self.team_pipeline):
            if not isinstance(inner, Pipeline) or len(inner.steps) < 2:
                continue
            clf = inner.steps[-1][1]
            if not hasattr(clf, "coef_") or not hasattr(clf, "classes_"):
                continue
            feature_step = (
                inner.steps[-2][1] if len(inner.steps) == 2 else Pipeline(inner.steps[:-1])
            )
            vec, start, end = _find_word_tfidf_and_slice(feature_step)
            if vec is None:
                continue
            coef = np.asarray(clf.coef_)
            if end > coef.shape[1]:
                continue
            explainers.append(
                {
                    "vectorizer": vec,
                    "feature_names": vec.get_feature_names_out(),
                    "coef_slice": coef[:, start:end],
                    "classes": [str(c) for c in clf.classes_],
                }
            )
        return explainers

    def _format_input(
        self,
        cleaned_text: str,
        channel: str | None,
        plan_tier: str | None,
        expects_df: bool,
    ) -> Any:
        if expects_df:
            return pd.DataFrame(
                [
                    {
                        "text": cleaned_text,
                        "channel": (channel or "unknown").strip().lower() or "unknown",
                        "plan_tier": (plan_tier or "unknown").strip().lower() or "unknown",
                    }
                ]
            )
        return [cleaned_text]

    def _predict_head(
        self,
        pipeline: Any,
        fallback_classes: list[str],
        cleaned_text: str,
        channel: str | None,
        plan_tier: str | None,
        expects_df: bool,
    ) -> tuple[str, float, np.ndarray, list[str]]:
        x_in = self._format_input(cleaned_text, channel, plan_tier, expects_df)
        probs = np.asarray(pipeline.predict_proba(x_in)[0], dtype=float)
        raw_classes = getattr(pipeline, "classes_", None)
        classes = [str(c) for c in raw_classes] if raw_classes is not None else fallback_classes
        best_idx = int(np.argmax(probs))
        return classes[best_idx], float(probs[best_idx]), probs, classes

    def _extract_top_terms(
        self,
        cleaned_text: str,
        predicted_team: str,
        top_k: int = MAX_TOP_TERMS,
    ) -> list[str]:
        if not self._team_explainers or not cleaned_text:
            return []
        non_placeholder_tokens = set(_tokenize_non_placeholder(cleaned_text))
        if not non_placeholder_tokens:
            return []

        term_scores: dict[str, list[float]] = defaultdict(list)
        for exp in self._team_explainers:
            classes: list[str] = exp["classes"]
            if predicted_team not in classes:
                continue
            class_idx = classes.index(predicted_team)
            coef_slice: np.ndarray = exp["coef_slice"]
            class_coef = (
                (coef_slice[0] if class_idx == 1 else -coef_slice[0])
                if coef_slice.shape[0] == 1
                else coef_slice[class_idx]
            )
            vec: TfidfVectorizer = exp["vectorizer"]
            feature_names = exp["feature_names"]
            x_vec = vec.transform([cleaned_text])
            if x_vec.nnz == 0:
                continue
            contribs = x_vec.data * class_coef[x_vec.indices]
            for feat_idx, score in zip(x_vec.indices, contribs):
                if score <= 0.0:
                    continue
                term = str(feature_names[feat_idx])
                if _is_clean_term(term, non_placeholder_tokens):
                    term_scores[term].append(float(score))

        if not term_scores:
            return []
        averaged = [(term, sum(scores) / len(scores)) for term, scores in term_scores.items()]
        averaged.sort(key=lambda item: (-item[1], item[0]))
        return [term for term, _ in averaged[:top_k]]

    def predict_one_with_details(
        self,
        ticket_id: str,
        subject: str,
        body: str,
        channel: str | None = None,
        plan_tier: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = time.perf_counter()
        safe_subject = "" if subject is None else str(subject)
        safe_body = "" if body is None else str(body)

        combined_raw = combine_subject_body(safe_subject, safe_body)
        cleaned_text = clean_text(combined_raw) if combined_raw else ""
        meaningful_tokens = _tokenize_non_placeholder(cleaned_text)
        is_empty = not cleaned_text.strip() or not meaningful_tokens

        if is_empty:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            prediction = {
                "ticket_id": str(ticket_id),
                "team": "unknown",
                "priority": "low",
                "confidence": 0.0,
                "needs_review": True,
                "top_terms": [],
                "latency_ms": latency_ms,
            }
            details = {
                "team_prob": 0.0,
                "priority_prob": 0.0,
                "team_probs": [],
                "team_classes": self.team_classes,
                "priority_probs": [],
                "priority_classes": self.priority_classes,
                "cleaned_text": cleaned_text,
                "token_count": 0,
                "is_empty": True,
            }
            return prediction, details

        team_label, team_prob, team_probs, team_classes = self._predict_head(
            self.team_pipeline, self.team_classes, cleaned_text, channel, plan_tier, self._team_expects_df
        )
        priority_label, priority_prob, priority_probs, priority_classes = self._predict_head(
            self.priority_pipeline, self.priority_classes, cleaned_text, channel, plan_tier, self._priority_expects_df
        )

        confidence = round(float(min(team_prob, priority_prob)), 4)
        too_short = len(meaningful_tokens) < MIN_TOKENS_FOR_AUTO_ROUTE
        is_p0 = priority_label.lower() == "urgent"
        needs_review = bool((confidence < self.confidence_threshold) or is_p0 or too_short)

        top_terms = self._extract_top_terms(cleaned_text, team_label, top_k=MAX_TOP_TERMS)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        prediction = {
            "ticket_id": str(ticket_id),
            "team": team_label,
            "priority": priority_label,
            "confidence": confidence,
            "needs_review": needs_review,
            "top_terms": top_terms,
            "latency_ms": latency_ms,
        }
        details = {
            "team_prob": team_prob,
            "priority_prob": priority_prob,
            "team_probs": team_probs.tolist(),
            "team_classes": team_classes,
            "priority_probs": priority_probs.tolist(),
            "priority_classes": priority_classes,
            "cleaned_text": cleaned_text,
            "token_count": len(meaningful_tokens),
            "is_empty": False,
        }
        return prediction, details

    def predict_one(
        self,
        ticket_id: str,
        subject: str,
        body: str,
        channel: str | None = None,
        plan_tier: str | None = None,
    ) -> dict[str, Any]:
        prediction, _ = self.predict_one_with_details(
            ticket_id=ticket_id, subject=subject, body=body, channel=channel, plan_tier=plan_tier
        )
        return prediction

    def predict_batch(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            self.predict_one(
                ticket_id=str(rec.get("ticket_id", f"BATCH-{idx}")),
                subject=rec.get("subject", ""),
                body=rec.get("body", ""),
                channel=rec.get("channel"),
                plan_tier=rec.get("plan_tier"),
            )
            for idx, rec in enumerate(records)
        ]


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run single-ticket triage inference.")
    parser.add_argument("--ticket-id", default="CLI-001")
    parser.add_argument("--subject", required=True)
    parser.add_argument("--body", required=True)
    parser.add_argument("--channel", default=None)
    parser.add_argument("--plan-tier", default=None)
    parser.add_argument("--model", default="models/triage_bundle.joblib")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    predictor = TicketPredictor(model_path=args.model, confidence_threshold=args.threshold)
    output = predictor.predict_one(
        ticket_id=args.ticket_id,
        subject=args.subject,
        body=args.body,
        channel=args.channel,
        plan_tier=args.plan_tier,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
