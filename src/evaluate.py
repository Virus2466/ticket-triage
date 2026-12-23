"""Evaluation and error analysis suite for the Support Ticket Triage model.

Computes Macro-F1, per-class recall, urgent recall, ECE + multiclass Brier calibration,
coverage-accuracy curve, warmed-up p50/p95/p99 latency, and 5 concrete failure examples.
Writes ``reports/error_analysis.md`` and ``reports/metrics.json``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src.features import clean_text
from src.predict import TicketPredictor

COVERAGE_THRESHOLDS = [0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
CALIBRATION_BINS = 10
NUM_FAILURE_EXAMPLES = 5


def _safe_str(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def _safe_opt_str(value: Any) -> str | None:
    text = _safe_str(value).strip()
    return text if text else None


def _compute_per_class_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
) -> tuple[float, list[dict[str, Any]]]:
    all_labels = sorted(set(labels) | set(y_true) | set(y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=all_labels, zero_division=0
    )
    rows = [
        {
            "class": label,
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, label in enumerate(all_labels)
    ]
    return round(macro_f1, 4), rows


def _compute_calibration(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float],
    prob_rows: list[list[float]],
    classes: list[str],
    n_bins: int = CALIBRATION_BINS,
) -> dict[str, Any]:
    confs = np.asarray(confidences, dtype=float)
    correct = np.asarray([1.0 if t == p else 0.0 for t, p in zip(y_true, y_pred)], dtype=float)
    n = len(confs)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confs[mask].mean())
            emp_acc = float(correct[mask].mean())
            ece += (count / max(n, 1)) * abs(avg_conf - emp_acc)
        else:
            avg_conf = 0.0
            emp_acc = 0.0
        bins.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(emp_acc, 4),
            }
        )

    # Multiclass Brier score
    class_to_idx = {c: idx for idx, c in enumerate(classes)}
    brier_terms: list[float] = []
    for t, probs in zip(y_true, prob_rows):
        if not probs or t not in class_to_idx:
            continue
        one_hot = np.zeros(len(classes), dtype=float)
        one_hot[class_to_idx[t]] = 1.0
        p_arr = np.asarray(probs, dtype=float)
        if len(p_arr) == len(one_hot):
            brier_terms.append(float(np.sum((p_arr - one_hot) ** 2)))
    brier = float(np.mean(brier_terms)) if brier_terms else 0.0

    return {
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "bins": bins,
    }


def _compute_coverage_curve(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    total = max(len(records), 1)
    curve: list[dict[str, Any]] = []
    for thresh in COVERAGE_THRESHOLDS:
        auto = [
            r for r in records
            if r["confidence"] >= thresh and r["pred_priority"] != "urgent" and not r["is_short"]
        ]
        cov = len(auto) / total
        team_acc = (
            sum(1 for r in auto if r["true_team"] == r["pred_team"]) / len(auto)
            if auto else 0.0
        )
        prio_acc = (
            sum(1 for r in auto if r["true_priority"] == r["pred_priority"]) / len(auto)
            if auto else 0.0
        )
        curve.append(
            {
                "threshold": thresh,
                "auto_route_count": len(auto),
                "auto_route_coverage": round(cov, 4),
                "human_review_rate": round(1.0 - cov, 4),
                "auto_route_team_acc": round(team_acc, 4),
                "auto_route_priority_acc": round(prio_acc, 4),
            }
        )
    return curve


def _diagnose_failure(rec: dict[str, Any]) -> str:
    if rec["true_priority"] == "urgent" and rec["pred_priority"] != "urgent":
        return "Urgent priority under-predicted"
    if rec["needs_review"]:
        return "Ambiguous/uncertain ticket safely caught by needs_review"
    if rec["true_team"] != rec["pred_team"] and rec["confidence"] >= 0.70:
        return "High-confidence team confusion"
    if rec["true_priority"] != rec["pred_priority"] and rec["confidence"] >= 0.70:
        return "High-confidence priority mismatch"
    return "Borderline routing error"


def _select_failure_examples(records: list[dict[str, Any]], k: int = NUM_FAILURE_EXAMPLES) -> list[dict[str, Any]]:
    failures = [
        r for r in records
        if (r["true_team"] != r["pred_team"]) or (r["true_priority"] != r["pred_priority"])
    ]

    def _priority_key(r: dict[str, Any]) -> tuple[int, int, float]:
        urgent_miss = 0 if (r["true_priority"] == "urgent" and r["pred_priority"] != "urgent") else 1
        unflagged = 0 if not r["needs_review"] else 1
        return (urgent_miss, unflagged, -r["confidence"])

    failures.sort(key=_priority_key)
    selected: list[dict[str, Any]] = []
    for rec in failures[:k]:
        snippet = clean_text(f"{rec['subject']} — {rec['body']}")[:180]
        selected.append(
            {
                "ticket_id": rec["ticket_id"],
                "masked_snippet": snippet,
                "true_team": rec["true_team"],
                "pred_team": rec["pred_team"],
                "true_priority": rec["true_priority"],
                "pred_priority": rec["pred_priority"],
                "confidence": rec["confidence"],
                "needs_review": rec["needs_review"],
                "top_terms": rec["top_terms"],
                "diagnosis": _diagnose_failure(rec),
            }
        )
    return selected


def _render_markdown(metrics: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Support Ticket Triage — Evaluation & Error Analysis Report",
        "",
        f"- **Generated (UTC):** {metrics['evaluated_at']}",
        f"- **Model Version:** `{metrics['model_version']}`",
        f"- **Test Set Size:** {metrics['test_size']} tickets",
        f"- **Configured Confidence Threshold:** `{metrics['confidence_threshold']}`",
        "",
        "## 1. Headline Metrics",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Team Macro-F1 | {metrics['team']['macro_f1']:.4f} |",
        f"| Priority Macro-F1 | {metrics['priority']['macro_f1']:.4f} |",
        f"| Urgent Recall | {metrics['urgent_metrics']['recall']:.4f} |",
        f"| Urgent Precision | {metrics['urgent_metrics']['precision']:.4f} |",
        f"| Urgent F1 | {metrics['urgent_metrics']['f1']:.4f} |",
        f"| Team Calibration ECE (10 bins) | {metrics['calibration']['team']['ece']:.4f} |",
        f"| Team Multiclass Brier Score | {metrics['calibration']['team']['brier_score']:.4f} |",
        f"| Priority Calibration ECE (10 bins) | {metrics['calibration']['priority']['ece']:.4f} |",
        f"| Latency p50 / p95 / p99 (ms) | {metrics['latency_ms']['p50']:.2f} / {metrics['latency_ms']['p95']:.2f} / {metrics['latency_ms']['p99']:.2f} |",
        "",
        "## 2. Per-Class Recall & F1 — Team",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics["team"]["per_class"]:
        lines.append(
            f"| `{row['class']}` | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |"
        )

    lines.extend([
        "",
        "## 3. Per-Class Recall & F1 — Priority",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for row in metrics["priority"]["per_class"]:
        lines.append(
            f"| `{row['class']}` | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |"
        )

    lines.extend([
        "",
        "## 4. Calibration Reliability Table (Team Head)",
        "",
        "| Confidence Bin | Count | Avg Confidence | Empirical Accuracy |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for b in metrics["calibration"]["team"]["bins"]:
        lines.append(
            f"| `{b['bin']}` | {b['count']} | {b['avg_confidence']:.4f} | {b['empirical_accuracy']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Coverage-Accuracy Curve (Auto-Route vs. Human Review)",
        "",
        "| Threshold | Auto-Route Count | Auto-Route Coverage | Human Review Rate | Auto-Route Team Acc | Auto-Route Priority Acc |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in metrics["coverage_accuracy_curve"]:
        lines.append(
            f"| {row['threshold']:.2f} | {row['auto_route_count']} | {row['auto_route_coverage']:.2%} | "
            f"{row['human_review_rate']:.2%} | {row['auto_route_team_acc']:.2%} | {row['auto_route_priority_acc']:.2%} |"
        )

    lines.extend(["", "## 6. Failure Examples (Top 5)", ""])
    for idx, ex in enumerate(metrics["failure_examples"], start=1):
        terms = ", ".join(f"`{t}`" for t in ex["top_terms"]) if ex["top_terms"] else "_none_"
        lines.extend([
            f"### Example {idx}: `{ex['ticket_id']}` — {ex['diagnosis']}",
            f"- **True → Predicted Team:** `{ex['true_team']}` → `{ex['pred_team']}`",
            f"- **True → Predicted Priority:** `{ex['true_priority']}` → `{ex['pred_priority']}`",
            f"- **Confidence:** `{ex['confidence']:.4f}` | **Needs Review:** `{ex['needs_review']}`",
            f"- **Top Terms:** {terms}",
            f"- **Masked Text:** {ex['masked_snippet']}",
            "",
        ])

    lines.extend([
        "## 7. Next-Iteration Recommendations",
        "",
        "1. **Boost Urgent Recall:** Tune a dedicated urgent probability threshold or add domain keyword features (e.g., outage, breach, unauthorized) to catch P0 tickets with lower false negatives.",
        "2. **Metadata & Embeddings Upgrade:** Enable `--use-metadata` (channel + plan tier) and evaluate lightweight sentence embeddings for short/ambiguous tickets.",
        "3. **Active Learning Loop:** Periodically sample human-reviewed tickets from `logs/predictions.jsonl` to expand training coverage on borderline and merged `other` classes.",
        "",
    ])
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Support Ticket Triage model.")
    parser.add_argument("--model", type=Path, default=Path("models/triage_bundle.joblib"))
    parser.add_argument("--test-data", type=Path, default=Path("data/test_split.csv"))
    parser.add_argument("--report-out", type=Path, default=Path("reports/error_analysis.md"))
    parser.add_argument("--metrics-out", type=Path, default=Path("reports/metrics.json"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    predictor = TicketPredictor(model_path=args.model)
    test_df = pd.read_csv(args.test_data)

    # Warm up once before timing.
    if len(test_df) > 0:
        first = test_df.iloc[0]
        predictor.predict_one(
            ticket_id=_safe_str(first.get("ticket_id", "WARMUP")),
            subject=_safe_str(first.get("subject", "")),
            body=_safe_str(first.get("body", "")),
            channel=_safe_opt_str(first.get("channel")),
            plan_tier=_safe_opt_str(first.get("plan_tier")),
        )

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    team_prob_rows: list[list[float]] = []
    prio_prob_rows: list[list[float]] = []
    team_confs: list[float] = []
    prio_confs: list[float] = []

    for idx, row in test_df.iterrows():
        pred, details = predictor.predict_one_with_details(
            ticket_id=_safe_str(row.get("ticket_id", f"TEST-{idx}")),
            subject=_safe_str(row.get("subject", "")),
            body=_safe_str(row.get("body", "")),
            channel=_safe_opt_str(row.get("channel")),
            plan_tier=_safe_opt_str(row.get("plan_tier")),
        )
        latencies.append(float(pred["latency_ms"]))
        team_prob_rows.append(details["team_probs"])
        prio_prob_rows.append(details["priority_probs"])
        team_confs.append(float(details["team_prob"]))
        prio_confs.append(float(details["priority_prob"]))
        records.append(
            {
                "ticket_id": pred["ticket_id"],
                "subject": _safe_str(row.get("subject", "")),
                "body": _safe_str(row.get("body", "")),
                "true_team": _safe_str(row["team"]).strip().lower(),
                "pred_team": pred["team"],
                "true_priority": _safe_str(row["priority"]).strip().lower(),
                "pred_priority": pred["priority"],
                "confidence": float(pred["confidence"]),
                "needs_review": bool(pred["needs_review"]),
                "top_terms": pred["top_terms"],
                "is_short": details["token_count"] < 3,
            }
        )

    y_true_team = [r["true_team"] for r in records]
    y_pred_team = [r["pred_team"] for r in records]
    y_true_prio = [r["true_priority"] for r in records]
    y_pred_prio = [r["pred_priority"] for r in records]

    team_macro_f1, team_per_class = _compute_per_class_metrics(
        y_true_team, y_pred_team, predictor.team_classes
    )
    prio_macro_f1, prio_per_class = _compute_per_class_metrics(
        y_true_prio, y_pred_prio, predictor.priority_classes
    )

    urgent_row = next(
        (r for r in prio_per_class if r["class"] == "urgent"),
        {"class": "urgent", "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
    )

    team_cal = _compute_calibration(
        y_true_team, y_pred_team, team_confs, team_prob_rows, predictor.team_classes
    )
    prio_cal = _compute_calibration(
        y_true_prio, y_pred_prio, prio_confs, prio_prob_rows, predictor.priority_classes
    )
    coverage_curve = _compute_coverage_curve(records)
    failures = _select_failure_examples(records, k=NUM_FAILURE_EXAMPLES)

    lat_arr = np.asarray(latencies, dtype=float) if latencies else np.asarray([0.0])
    metrics = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": predictor.version,
        "confidence_threshold": predictor.confidence_threshold,
        "test_size": len(records),
        "team": {"macro_f1": team_macro_f1, "per_class": team_per_class},
        "priority": {"macro_f1": prio_macro_f1, "per_class": prio_per_class},
        "urgent_metrics": urgent_row,
        "calibration": {"team": team_cal, "priority": prio_cal},
        "coverage_accuracy_curve": coverage_curve,
        "latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
            "p99": round(float(np.percentile(lat_arr, 99)), 2),
        },
        "failure_examples": failures,
    }

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(_render_markdown(metrics), encoding="utf-8")

    print(f"Saved metrics to {args.metrics_out}")
    print(f"Saved error analysis report to {args.report_out}")
    print(
        f"Test — Team Macro-F1: {team_macro_f1:.4f} | Priority Macro-F1: {prio_macro_f1:.4f} | "
        f"Urgent Recall: {urgent_row['recall']:.4f} | p95 Latency: {metrics['latency_ms']['p95']:.2f} ms"
    )


if __name__ == "__main__":
    main()
