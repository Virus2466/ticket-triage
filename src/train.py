"""Training CLI for the Support Ticket Triage & Routing Service.

Loads a local CSV, normalizes columns, drops leakage fields, merges rare classes,
performs a stratified 70/15/15 train/val/test split, trains calibrated balanced
LogisticRegression pipelines for ``team`` and ``priority``, and writes:
- ``models/triage_bundle.joblib``
- ``models/metadata.json``
- ``data/test_split.csv``
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features import (
    OPTIONAL_METADATA_COLUMNS,
    build_feature_pipeline,
    normalize_and_filter_df,
)

MODEL_VERSION = "1.0.0"


def _stratified_split(
    df: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform a 70/15/15 stratified train/val/test split with safe fallback."""
    composite = df["team"].astype(str) + "__" + df["priority"].astype(str)
    if (composite.value_counts() >= 4).all():
        strat_key = composite
    elif (df["team"].value_counts() >= 4).all():
        strat_key = df["team"]
    else:
        strat_key = None

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=strat_key,
    )

    temp_composite = temp_df["team"].astype(str) + "__" + temp_df["priority"].astype(str)
    if (temp_composite.value_counts() >= 2).all():
        temp_strat = temp_composite
    elif (temp_df["team"].value_counts() >= 2).all():
        temp_strat = temp_df["team"]
    else:
        temp_strat = None

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_strat,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _select_features(df: pd.DataFrame, use_metadata: bool) -> Any:
    if use_metadata:
        return df[["text", *OPTIONAL_METADATA_COLUMNS]]
    return df["text"].tolist()


def _train_head(
    X_train: Any,
    y_train: pd.Series,
    use_metadata: bool,
    seed: int,
    calibrate: bool = True,
) -> Any:
    base_pipe = Pipeline(
        steps=[
            ("features", build_feature_pipeline(use_metadata=use_metadata)),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=1.5,
                    random_state=seed,
                ),
            ),
        ]
    )
    min_count = int(y_train.value_counts().min())
    if calibrate and min_count >= 3:
        cv_folds = min(3, min_count)
        model = CalibratedClassifierCV(
            estimator=base_pipe,
            method="sigmoid",
            cv=cv_folds,
        )
        model.fit(X_train, y_train)
        return model

    base_pipe.fit(X_train, y_train)
    return base_pipe


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Support Ticket Triage models.")
    parser.add_argument("--data", type=Path, default=Path("data/tickets.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--test-out", type=Path, default=Path("data/test_split.csv"))
    parser.add_argument("--use-metadata", action="store_true")
    parser.add_argument("--min-class-count", type=int, default=10)
    parser.add_argument("--confidence-threshold", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-calibrate", action="store_true")
    args = parser.parse_args()

    raw_df = pd.read_csv(args.data)
    df = normalize_and_filter_df(raw_df, min_class_count=args.min_class_count)
    train_df, val_df, test_df = _stratified_split(df, seed=args.seed)

    # Save held-out test split (without derived 'text' column) for unbiased evaluation.
    args.test_out.parent.mkdir(parents=True, exist_ok=True)
    test_export_cols = [c for c in test_df.columns if c != "text"]
    test_df[test_export_cols].to_csv(args.test_out, index=False)

    X_train = _select_features(train_df, args.use_metadata)
    X_val = _select_features(val_df, args.use_metadata)

    calibrate = not args.no_calibrate
    team_model = _train_head(
        X_train, train_df["team"], args.use_metadata, args.seed, calibrate=calibrate
    )
    priority_model = _train_head(
        X_train, train_df["priority"], args.use_metadata, args.seed, calibrate=calibrate
    )

    val_team_pred = team_model.predict(X_val)
    val_prio_pred = priority_model.predict(X_val)

    val_team_macro_f1 = float(f1_score(val_df["team"], val_team_pred, average="macro", zero_division=0))
    val_prio_macro_f1 = float(f1_score(val_df["priority"], val_prio_pred, average="macro", zero_division=0))

    urgent_mask = val_df["priority"] == "urgent"
    val_urgent_recall = (
        float(recall_score(urgent_mask, val_prio_pred == "urgent", zero_division=0))
        if urgent_mask.any()
        else 0.0
    )

    trained_at = datetime.now(timezone.utc).isoformat()
    team_classes = [str(c) for c in team_model.classes_]
    priority_classes = [str(c) for c in priority_model.classes_]

    feature_config = {
        "word_ngram_range": [1, 2],
        "char_ngram_range": [3, 5],
        "use_metadata": args.use_metadata,
        "min_class_count": args.min_class_count,
        "calibrated": calibrate,
    }

    bundle: dict[str, Any] = {
        "team_pipeline": team_model,
        "priority_pipeline": priority_model,
        "team_calibrator": None,
        "priority_calibrator": None,
        "team_classes": team_classes,
        "priority_classes": priority_classes,
        "confidence_threshold": float(args.confidence_threshold),
        "use_metadata": bool(args.use_metadata),
        "version": MODEL_VERSION,
        "trained_at": trained_at,
        "feature_config": feature_config,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = args.out_dir / "triage_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    metadata = {
        "version": MODEL_VERSION,
        "trained_at": trained_at,
        "data_path": str(args.data),
        "test_split_path": str(args.test_out),
        "splits": {
            "total": len(df),
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "team_distribution": {k: int(v) for k, v in df["team"].value_counts().items()},
        "priority_distribution": {k: int(v) for k, v in df["priority"].value_counts().items()},
        "validation_metrics": {
            "team_macro_f1": round(val_team_macro_f1, 4),
            "priority_macro_f1": round(val_prio_macro_f1, 4),
            "urgent_recall": round(val_urgent_recall, 4),
        },
        "confidence_threshold": float(args.confidence_threshold),
        "feature_config": feature_config,
    }
    metadata_path = args.out_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved model bundle to {bundle_path}")
    print(f"Saved test split ({len(test_df)} rows) to {args.test_out}")
    print(
        f"Validation — Team Macro-F1: {val_team_macro_f1:.4f} | "
        f"Priority Macro-F1: {val_prio_macro_f1:.4f} | "
        f"Urgent Recall: {val_urgent_recall:.4f}"
    )


if __name__ == "__main__":
    main()
