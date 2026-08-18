from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
)

from diabetes_ml.preprocessing import (
    prepare_dataset,
)
from diabetes_ml.schema import (
    FEATURE_ORDER,
)


RANDOM_STATE = 42


CANDIDATE_TREES = [
    50,
    100,
    150,
    200,
    300,
    500,
]


def create_model(
    n_estimators: int,
) -> RandomForestClassifier:
    """
    Create the Random Forest configuration
    evaluated during mobile deployment selection.
    """

    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=None,
    )


def evaluate_candidate(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int,
) -> dict:
    """
    Evaluate one Random Forest size using
    stratified 5-fold cross-validation.
    """

    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    accuracy_scores = []
    recall_scores = []
    f1_scores = []
    auc_scores = []
    inference_times = []

    for train_indices, val_indices in splitter.split(
        X,
        y,
    ):
        X_train = X.iloc[
            train_indices
        ]

        y_train = y.iloc[
            train_indices
        ]

        X_val = X.iloc[
            val_indices
        ]

        y_val = y.iloc[
            val_indices
        ]

        model = create_model(
            n_estimators
        )

        model.fit(
            X_train,
            y_train,
        )

        inference_start = (
            time.perf_counter()
        )

        predictions = model.predict(
            X_val
        )

        inference_elapsed = (
            time.perf_counter()
            - inference_start
        )

        probabilities = (
            model.predict_proba(
                X_val
            )[:, 1]
        )

        accuracy_scores.append(
            accuracy_score(
                y_val,
                predictions,
            )
        )

        recall_scores.append(
            recall_score(
                y_val,
                predictions,
            )
        )

        f1_scores.append(
            f1_score(
                y_val,
                predictions,
            )
        )

        auc_scores.append(
            roc_auc_score(
                y_val,
                probabilities,
            )
        )

        inference_times.append(
            (
                inference_elapsed
                / len(X_val)
            )
            * 1_000_000
        )

    return {
        "Trees": n_estimators,

        "CV Accuracy":
            float(
                np.mean(
                    accuracy_scores
                )
            ),

        "CV Recall":
            float(
                np.mean(
                    recall_scores
                )
            ),

        "CV F1":
            float(
                np.mean(
                    f1_scores
                )
            ),

        "CV ROC-AUC":
            float(
                np.mean(
                    auc_scores
                )
            ),

        "Inference us/sample":
            float(
                np.mean(
                    inference_times
                )
            ),
    }


def export_with_sklite(
    model: RandomForestClassifier,
    output_path: str | Path,
) -> int:
    """
    Export a trained Random Forest to the
    SkLite JSON format used by Flutter.

    Returns the generated file size in bytes.
    """

    try:
        from sklite import LazyExport

    except ImportError as exc:
        raise RuntimeError(
            "SkLite is not installed. "
            "Install it with: pip install sklite"
        ) from exc

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    exporter = LazyExport(
        model
    )

    exporter.save(
        str(output_path)
    )

    return output_path.stat().st_size


def create_feature_schema(
    output_path: str | Path,
) -> None:
    """
    Store the exact feature order expected
    by both Python and Flutter.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    schema = {
        "version": 1,

        "feature_count":
            len(
                FEATURE_ORDER
            ),

        "features":
            FEATURE_ORDER,

        "encoding": {
            "Gender": {
                "Female": 0,
                "Male": 1,
            },

            "YesNo": {
                "No": 0,
                "Yes": 1,
            },
        },

        "target": {
            "Negative": 0,
            "Positive": 1,
        },
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            schema,
            file,
            indent=2,
        )


def main() -> None:

    dataset_path = Path(
        "data/raw/"
        "diabetes_data_upload.csv"
    )

    X, y = prepare_dataset(
        dataset_path,
        remove_exact_duplicates=True,
    )

    print(
        f"Unique samples: {len(X)}"
    )

    print()

    rows = []

    for n_estimators in CANDIDATE_TREES:

        print(
            f"Evaluating RF with "
            f"{n_estimators} trees..."
        )

        result = evaluate_candidate(
            X=X,
            y=y,
            n_estimators=n_estimators,
        )

        rows.append(
            result
        )

        print(
            f"  Accuracy: "
            f"{result['CV Accuracy']:.4f}"
        )

        print(
            f"  Recall: "
            f"{result['CV Recall']:.4f}"
        )

        print(
            f"  F1: "
            f"{result['CV F1']:.4f}"
        )

        print(
            f"  ROC-AUC: "
            f"{result['CV ROC-AUC']:.4f}"
        )

        print(
            f"  Inference: "
            f"{result['Inference us/sample']:.2f} us/sample"
        )

        print()

    results = pd.DataFrame(
        rows
    )

    results = results.sort_values(
        by=[
            "CV F1",
            "CV Recall",
            "CV ROC-AUC",
        ],
        ascending=False,
    ).reset_index(
        drop=True
    )

    metrics_path = Path(
        "reports/metrics/"
        "rf_mobile_selection.csv"
    )

    metrics_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        metrics_path,
        index=False,
    )

    print(
        "=" * 90
    )

    print(
        "MOBILE RANDOM FOREST COMPARISON"
    )

    print(
        "=" * 90
    )

    print(
        results.round(
            4
        ).to_string(
            index=False
        )
    )

    print()

    print(
        "Do not automatically deploy "
        "the first ranked model."
    )

    print(
        "Choose the smallest model whose "
        "performance remains close to the best."
    )

    create_feature_schema(
        "flutter/feature_schema.json"
    )

    print()

    print(
        "Feature schema saved to: "
        "flutter/feature_schema.json"
    )


if __name__ == "__main__":
    main()