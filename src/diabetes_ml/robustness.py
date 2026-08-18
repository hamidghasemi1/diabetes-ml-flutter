from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from diabetes_ml.preprocessing import (
    create_train_test_split,
)

from diabetes_ml.schema import (
    FEATURE_ORDER,
    SYMPTOM_COLUMNS,
)


RANDOM_STATE = 42


def add_symptom_count(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Calculate the number of active symptoms
    in an already encoded dataframe.
    """

    return (
        dataframe[
            SYMPTOM_COLUMNS
        ]
        .sum(axis=1)
        .astype(int)
    )


def augment_low_symptom_negatives(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    copies_per_sample: int = 3,
    age_jitter: int = 3,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Create conservative augmented samples from
    REAL negative low-symptom training examples.

    Only age is slightly perturbed.

    Symptoms, gender and class label are preserved.
    """

    rng = np.random.default_rng(
        random_state
    )

    symptom_count = add_symptom_count(
        X_train
    )

    eligible_mask = (
        (y_train == 0)
        & (symptom_count <= 2)
    )

    negative_controls = (
        X_train[
            eligible_mask
        ]
        .copy()
    )

    augmented_rows = []

    for _, row in negative_controls.iterrows():

        for _ in range(
            copies_per_sample
        ):

            augmented = row.copy()

            age_change = rng.integers(
                -age_jitter,
                age_jitter + 1,
            )

            augmented["Age"] = np.clip(
                augmented["Age"]
                + age_change,
                16,
                100,
            )

            augmented_rows.append(
                augmented
            )

    if not augmented_rows:
        return (
            X_train.copy(),
            y_train.copy(),
        )

    X_augmented = pd.DataFrame(
        augmented_rows,
        columns=FEATURE_ORDER,
    )

    y_augmented = pd.Series(
        np.zeros(
            len(X_augmented),
            dtype=int,
        ),
        name=y_train.name,
    )

    X_result = pd.concat(
        [
            X_train,
            X_augmented,
        ],
        ignore_index=True,
    )

    y_result = pd.concat(
        [
            y_train,
            y_augmented,
        ],
        ignore_index=True,
    )

    return (
        X_result,
        y_result,
    )


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    class_weight=None,
) -> RandomForestClassifier:

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=1,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    return model


def evaluate_at_threshold(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> dict:

    probabilities = (
        model.predict_proba(
            X_test
        )[:, 1]
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[
            0,
            1,
        ],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp
        else 0.0
    )

    return {
        "threshold": threshold,

        "accuracy": accuracy_score(
            y_test,
            predictions,
        ),

        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),

        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),

        "specificity": specificity,

        "f1": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),

        "roc_auc": roc_auc_score(
            y_test,
            probabilities,
        ),

        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "true_negative": int(tn),
    }


def main() -> None:

    dataset_path = Path(
        "data/raw/"
        "diabetes_data_upload.csv"
    )

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = create_train_test_split(
        dataset_path,
        random_state=RANDOM_STATE,
    )

    print(
        f"Original train samples: "
        f"{len(X_train)}"
    )

    X_augmented, y_augmented = (
        augment_low_symptom_negatives(
            X_train,
            y_train,
            copies_per_sample=3,
        )
    )

    print(
        f"Augmented train samples: "
        f"{len(X_augmented)}"
    )

    print(
        f"Synthetic controls added: "
        f"{len(X_augmented) - len(X_train)}"
    )

    models = {
        "Baseline RF":
            train_random_forest(
                X_train,
                y_train,
            ),

        "Balanced RF":
            train_random_forest(
                X_train,
                y_train,
                class_weight="balanced",
            ),

        "Augmented RF":
            train_random_forest(
                X_augmented,
                y_augmented,
                class_weight="balanced",
            ),
    }

    thresholds = [
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
    ]

    rows = []

    for model_name, model in models.items():

        print()
        print(
            "=" * 70
        )

        print(
            model_name
        )

        print(
            "=" * 70
        )

        for threshold in thresholds:

            metrics = (
                evaluate_at_threshold(
                    model,
                    X_test,
                    y_test,
                    threshold,
                )
            )

            rows.append(
                {
                    "Model": model_name,
                    **metrics,
                }
            )

            print(
                f"T={threshold:.2f} | "
                f"Acc={metrics['accuracy']:.3f} | "
                f"Recall={metrics['recall']:.3f} | "
                f"Spec={metrics['specificity']:.3f} | "
                f"F1={metrics['f1']:.3f} | "
                f"FN={metrics['false_negative']} | "
                f"FP={metrics['false_positive']}"
            )

    results = pd.DataFrame(
        rows
    )

    output_path = Path(
        "reports/metrics/"
        "random_forest_robustness.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print()
    print(
        f"Results saved to: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()