from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from sklearn.base import ClassifierMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from diabetes_ml.preprocessing import (
    create_train_test_split,
)


RANDOM_STATE = 42


ModelFactory = Callable[
    [],
    ClassifierMixin,
]


def get_model_factories() -> dict[
    str,
    ModelFactory,
]:
    """
    Return fresh model instances through factories.

    Factories are used instead of reusing fitted models,
    especially during cross-validation.
    """

    return {

        "Logistic Regression": lambda: Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),

        "KNN": lambda: Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    KNeighborsClassifier(
                        n_neighbors=7,
                        weights="distance",
                    ),
                ),
            ]
        ),

        "SVM (RBF)": lambda: Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),

        "Gaussian NB": lambda: GaussianNB(),

        "Decision Tree": lambda: DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),

        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),

        "Extra Trees": lambda: ExtraTreesClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced",
        ),

        "Gradient Boosting": lambda: GradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),

        "HistGradientBoosting": (
            lambda: HistGradientBoostingClassifier(
                random_state=RANDOM_STATE,
            )
        ),

        "XGBoost": lambda: XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        ),

        "CatBoost": lambda: CatBoostClassifier(
            iterations=300,
            depth=5,
            learning_rate=0.03,
            loss_function="Logloss",
            verbose=False,
            random_seed=RANDOM_STATE,
            allow_writing_files=False,
            thread_count=-1,
        ),
    }


def get_prediction_scores(
    model,
    X: pd.DataFrame,
) -> np.ndarray:
    """
    Get continuous prediction scores for ROC-AUC.
    """

    if hasattr(
        model,
        "predict_proba",
    ):
        probabilities = (
            model.predict_proba(X)
        )

        return np.asarray(
            probabilities
        )[:, 1]

    if hasattr(
        model,
        "decision_function",
    ):
        return np.asarray(
            model.decision_function(X)
        )

    return np.asarray(
        model.predict(X),
        dtype=float,
    )


def evaluate_predictions(
    y_true: pd.Series,
    predictions: np.ndarray,
    prediction_scores: np.ndarray,
) -> dict[str, float | int]:
    """
    Calculate test-set classification metrics.
    """

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[
            0,
            1,
        ],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    return {
        "Accuracy": accuracy_score(
            y_true,
            predictions,
        ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                y_true,
                predictions,
            ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "Specificity": specificity,

        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "ROC-AUC": roc_auc_score(
            y_true,
            prediction_scores,
        ),

        "MCC": matthews_corrcoef(
            y_true,
            predictions,
        ),

        "True Negatives": int(tn),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Positives": int(tp),
    }


def cross_validate_model(
    model_factory: ModelFactory,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> dict[str, float]:
    """
    Perform manual stratified cross-validation.

    Manual CV keeps the benchmark compatible with
    external estimators such as CatBoost while still
    using exactly the same folds for every model.
    """

    cross_validator = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    accuracy_scores = []
    balanced_accuracy_scores = []
    f1_scores = []
    auc_scores = []

    for (
        fold_train_indices,
        fold_validation_indices,
    ) in cross_validator.split(
        X_train,
        y_train,
    ):

        model = model_factory()

        X_fold_train = X_train.iloc[
            fold_train_indices
        ]

        y_fold_train = y_train.iloc[
            fold_train_indices
        ]

        X_fold_validation = X_train.iloc[
            fold_validation_indices
        ]

        y_fold_validation = y_train.iloc[
            fold_validation_indices
        ]

        model.fit(
            X_fold_train,
            y_fold_train,
        )

        predictions = np.asarray(
            model.predict(
                X_fold_validation
            )
        ).astype(
            int
        ).reshape(
            -1
        )

        prediction_scores = (
            get_prediction_scores(
                model,
                X_fold_validation,
            )
        )

        accuracy_scores.append(
            accuracy_score(
                y_fold_validation,
                predictions,
            )
        )

        balanced_accuracy_scores.append(
            balanced_accuracy_score(
                y_fold_validation,
                predictions,
            )
        )

        f1_scores.append(
            f1_score(
                y_fold_validation,
                predictions,
            )
        )

        auc_scores.append(
            roc_auc_score(
                y_fold_validation,
                prediction_scores,
            )
        )

    return {
        "CV Accuracy Mean":
            float(
                np.mean(
                    accuracy_scores
                )
            ),

        "CV Accuracy Std":
            float(
                np.std(
                    accuracy_scores
                )
            ),

        "CV Balanced Accuracy Mean":
            float(
                np.mean(
                    balanced_accuracy_scores
                )
            ),

        "CV F1 Mean":
            float(
                np.mean(
                    f1_scores
                )
            ),

        "CV F1 Std":
            float(
                np.std(
                    f1_scores
                )
            ),

        "CV ROC-AUC Mean":
            float(
                np.mean(
                    auc_scores
                )
            ),

        "CV ROC-AUC Std":
            float(
                np.std(
                    auc_scores
                )
            ),
    }


def benchmark_models(
    dataset_path: str | Path,
) -> pd.DataFrame:
    """
    Benchmark all candidate models using the same
    untouched test set and training data.
    """

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = create_train_test_split(
        dataset_path=dataset_path,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    model_factories = (
        get_model_factories()
    )

    results = []

    print(
        f"Training samples: {len(X_train)}"
    )

    print(
        f"Test samples: {len(X_test)}"
    )

    print()

    for (
        model_name,
        model_factory,
    ) in model_factories.items():

        print(
            f"Benchmarking: {model_name}"
        )

        model = model_factory()

        training_start = (
            time.perf_counter()
        )

        model.fit(
            X_train,
            y_train,
        )

        training_time = (
            time.perf_counter()
            - training_start
        )

        inference_start = (
            time.perf_counter()
        )

        predictions = np.asarray(
            model.predict(
                X_test
            )
        ).astype(
            int
        ).reshape(
            -1
        )

        inference_time = (
            time.perf_counter()
            - inference_start
        )

        prediction_scores = (
            get_prediction_scores(
                model,
                X_test,
            )
        )

        metrics = evaluate_predictions(
            y_true=y_test,
            predictions=predictions,
            prediction_scores=prediction_scores,
        )

        cv_metrics = cross_validate_model(
            model_factory=model_factory,
            X_train=X_train,
            y_train=y_train,
        )

        result = {
            "Model": model_name,
            **metrics,
            **cv_metrics,

            "Training Time (ms)":
                training_time
                * 1000,

            "Inference Time (us/sample)":
                (
                    inference_time
                    / len(X_test)
                    * 1_000_000
                ),
        }

        results.append(
            result
        )

        print(
            f"  Accuracy: "
            f"{metrics['Accuracy']:.4f}"
        )

        print(
            f"  Recall: "
            f"{metrics['Recall']:.4f}"
        )

        print(
            f"  F1: "
            f"{metrics['F1']:.4f}"
        )

        print(
            f"  ROC-AUC: "
            f"{metrics['ROC-AUC']:.4f}"
        )

        print(
            f"  False Negatives: "
            f"{metrics['False Negatives']}"
        )

        print()

    result_dataframe = (
        pd.DataFrame(
            results
        )
        .sort_values(
            by=[
                "ROC-AUC",
                "Recall",
                "F1",
            ],
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    result_dataframe.insert(
        0,
        "Rank",
        range(
            1,
            len(
                result_dataframe
            ) + 1,
        ),
    )

    return result_dataframe


def save_benchmark_plot(
    results: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """
    Create a compact benchmark chart for README.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_data = (
        results
        .set_index(
            "Model"
        )[
            [
                "Accuracy",
                "Recall",
                "F1",
                "ROC-AUC",
            ]
        ]
    )

    axis = plot_data.plot.bar(
        figsize=(
            14,
            7,
        ),
    )

    axis.set_title(
        "Model Benchmark on the Held-Out Test Set"
    )

    axis.set_xlabel(
        "Model"
    )

    axis.set_ylabel(
        "Score"
    )

    axis.set_ylim(
        0.5,
        1.02,
    )

    axis.tick_params(
        axis="x",
        rotation=45,
    )

    axis.legend(
        loc="lower right"
    )

    figure = (
        axis.get_figure()
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=170,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


def save_results(
    results: pd.DataFrame,
    reports_path: str | Path,
) -> None:
    """
    Save benchmark metrics and visualization.
    """

    reports_path = Path(
        reports_path
    )

    metrics_directory = (
        reports_path
        / "metrics"
    )

    figures_directory = (
        reports_path
        / "figures"
    )

    metrics_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        metrics_directory
        / "model_benchmark.csv"
    )

    figure_path = (
        figures_directory
        / "model_benchmark.png"
    )

    results.to_csv(
        csv_path,
        index=False,
    )

    save_benchmark_plot(
        results,
        figure_path,
    )

    print(
        f"Results saved to: {csv_path}"
    )

    print(
        f"Plot saved to: {figure_path}"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark machine learning models "
            "for early diabetes risk prediction."
        )
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            "data/raw/"
            "diabetes_data_upload.csv"
        ),
    )

    parser.add_argument(
        "--reports",
        type=Path,
        default=Path(
            "reports"
        ),
    )

    args = parser.parse_args()

    results = benchmark_models(
        dataset_path=args.data
    )

    print()
    print(
        "=" * 90
    )

    print(
        "FINAL RANKING"
    )

    print(
        "=" * 90
    )

    print(
        results[
            [
                "Rank",
                "Model",
                "Accuracy",
                "Recall",
                "Specificity",
                "F1",
                "ROC-AUC",
                "False Negatives",
                "CV ROC-AUC Mean",
            ]
        ]
        .round(4)
        .to_string(
            index=False
        )
    )

    print()

    save_results(
        results=results,
        reports_path=args.reports,
    )


if __name__ == "__main__":
    main()