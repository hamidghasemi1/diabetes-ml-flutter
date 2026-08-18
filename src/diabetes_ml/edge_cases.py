from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diabetes_ml.benchmark import (
    get_model_factories,
    get_prediction_scores,
)

from diabetes_ml.preprocessing import (
    create_train_test_split,
)

from diabetes_ml.schema import (
    FEATURE_ORDER,
    SYMPTOM_COLUMNS,
)


# Ages selected to cover a broad range
# while keeping the stress test compact.
DEFAULT_AGES = [
    20,
    30,
    40,
    50,
    60,
    70,
]


def generate_symptom_patterns(
    max_active_symptoms: int = 2,
) -> list[tuple[str, ...]]:
    """
    Generate symptom combinations from:

        0 active symptoms
        1 active symptom
        ...
        max_active_symptoms

    Example:
        ()
        ("Polyuria",)
        ("Polyuria", "Polydipsia")
    """

    if max_active_symptoms < 0:
        raise ValueError(
            "max_active_symptoms cannot be negative"
        )

    if max_active_symptoms > len(
        SYMPTOM_COLUMNS
    ):
        raise ValueError(
            "max_active_symptoms exceeds "
            "available symptom count"
        )

    patterns: list[
        tuple[str, ...]
    ] = []

    for symptom_count in range(
        max_active_symptoms + 1
    ):

        patterns.extend(
            itertools.combinations(
                SYMPTOM_COLUMNS,
                symptom_count,
            )
        )

    return patterns


def build_synthetic_cases(
    ages: list[int],
    max_active_symptoms: int = 2,
) -> pd.DataFrame:
    """
    Build synthetic low-symptom cases.

    Gender encoding follows the project schema:

        Female -> 0
        Male   -> 1
    """

    patterns = generate_symptom_patterns(
        max_active_symptoms
    )

    rows = []

    for age in ages:

        for gender in [
            0,
            1,
        ]:

            for active_symptoms in patterns:

                row = {
                    feature: 0.0
                    for feature in FEATURE_ORDER
                }

                row["Age"] = float(age)
                row["Gender"] = float(gender)

                for symptom in active_symptoms:
                    row[symptom] = 1.0

                row["symptom_count"] = len(
                    active_symptoms
                )

                row["active_symptoms"] = (
                    ", ".join(
                        active_symptoms
                    )
                    if active_symptoms
                    else "None"
                )

                rows.append(
                    row
                )

    return pd.DataFrame(
        rows
    )


def stress_test_model(
    model_name: str,
    model,
    synthetic_cases: pd.DataFrame,
) -> pd.DataFrame:
    """
    Run a fitted classifier against synthetic cases.
    """

    X_synthetic = synthetic_cases[
        FEATURE_ORDER
    ]

    predictions = np.asarray(
        model.predict(
            X_synthetic
        )
    ).astype(
        int
    ).reshape(
        -1
    )

    scores = get_prediction_scores(
        model,
        X_synthetic,
    )

    result = synthetic_cases.copy()

    result.insert(
        0,
        "Model",
        model_name,
    )

    result["Prediction"] = predictions
    result["Positive Score"] = scores

    result["Gender Label"] = (
        result["Gender"]
        .map(
            {
                0.0: "Female",
                1.0: "Male",
            }
        )
    )

    return result


def build_model_summary(
    stress_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize model behavior by symptom count.
    """

    summary = (
        stress_results
        .groupby(
            [
                "Model",
                "symptom_count",
            ],
            as_index=False,
        )
        .agg(
            Cases=(
                "Prediction",
                "size",
            ),
            Positive_Predictions=(
                "Prediction",
                "sum",
            ),
            Mean_Positive_Score=(
                "Positive Score",
                "mean",
            ),
        )
    )

    summary[
        "Positive Prediction Rate"
    ] = (
        summary[
            "Positive_Predictions"
        ]
        / summary[
            "Cases"
        ]
    )

    return summary


def build_gender_summary(
    stress_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Examine whether model behavior changes
    substantially between gender values.
    """

    summary = (
        stress_results
        .groupby(
            [
                "Model",
                "Gender Label",
                "symptom_count",
            ],
            as_index=False,
        )
        .agg(
            Cases=(
                "Prediction",
                "size",
            ),
            Positive_Predictions=(
                "Prediction",
                "sum",
            ),
            Mean_Positive_Score=(
                "Positive Score",
                "mean",
            ),
        )
    )

    summary[
        "Positive Prediction Rate"
    ] = (
        summary[
            "Positive_Predictions"
        ]
        / summary[
            "Cases"
        ]
    )

    return summary


def build_single_symptom_summary(
    stress_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Analyze every individual symptom when it is
    the only active symptom.
    """

    single_cases = stress_results[
        stress_results[
            "symptom_count"
        ] == 1
    ]

    summary = (
        single_cases
        .groupby(
            [
                "Model",
                "active_symptoms",
            ],
            as_index=False,
        )
        .agg(
            Cases=(
                "Prediction",
                "size",
            ),
            Positive_Predictions=(
                "Prediction",
                "sum",
            ),
            Mean_Positive_Score=(
                "Positive Score",
                "mean",
            ),
        )
    )

    summary[
        "Positive Prediction Rate"
    ] = (
        summary[
            "Positive_Predictions"
        ]
        / summary[
            "Cases"
        ]
    )

    return (
        summary
        .sort_values(
            [
                "Model",
                "Positive Prediction Rate",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .reset_index(
            drop=True
        )
    )


def build_all_no_summary(
    stress_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Inspect cases where every symptom is No.
    """

    all_no_cases = stress_results[
        stress_results[
            "symptom_count"
        ] == 0
    ]

    return (
        all_no_cases[
            [
                "Model",
                "Age",
                "Gender Label",
                "Prediction",
                "Positive Score",
            ]
        ]
        .sort_values(
            [
                "Model",
                "Age",
                "Gender Label",
            ]
        )
        .reset_index(
            drop=True
        )
    )


def save_positive_rate_plot(
    summary: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """
    Plot the synthetic positive prediction rate
    for each model by symptom count.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axis = plt.subplots(
        figsize=(
            12,
            7,
        )
    )

    for model_name in (
        summary[
            "Model"
        ].unique()
    ):

        model_data = summary[
            summary[
                "Model"
            ] == model_name
        ]

        axis.plot(
            model_data[
                "symptom_count"
            ],
            model_data[
                "Positive Prediction Rate"
            ],
            marker="o",
            label=model_name,
        )

    axis.set_title(
        "Model Behavior on Synthetic Low-Symptom Cases"
    )

    axis.set_xlabel(
        "Number of Active Symptoms"
    )

    axis.set_ylabel(
        "Positive Prediction Rate"
    )

    axis.set_ylim(
        -0.02,
        1.02,
    )

    axis.set_xticks(
        sorted(
            summary[
                "symptom_count"
            ].unique()
        )
    )

    axis.grid(
        alpha=0.25
    )

    axis.legend(
        bbox_to_anchor=(
            1.02,
            1,
        ),
        loc="upper left",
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


def run_stress_test(
    dataset_path: str | Path,
    reports_path: str | Path,
    max_active_symptoms: int = 2,
) -> None:
    """
    Train all benchmark models and run synthetic
    edge-case analysis.
    """

    (
        X_train,
        _,
        y_train,
        _,
    ) = create_train_test_split(
        dataset_path=dataset_path,
        test_size=0.20,
        random_state=42,
    )

    synthetic_cases = (
        build_synthetic_cases(
            ages=DEFAULT_AGES,
            max_active_symptoms=max_active_symptoms,
        )
    )

    print(
        f"Synthetic cases: "
        f"{len(synthetic_cases)}"
    )

    print()

    model_factories = (
        get_model_factories()
    )

    all_results = []

    for (
        model_name,
        model_factory,
    ) in model_factories.items():

        print(
            f"Stress testing: "
            f"{model_name}"
        )

        model = model_factory()

        model.fit(
            X_train,
            y_train,
        )

        result = stress_test_model(
            model_name=model_name,
            model=model,
            synthetic_cases=synthetic_cases,
        )

        all_results.append(
            result
        )

    stress_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    model_summary = (
        build_model_summary(
            stress_results
        )
    )

    gender_summary = (
        build_gender_summary(
            stress_results
        )
    )

    single_symptom_summary = (
        build_single_symptom_summary(
            stress_results
        )
    )

    all_no_summary = (
        build_all_no_summary(
            stress_results
        )
    )

    reports_path = Path(
        reports_path
    )

    metrics_path = (
        reports_path
        / "metrics"
    )

    figures_path = (
        reports_path
        / "figures"
    )

    metrics_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    stress_results.to_csv(
        metrics_path
        / "synthetic_edge_cases.csv",
        index=False,
    )

    model_summary.to_csv(
        metrics_path
        / "edge_case_summary.csv",
        index=False,
    )

    gender_summary.to_csv(
        metrics_path
        / "edge_case_gender_summary.csv",
        index=False,
    )

    single_symptom_summary.to_csv(
        metrics_path
        / "single_symptom_model_behavior.csv",
        index=False,
    )

    all_no_summary.to_csv(
        metrics_path
        / "all_no_symptom_cases.csv",
        index=False,
    )

    save_positive_rate_plot(
        model_summary,
        figures_path
        / "edge_case_model_behavior.png",
    )

    print()
    print(
        "=" * 85
    )

    print(
        "LOW-SYMPTOM MODEL BEHAVIOR"
    )

    print(
        "=" * 85
    )

    print(
        model_summary[
            [
                "Model",
                "symptom_count",
                "Cases",
                "Positive_Predictions",
                "Positive Prediction Rate",
                "Mean_Positive_Score",
            ]
        ]
        .round(4)
        .to_string(
            index=False
        )
    )

    print()

    print(
        "Reports saved to:"
    )

    print(
        metrics_path
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Stress-test diabetes classifiers "
            "using synthetic low-symptom cases."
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

    parser.add_argument(
        "--max-symptoms",
        type=int,
        default=2,
        help=(
            "Maximum number of active symptoms "
            "in generated synthetic cases."
        ),
    )

    args = parser.parse_args()

    run_stress_test(
        dataset_path=args.data,
        reports_path=args.reports,
        max_active_symptoms=args.max_symptoms,
    )


if __name__ == "__main__":
    main()