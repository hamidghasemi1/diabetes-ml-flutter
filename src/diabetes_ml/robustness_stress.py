from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from diabetes_ml.edge_cases import (
    DEFAULT_AGES,
    build_gender_summary,
    build_model_summary,
    build_single_symptom_summary,
    build_synthetic_cases,
    stress_test_model,
)
from diabetes_ml.preprocessing import (
    create_train_test_split,
)
from diabetes_ml.robustness import (
    augment_low_symptom_negatives,
    train_random_forest,
)


RANDOM_STATE = 42


def build_random_forest_variants(
    X_train: pd.DataFrame,
    y_train: pd.Series,
):
    """
    Train three Random Forest variants:

    1. Baseline
    2. Class-balanced
    3. Controlled low-symptom augmentation
    """

    X_augmented, y_augmented = (
        augment_low_symptom_negatives(
            X_train=X_train,
            y_train=y_train,
            copies_per_sample=3,
            age_jitter=3,
            random_state=RANDOM_STATE,
        )
    )

    models = {
        "Baseline RF": train_random_forest(
            X_train,
            y_train,
            class_weight=None,
        ),

        "Balanced RF": train_random_forest(
            X_train,
            y_train,
            class_weight="balanced",
        ),

        "Augmented RF": train_random_forest(
            X_augmented,
            y_augmented,
            class_weight="balanced",
        ),
    }

    print(
        f"Original training samples: "
        f"{len(X_train)}"
    )

    print(
        f"Augmented training samples: "
        f"{len(X_augmented)}"
    )

    print(
        f"Synthetic controls added: "
        f"{len(X_augmented) - len(X_train)}"
    )

    return models


def build_comparison_table(
    model_summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a compact table:

    Model | 0 symptoms | 1 symptom | 2 symptoms
    """

    comparison = (
        model_summary
        .pivot(
            index="Model",
            columns="symptom_count",
            values="Positive Prediction Rate",
        )
        .reset_index()
    )

    comparison.columns.name = None

    comparison = comparison.rename(
        columns={
            0: "0 Symptoms Positive Rate",
            1: "1 Symptom Positive Rate",
            2: "2 Symptoms Positive Rate",
        }
    )

    return comparison


def build_gender_comparison(
    gender_summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare Female/Male prediction rates
    for low-symptom cases.
    """

    return (
        gender_summary[
            [
                "Model",
                "Gender Label",
                "symptom_count",
                "Cases",
                "Positive Prediction Rate",
                "Mean_Positive_Score",
            ]
        ]
        .sort_values(
            [
                "Model",
                "symptom_count",
                "Gender Label",
            ]
        )
        .reset_index(
            drop=True
        )
    )


def build_baseline_delta(
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    """
    Show how Balanced/Augmented models differ
    from the Baseline Random Forest.
    """

    baseline = comparison[
        comparison["Model"] == "Baseline RF"
    ]

    if baseline.empty:
        raise ValueError(
            "Baseline RF results were not found"
        )

    baseline = baseline.iloc[0]

    rows = []

    rate_columns = [
        "0 Symptoms Positive Rate",
        "1 Symptom Positive Rate",
        "2 Symptoms Positive Rate",
    ]

    for _, row in comparison.iterrows():

        result = {
            "Model": row["Model"],
        }

        for column in rate_columns:
            result[
                f"{column} Delta"
            ] = (
                row[column]
                - baseline[column]
            )

        rows.append(
            result
        )

    return pd.DataFrame(
        rows
    )


def save_comparison_plot(
    comparison: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """
    Save a README-friendly comparison chart.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_data = (
        comparison
        .set_index("Model")
        [
            [
                "0 Symptoms Positive Rate",
                "1 Symptom Positive Rate",
                "2 Symptoms Positive Rate",
            ]
        ]
    )

    axis = plot_data.plot.bar(
        figsize=(10, 6)
    )

    axis.set_title(
        "Random Forest Robustness on Low-Symptom Inputs"
    )

    axis.set_xlabel(
        "Model Variant"
    )

    axis.set_ylabel(
        "Positive Prediction Rate"
    )

    axis.set_ylim(
        0,
        1,
    )

    axis.tick_params(
        axis="x",
        rotation=0,
    )

    axis.legend(
        title="Synthetic Input"
    )

    figure = axis.get_figure()

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=170,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


def main() -> None:

    (
        X_train,
        _,
        y_train,
        _,
    ) = create_train_test_split(
        dataset_path=(
            "data/raw/"
            "diabetes_data_upload.csv"
        ),
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    models = build_random_forest_variants(
        X_train,
        y_train,
    )

    synthetic_cases = build_synthetic_cases(
        ages=DEFAULT_AGES,
        max_active_symptoms=2,
    )

    print(
        f"Synthetic cases per model: "
        f"{len(synthetic_cases)}"
    )

    all_results = []

    for model_name, model in models.items():

        print(
            f"Stress testing: {model_name}"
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

    model_summary = build_model_summary(
        stress_results
    )

    gender_summary = build_gender_summary(
        stress_results
    )

    single_symptom_summary = (
        build_single_symptom_summary(
            stress_results
        )
    )

    comparison = build_comparison_table(
        model_summary
    )

    gender_comparison = (
        build_gender_comparison(
            gender_summary
        )
    )

    baseline_delta = build_baseline_delta(
        comparison
    )

    metrics_dir = Path(
        "reports/metrics"
    )

    figures_dir = Path(
        "reports/figures"
    )

    metrics_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    stress_results.to_csv(
        metrics_dir
        / "rf_variant_synthetic_cases.csv",
        index=False,
    )

    comparison.to_csv(
        metrics_dir
        / "rf_robustness_comparison.csv",
        index=False,
    )

    gender_comparison.to_csv(
        metrics_dir
        / "rf_robustness_gender.csv",
        index=False,
    )

    single_symptom_summary.to_csv(
        metrics_dir
        / "rf_single_symptom_comparison.csv",
        index=False,
    )

    baseline_delta.to_csv(
        metrics_dir
        / "rf_robustness_delta.csv",
        index=False,
    )

    save_comparison_plot(
        comparison,
        figures_dir
        / "rf_robustness_comparison.png",
    )

    print()

    print(
        "=" * 90
    )

    print(
        "RANDOM FOREST ROBUSTNESS COMPARISON"
    )

    print(
        "=" * 90
    )

    print(
        comparison
        .round(4)
        .to_string(
            index=False
        )
    )

    print()

    print(
        "=" * 90
    )

    print(
        "CHANGE RELATIVE TO BASELINE"
    )

    print(
        "=" * 90
    )

    print(
        baseline_delta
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
        metrics_dir
    )


if __name__ == "__main__":
    main()