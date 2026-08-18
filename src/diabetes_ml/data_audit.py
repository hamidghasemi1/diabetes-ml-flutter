from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


TARGET_COLUMN = "class"

SYMPTOM_COLUMNS = [
    "Polyuria",
    "Polydipsia",
    "sudden weight loss",
    "weakness",
    "Polyphagia",
    "Genital thrush",
    "visual blurring",
    "Itching",
    "Irritability",
    "delayed healing",
    "partial paresis",
    "muscle stiffness",
    "Alopecia",
    "Obesity",
]

EXPECTED_COLUMNS = [
    "Age",
    "Gender",
    *SYMPTOM_COLUMNS,
    TARGET_COLUMN,
]


def load_dataset(
    csv_path: str | Path,
) -> pd.DataFrame:
    """
    Load and validate the raw diabetes dataset.
    """

    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}"
        )

    dataframe = pd.read_csv(
        csv_path
    )

    validate_dataset(
        dataframe
    )

    return dataframe


def validate_dataset(
    dataframe: pd.DataFrame,
) -> None:
    """
    Validate columns and categorical values.
    """

    missing_columns = set(
        EXPECTED_COLUMNS
    ) - set(
        dataframe.columns
    )

    if missing_columns:
        raise ValueError(
            "Missing expected columns: "
            f"{sorted(missing_columns)}"
        )

    invalid_gender = set(
        dataframe["Gender"].dropna().unique()
    ) - {
        "Male",
        "Female",
    }

    if invalid_gender:
        raise ValueError(
            "Unexpected Gender values: "
            f"{invalid_gender}"
        )

    for column in SYMPTOM_COLUMNS:

        invalid_values = set(
            dataframe[column]
            .dropna()
            .unique()
        ) - {
            "Yes",
            "No",
        }

        if invalid_values:
            raise ValueError(
                f"Unexpected values in "
                f"{column}: {invalid_values}"
            )

    invalid_target = set(
        dataframe[TARGET_COLUMN]
        .dropna()
        .unique()
    ) - {
        "Positive",
        "Negative",
    }

    if invalid_target:
        raise ValueError(
            "Unexpected target values: "
            f"{invalid_target}"
        )


def add_symptom_count(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add the number of active symptoms
    to every sample.
    """

    result = dataframe.copy()

    result["symptom_count"] = (
        result[SYMPTOM_COLUMNS]
        .eq("Yes")
        .sum(axis=1)
    )

    return result


def get_dataset_summary(
    dataframe: pd.DataFrame,
) -> dict:
    """
    Generate high-level dataset statistics.
    """

    duplicate_count = int(
        dataframe.duplicated().sum()
    )

    unique_dataframe = (
        dataframe.drop_duplicates()
    )

    class_counts = (
        dataframe[TARGET_COLUMN]
        .value_counts()
        .to_dict()
    )

    unique_class_counts = (
        unique_dataframe[TARGET_COLUMN]
        .value_counts()
        .to_dict()
    )

    return {
        "total_rows": int(
            len(dataframe)
        ),
        "unique_rows": int(
            len(unique_dataframe)
        ),
        "duplicate_rows": duplicate_count,
        "feature_count": int(
            len(dataframe.columns) - 1
        ),
        "symptom_feature_count": len(
            SYMPTOM_COLUMNS
        ),
        "missing_values": int(
            dataframe.isna().sum().sum()
        ),
        "class_distribution": {
            key: int(value)
            for key, value
            in class_counts.items()
        },
        "unique_class_distribution": {
            key: int(value)
            for key, value
            in unique_class_counts.items()
        },
    }


def build_symptom_count_table(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Show how the target changes as the number
    of Yes symptoms increases.

    Duplicate rows are removed first.
    """

    unique_dataframe = (
        dataframe
        .drop_duplicates()
        .copy()
    )

    unique_dataframe = add_symptom_count(
        unique_dataframe
    )

    table = pd.crosstab(
        unique_dataframe["symptom_count"],
        unique_dataframe[TARGET_COLUMN],
    )

    for column in [
        "Negative",
        "Positive",
    ]:
        if column not in table.columns:
            table[column] = 0

    table = table[
        [
            "Negative",
            "Positive",
        ]
    ]

    table["Total"] = (
        table["Negative"]
        + table["Positive"]
    )

    table["Positive Rate"] = (
        table["Positive"]
        / table["Total"]
    )

    table = table.reset_index()

    return table


def find_single_symptom_cases(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Find unique patients where exactly
    one symptom is marked Yes.
    """

    unique_dataframe = (
        dataframe
        .drop_duplicates()
        .copy()
    )

    unique_dataframe = add_symptom_count(
        unique_dataframe
    )

    cases = unique_dataframe[
        unique_dataframe[
            "symptom_count"
        ] == 1
    ].copy()

    def active_symptom(
        row: pd.Series,
    ) -> str:

        for symptom in SYMPTOM_COLUMNS:
            if row[symptom] == "Yes":
                return symptom

        return "None"

    cases["active_symptom"] = (
        cases.apply(
            active_symptom,
            axis=1,
        )
    )

    columns = [
        "Age",
        "Gender",
        "active_symptom",
        TARGET_COLUMN,
    ]

    return (
        cases[columns]
        .sort_values(
            by=[
                TARGET_COLUMN,
                "active_symptom",
                "Age",
            ]
        )
        .reset_index(
            drop=True
        )
    )


def save_symptom_count_plot(
    table: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """
    Save a chart showing Positive/Negative
    samples by number of active symptoms.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    x = table[
        "symptom_count"
    ]

    negative = table[
        "Negative"
    ]

    positive = table[
        "Positive"
    ]

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.bar(
        x,
        negative,
        label="Negative",
    )

    axis.bar(
        x,
        positive,
        bottom=negative,
        label="Positive",
    )

    axis.set_title(
        "Diabetes Class by Number of Reported Symptoms"
    )

    axis.set_xlabel(
        "Number of Yes Symptoms"
    )

    axis.set_ylabel(
        "Number of Unique Samples"
    )

    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=160,
    )

    plt.close(
        figure
    )


def run_audit(
    dataset_path: str | Path,
    reports_path: str | Path,
) -> None:
    """
    Run the complete dataset audit.
    """

    dataset_path = Path(
        dataset_path
    )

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

    dataframe = load_dataset(
        dataset_path
    )

    summary = get_dataset_summary(
        dataframe
    )

    symptom_table = (
        build_symptom_count_table(
            dataframe
        )
    )

    single_symptom_cases = (
        find_single_symptom_cases(
            dataframe
        )
    )

    summary_path = (
        metrics_directory
        / "dataset_summary.json"
    )

    symptom_table_path = (
        metrics_directory
        / "symptom_count_analysis.csv"
    )

    single_symptom_path = (
        metrics_directory
        / "single_symptom_cases.csv"
    )

    plot_path = (
        figures_directory
        / "symptom_count_distribution.png"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    symptom_table.to_csv(
        symptom_table_path,
        index=False,
    )

    single_symptom_cases.to_csv(
        single_symptom_path,
        index=False,
    )

    save_symptom_count_plot(
        symptom_table,
        plot_path,
    )

    print(
        "Dataset audit completed."
    )

    print()

    print(
        f"Rows: {summary['total_rows']}"
    )

    print(
        f"Unique rows: "
        f"{summary['unique_rows']}"
    )

    print(
        f"Duplicates: "
        f"{summary['duplicate_rows']}"
    )

    print(
        f"Missing values: "
        f"{summary['missing_values']}"
    )

    print()

    print(
        "Class distribution:"
    )

    for label, count in (
        summary[
            "class_distribution"
        ].items()
    ):
        print(
            f"  {label}: {count}"
        )

    print()

    print(
        "Unique class distribution:"
    )

    for label, count in (
        summary[
            "unique_class_distribution"
        ].items()
    ):
        print(
            f"  {label}: {count}"
        )

    print()

    print(
        "Exactly one active symptom:"
    )

    one_symptom_counts = (
        single_symptom_cases[
            TARGET_COLUMN
        ]
        .value_counts()
    )

    for label in [
        "Negative",
        "Positive",
    ]:

        print(
            f"  {label}: "
            f"{int(one_symptom_counts.get(label, 0))}"
        )

    print()

    print(
        f"Reports saved to: "
        f"{reports_path}"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Audit the Early Stage "
            "Diabetes Risk Prediction dataset."
        )
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            "data/raw/"
            "diabetes_data_upload.csv"
        ),
        help="Path to raw dataset",
    )

    parser.add_argument(
        "--reports",
        type=Path,
        default=Path(
            "reports"
        ),
        help="Output report directory",
    )

    args = parser.parse_args()

    run_audit(
        dataset_path=args.data,
        reports_path=args.reports,
    )


if __name__ == "__main__":
    main()