from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from diabetes_ml.preprocessing import prepare_dataset
from diabetes_ml.schema import (
    FEATURE_ORDER,
    SYMPTOM_COLUMNS,
)


RANDOM_STATE = 42


def sha256_file(
    path: Path,
) -> str:
    """
    Calculate SHA256 checksum for the exported model.
    """

    hasher = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


def load_python_model(
    path: Path,
):
    """
    Load the final scikit-learn model.
    """

    if not path.is_file():
        raise FileNotFoundError(
            f"Python model not found: {path}"
        )

    with path.open("rb") as file:
        return pickle.load(file)


def make_synthetic_case(
    age: int,
    gender: str,
    active_symptoms: list[str],
) -> pd.DataFrame:
    """
    Build one deterministic synthetic model input.

    Gender:
        Female -> 0
        Male   -> 1
    """

    unknown_symptoms = (
        set(active_symptoms)
        - set(SYMPTOM_COLUMNS)
    )

    if unknown_symptoms:
        raise ValueError(
            f"Unknown symptoms: "
            f"{sorted(unknown_symptoms)}"
        )

    row = {
        feature: 0.0
        for feature in FEATURE_ORDER
    }

    row["Age"] = float(age)

    row["Gender"] = (
        1.0
        if gender == "Male"
        else 0.0
    )

    for symptom in active_symptoms:
        row[symptom] = 1.0

    return pd.DataFrame(
        [row],
        columns=FEATURE_ORDER,
    )


def create_real_cases(
    model,
    X: pd.DataFrame,
    count: int = 20,
) -> list[dict]:
    """
    Select deterministic real samples from the dataset.
    """

    sample_count = min(
        count,
        len(X),
    )

    sampled = X.sample(
        n=sample_count,
        random_state=RANDOM_STATE,
    )

    cases = []

    for case_number, (
        original_index,
        row,
    ) in enumerate(
        sampled.iterrows(),
        start=1,
    ):

        frame = pd.DataFrame(
            [row],
            columns=FEATURE_ORDER,
        )

        prediction = int(
            model.predict(frame)[0]
        )

        cases.append(
            {
                "id": (
                    f"real_{case_number:02d}"
                ),
                "source": "real_dataset",
                "dataset_index": int(
                    original_index
                ),
                "input": [
                    float(row[feature])
                    for feature
                    in FEATURE_ORDER
                ],
                "expected_prediction":
                    prediction,
            }
        )

    return cases


def create_synthetic_cases(
    model,
) -> list[dict]:
    """
    Create hand-picked cases that are useful for
    checking edge-case parity between Python and Flutter.
    """

    definitions = [
        (
            "female_25_no_symptoms",
            25,
            "Female",
            [],
        ),
        (
            "male_25_no_symptoms",
            25,
            "Male",
            [],
        ),
        (
            "female_60_no_symptoms",
            60,
            "Female",
            [],
        ),
        (
            "male_60_no_symptoms",
            60,
            "Male",
            [],
        ),

        (
            "female_polyuria_only",
            45,
            "Female",
            ["Polyuria"],
        ),
        (
            "male_polyuria_only",
            45,
            "Male",
            ["Polyuria"],
        ),

        (
            "female_polydipsia_only",
            45,
            "Female",
            ["Polydipsia"],
        ),
        (
            "male_polydipsia_only",
            45,
            "Male",
            ["Polydipsia"],
        ),

        (
            "female_obesity_only",
            45,
            "Female",
            ["Obesity"],
        ),
        (
            "male_obesity_only",
            45,
            "Male",
            ["Obesity"],
        ),

        (
            "female_polyuria_polydipsia",
            50,
            "Female",
            [
                "Polyuria",
                "Polydipsia",
            ],
        ),
        (
            "male_polyuria_polydipsia",
            50,
            "Male",
            [
                "Polyuria",
                "Polydipsia",
            ],
        ),
    ]

    cases = []

    for (
        case_id,
        age,
        gender,
        symptoms,
    ) in definitions:

        frame = make_synthetic_case(
            age=age,
            gender=gender,
            active_symptoms=symptoms,
        )

        prediction = int(
            model.predict(frame)[0]
        )

        cases.append(
            {
                "id": case_id,
                "source": "synthetic",
                "input": (
                    frame.iloc[0]
                    .astype(float)
                    .tolist()
                ),
                "expected_prediction":
                    prediction,
            }
        )

    return cases


def main() -> None:

    python_model_path = Path(
        "models/random_forest_150.pkl"
    )

    flutter_model_path = Path(
        "flutter/"
        "random_forest_150_sklite.json"
    )

    output_path = Path(
        "flutter/parity_vectors.json"
    )

    if not flutter_model_path.is_file():
        raise FileNotFoundError(
            "Flutter JSON model not found: "
            f"{flutter_model_path}"
        )

    model = load_python_model(
        python_model_path
    )

    X, _ = prepare_dataset(
        "data/raw/"
        "diabetes_data_upload.csv",
        remove_exact_duplicates=True,
    )

    real_cases = create_real_cases(
        model=model,
        X=X,
        count=20,
    )

    synthetic_cases = (
        create_synthetic_cases(
            model=model,
        )
    )

    cases = (
        real_cases
        + synthetic_cases
    )

    parity_data = {
        "model":
            "RandomForestClassifier",

        "trees": 150,

        "model_sha256":
            sha256_file(
                flutter_model_path
            ),

        "feature_count":
            len(FEATURE_ORDER),

        "feature_order":
            FEATURE_ORDER,

        "case_count":
            len(cases),

        "cases":
            cases,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            parity_data,
            file,
            indent=2,
        )

    print(
        "Parity vectors generated."
    )

    print(
        f"Real cases: "
        f"{len(real_cases)}"
    )

    print(
        f"Synthetic cases: "
        f"{len(synthetic_cases)}"
    )

    print(
        f"Total cases: "
        f"{len(cases)}"
    )

    print(
        f"Feature count: "
        f"{len(FEATURE_ORDER)}"
    )

    print(
        f"Output: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()