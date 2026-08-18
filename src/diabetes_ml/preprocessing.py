from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from diabetes_ml.schema import (
    FEATURE_ORDER,
    GENDER_MAPPING,
    SYMPTOM_COLUMNS,
    TARGET_COLUMN,
    TARGET_MAPPING,
    YES_NO_MAPPING,
)


def load_raw_dataset(
    path: str | Path,
) -> pd.DataFrame:
    """
    Load the original diabetes dataset.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    return pd.read_csv(path)


def remove_duplicates(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Remove exact duplicate rows.

    This prevents identical samples from appearing
    in both training and test sets.
    """

    return (
        dataframe
        .drop_duplicates()
        .reset_index(drop=True)
    )


def encode_dataset(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Convert categorical values to numeric values.

    Output feature order is fixed and must also
    be preserved during Flutter inference.
    """

    encoded = dataframe.copy()

    encoded["Gender"] = (
        encoded["Gender"]
        .map(GENDER_MAPPING)
    )

    for column in SYMPTOM_COLUMNS:
        encoded[column] = (
            encoded[column]
            .map(YES_NO_MAPPING)
        )

    encoded[TARGET_COLUMN] = (
        encoded[TARGET_COLUMN]
        .map(TARGET_MAPPING)
    )

    if encoded.isna().any().any():
        raise ValueError(
            "Encoding produced missing values. "
            "Check unexpected categorical values."
        )

    X = encoded[
        FEATURE_ORDER
    ].astype(float)

    y = encoded[
        TARGET_COLUMN
    ].astype(int)

    return X, y


def prepare_dataset(
    dataset_path: str | Path,
    remove_exact_duplicates: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load and prepare the dataset for modeling.
    """

    dataframe = load_raw_dataset(
        dataset_path
    )

    if remove_exact_duplicates:
        dataframe = remove_duplicates(
            dataframe
        )

    return encode_dataset(
        dataframe
    )


def create_train_test_split(
    dataset_path: str | Path,
    test_size: float = 0.20,
    random_state: int = 42,
):
    """
    Create one reproducible stratified train/test split.

    The test set remains untouched during model
    selection and augmentation experiments.
    """

    X, y = prepare_dataset(
        dataset_path
    )

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )