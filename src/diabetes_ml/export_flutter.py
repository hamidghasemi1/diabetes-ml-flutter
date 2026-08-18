from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from diabetes_ml.preprocessing import prepare_dataset
from diabetes_ml.schema import FEATURE_ORDER


RANDOM_STATE = 42
N_ESTIMATORS = 150


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


def train_final_model() -> RandomForestClassifier:
    X, y = prepare_dataset(
        "data/raw/diabetes_data_upload.csv",
        remove_exact_duplicates=True,
    )

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X, y)

    return model


def save_python_model(
    model: RandomForestClassifier,
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("wb") as file:
        pickle.dump(
            model,
            file,
        )


def export_sklite_model(
    model: RandomForestClassifier,
    output_path: Path,
) -> None:

    try:
        from sklite import LazyExport

    except ImportError as exc:
        raise RuntimeError(
            "Python SkLite is required for Flutter export."
        ) from exc

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    exporter = LazyExport(model)

    exporter.save(
        str(output_path),
        indent=None,
        force_override=True,
    )


def save_feature_schema(
    output_path: Path,
) -> None:

    schema = {
        "model": "RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,

        "feature_count": len(
            FEATURE_ORDER
        ),

        "feature_order": FEATURE_ORDER,

        "encoding": {
            "Gender": {
                "Female": 0,
                "Male": 1,
            },

            "Binary symptoms": {
                "No": 0,
                "Yes": 1,
            },
        },

        "target": {
            "Negative": 0,
            "Positive": 1,
        },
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
            schema,
            file,
            indent=2,
        )


def main() -> None:

    print(
        f"Training final Random Forest "
        f"with {N_ESTIMATORS} trees..."
    )

    model = train_final_model()

    python_model_path = Path(
        "models/random_forest_150.pkl"
    )

    flutter_model_path = Path(
        "models/random_forest_150_sklite.json"
    )

    flutter_asset_path = Path(
        "flutter/random_forest_150_sklite.json"
    )

    schema_path = Path(
        "flutter/feature_schema.json"
    )

    save_python_model(
        model,
        python_model_path,
    )

    export_sklite_model(
        model,
        flutter_model_path,
    )

    # Keep a ready-to-copy Flutter asset.
    flutter_asset_path.write_bytes(
        flutter_model_path.read_bytes()
    )

    save_feature_schema(
        schema_path
    )

    print()
    print("Export completed.")
    print()

    print(
        f"Python model: "
        f"{python_model_path}"
    )

    print(
        f"Flutter model: "
        f"{flutter_model_path}"
    )

    print(
        f"Flutter-ready copy: "
        f"{flutter_asset_path}"
    )

    print(
        f"Feature schema: "
        f"{schema_path}"
    )

    print()

    print(
        f"JSON size: "
        f"{flutter_model_path.stat().st_size / 1024:.2f} KB"
    )

    print(
        f"JSON SHA256: "
        f"{sha256_file(flutter_model_path)}"
    )


if __name__ == "__main__":
    main()