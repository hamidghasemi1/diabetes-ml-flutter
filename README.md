# Diabetes ML to Flutter

**Classical ML benchmarking, robustness analysis, and on-device Random Forest deployment in Flutter using SkLite.**

This project explores early-stage diabetes risk prediction from questionnaire-based symptoms, compares multiple machine learning algorithms, analyzes model behavior on edge cases, and exports a mobile-friendly **scikit-learn Random Forest** model to **SkLite JSON** for use directly inside Flutter.

> This project is intended for educational and research purposes only. It is not a medical diagnostic tool.

---

## Overview

The project started from a simple Random Forest notebook used in a Flutter application and was rebuilt into a reproducible ML pipeline focused on:

* dataset quality analysis
* classical ML benchmarking
* edge-case stress testing
* model robustness experiments
* mobile-aware model selection
* scikit-learn → SkLite conversion
* Flutter-ready feature schema
* deployment test vectors

```text
Questionnaire Dataset
        ↓
Data Audit
        ↓
Preprocessing
        ↓
Model Benchmarking
        ↓
Robustness Analysis
        ↓
Mobile Model Selection
        ↓
Random Forest
        ↓
SkLite JSON Export
        ↓
Flutter On-Device Inference
```

---

## Dataset

This project uses the **Early Stage Diabetes Risk Prediction Dataset** from the UCI Machine Learning Repository.

**Source:**
[UCI Machine Learning Repository — Early Stage Diabetes Risk Prediction](https://archive.ics.uci.edu/dataset/529/early%2Bstage%2Bdiabetes%2Brisk%2Bprediction%2Bdataset)

The dataset is questionnaire-based and contains user-provided information such as:

* Age
* Gender
* Polyuria
* Polydipsia
* Sudden weight loss
* Weakness
* Polyphagia
* Genital thrush
* Visual blurring
* Itching
* Irritability
* Delayed healing
* Partial paresis
* Muscle stiffness
* Alopecia
* Obesity

This makes the feature set suitable for a questionnaire-style mobile application without requiring laboratory measurements.

### Data Quality

The raw dataset contains:

| Property         | Value |
| ---------------- | ----: |
| Total rows       |   520 |
| Unique rows      |   251 |
| Exact duplicates |   269 |
| Missing values   |     0 |
| Input features   |    16 |

Exact duplicate rows are removed before model development to reduce the risk of identical samples appearing in both training and evaluation data.

---

## Dataset Limitation

This project should be considered an **experimental proof of concept** rather than a production-ready clinical system.

After removing exact duplicates, the dataset contains only **251 unique samples**, which is relatively small for building a robust medical machine learning model. Therefore, the reported performance may not fully represent how the model would generalize to a larger and more diverse population.

The main goal of this repository is to demonstrate the complete engineering workflow:

```text
Data Analysis
     ↓
Model Benchmarking
     ↓
Robustness Testing
     ↓
Mobile Model Selection
     ↓
scikit-learn → SkLite
     ↓
Flutter On-Device Inference
```

A future production-oriented version should repeat the same pipeline using a **larger, more diverse, and independently validated dataset**, followed by external validation before any real-world medical use.


## Model Benchmarking

Multiple classifiers were evaluated using the same preprocessing and evaluation strategy:

* Logistic Regression
* K-Nearest Neighbors
* Support Vector Machine
* Gaussian Naive Bayes
* Decision Tree
* Random Forest
* Extra Trees
* Gradient Boosting
* HistGradientBoosting
* XGBoost
* CatBoost

Evaluation includes:

* Accuracy
* Balanced Accuracy
* Precision
* Recall
* Specificity
* F1-score
* ROC-AUC
* Matthews Correlation Coefficient
* False Negatives
* Cross-validation
* Training time
* Inference time

![Model Benchmark](reports/figures/model_benchmark.png)

### Random Forest Held-Out Performance

The baseline Random Forest produced:

| Metric          |     Score |
| --------------- | --------: |
| Accuracy        | **96.1%** |
| Precision       |  **100%** |
| Recall          | **94.3%** |
| Specificity     |  **100%** |
| F1-score        | **97.1%** |
| False Positives |     **0** |
| False Negatives |     **2** |

The model was not selected based on accuracy alone. Deployment cost and edge-case behavior were also evaluated.

---

## Edge-Case Stress Testing

High standard evaluation metrics do not necessarily guarantee stable behavior on unusual user inputs.

To inspect this, synthetic questionnaire combinations were generated across:

* multiple ages
* both encoded gender values
* zero active symptoms
* exactly one active symptom
* exactly two active symptoms

More than a thousand low-symptom inputs were evaluated per model.

![Edge Case Analysis](reports/figures/edge_case_model_behavior.png)

For the baseline Random Forest:

| Input Pattern     | Positive Prediction Rate |
| ----------------- | -----------------------: |
| 0 active symptoms |                    25.0% |
| 1 active symptom  |                    36.9% |
| 2 active symptoms |                    50.6% |

The purpose of this analysis is **not** to define medical rules for synthetic patients. It is used to inspect model sensitivity, instability, and possible dataset shortcuts outside normal test-set evaluation.

---

## Robustness Experiments

Two additional Random Forest strategies were evaluated:

* class-balanced Random Forest
* controlled augmentation of real low-symptom negative training samples

![Random Forest Robustness](reports/figures/rf_robustness_comparison.png)

### Synthetic Low-Symptom Behavior

| Model        | 0 Symptoms | 1 Symptom | 2 Symptoms |
| ------------ | ---------: | --------: | ---------: |
| Baseline RF  |      25.0% |     36.9% |      50.6% |
| Balanced RF  |      16.7% |     31.6% |      43.7% |
| Augmented RF |      25.0% |     33.3% |      46.7% |

Although balancing and augmentation reduced positive predictions on synthetic low-symptom inputs, they also reduced held-out recall.

For example:

```text
Baseline RF @ 0.50
Accuracy: 96.1%
Recall:   94.3%
F1:       97.1%
FN:       2

Augmented RF @ 0.50
Accuracy: 92.2%
Recall:   88.6%
F1:       93.9%
FN:       4
```

For this reason, the augmentation strategy was **not selected for deployment**.

This experiment is intentionally kept in the repository to document the engineering decision rather than hiding an unsuccessful approach.

---

## Mobile-Aware Model Selection

Random Forest size directly affects exported model size, loading cost, and inference performance on mobile devices.

Instead of automatically deploying the largest forest, models containing between **50 and 500 trees** were compared using 5-fold cross-validation.

|   Trees | CV Accuracy |  CV Recall |      CV F1 | CV ROC-AUC |  Inference |
| ------: | ----------: | ---------: | ---------: | ---------: | ---------: |
|      50 |      93.24% |     95.41% |     95.10% |     97.52% |     361 µs |
|     100 |      93.64% |     95.41% |     95.39% |     97.33% |     639 µs |
| **150** |  **94.03%** | **96.55%** | **95.71%** | **97.57%** | **797 µs** |
|     200 |      94.03% |     96.55% |     95.71% |     97.77% |   1,070 µs |
|     300 |      94.03% |     96.55% |     95.71% |     97.59% |   1,385 µs |
|     500 |      94.03% |     96.55% |     95.71% |     97.72% |   2,139 µs |

### Why 150 Trees?

From 150 to 500 trees:

```text
Accuracy → unchanged
Recall   → unchanged
F1       → unchanged
```

while inference became significantly slower.

Therefore, the **150-tree Random Forest** was selected as the deployment model because it provides a better trade-off between predictive performance and mobile inference cost.

---

# scikit-learn → Flutter

The main deployment goal of this project is to run a trained classical ML model **directly inside Flutter without a prediction backend**.

The pipeline is:

```text
scikit-learn
     ↓
RandomForestClassifier
     ↓
SkLite LazyExport
     ↓
JSON Model
     ↓
Flutter Asset
     ↓
SkLite
     ↓
On-Device Prediction
```

---

## Export the Model with SkLite

After training the scikit-learn model:

```python
from sklite import LazyExport

exporter = LazyExport(model)

exporter.save(
    "random_forest_150_sklite.json"
)
```

The generated JSON model is included in this repository:

```text
flutter/random_forest_150_sklite.json
```

The original Python model is stored as:

```text
models/random_forest_150.pkl
```

---

## Flutter Integration

The companion Flutter application is available here:

### [Flutter Diabetes Application → sgsm74/diaease](https://github.com/sgsm74/diaease)

The Flutter project demonstrates the application side of the workflow:

```text
User Questionnaire
        ↓
Numeric Feature Vector
        ↓
SkLite Random Forest
        ↓
On-Device Prediction
```

Add SkLite:

```yaml
dependencies:
  sklite: ^1.0.0
```

Add the exported model as an asset:

```yaml
flutter:
  assets:
    - assets/random_forest_150_sklite.json
```

Then load the model:

```dart
import 'dart:convert';

import 'package:sklite/ensemble/forest.dart';
import 'package:sklite/utils/io.dart';

late RandomForestClassifier classifier;

Future<void> loadClassifier() async {
  final modelJson = await loadModel(
    'assets/random_forest_150_sklite.json',
  );

  classifier = RandomForestClassifier.fromMap(
    json.decode(modelJson),
  );
}
```

Prediction can then be performed directly on-device:

```dart
final prediction = classifier.predict(input);
```

No Python server is required for inference.

---

## ⚠️ Feature Order Matters

The order used during Flutter inference must be **exactly identical** to the order used during scikit-learn training.

The final model expects:

```text
0   Age
1   Gender
2   Polyuria
3   Polydipsia
4   Sudden Weight Loss
5   Weakness
6   Polyphagia
7   Genital Thrush
8   Visual Blurring
9   Itching
10  Irritability
11  Delayed Healing
12  Partial Paresis
13  Muscle Stiffness
14  Alopecia
15  Obesity
```

The repository includes:

```text
flutter/feature_schema.json
```

as a single reference for the deployment schema.

A correctly ordered Flutter input should follow:

```dart
final input = <double>[
  age,
  gender,
  polyuria,
  polydipsia,
  suddenWeightLoss,
  weakness,
  polyphagia,
  genitalThrush,
  visualBlurring,
  itching,
  irritability,
  delayedHealing,
  partialParesis,
  muscleStiffness,
  alopecia,
  obesity,
];
```

Changing the feature order can produce incorrect predictions even when the model itself has been converted correctly.

---

## Deployment Test Vectors

The repository also generates deterministic real and synthetic input vectors using the original scikit-learn model:

```text
flutter/parity_vectors.json
```

These vectors contain:

```json
{
  "input": [...],
  "expected_prediction": 1
}
```

They can be used by the Flutter application to validate model integration and feature ordering after replacing or updating the exported model.

---

## Project Structure

```text
diabetes-ml-flutter/
│
├── data/
│   └── raw/
│       └── diabetes_data_upload.csv
│
├── notebooks/
│   └── original_experiment.ipynb
│
├── models/
│   └── random_forest_150.pkl
│
├── src/
│   └── diabetes_ml/
│       ├── schema.py
│       ├── preprocessing.py
│       ├── data_audit.py
│       ├── benchmark.py
│       ├── edge_cases.py
│       ├── robustness.py
│       ├── robustness_stress.py
│       ├── deployment.py
│       ├── export_flutter.py
│       └── parity.py
│
├── reports/
│   ├── figures/
│   └── metrics/
│
├── flutter/
│   ├── feature_schema.json
│   ├── parity_vectors.json
│   └── random_forest_150_sklite.json
│
├── tests/
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/hamidghasemi1/diabetes-ml-flutter.git

cd diabetes-ml-flutter

python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

---

## Run the Analysis

Dataset audit:

```bash
PYTHONPATH=src python3 -m diabetes_ml.data_audit
```

Model benchmark:

```bash
PYTHONPATH=src python3 -m diabetes_ml.benchmark
```

Edge-case stress test:

```bash
PYTHONPATH=src python3 -m diabetes_ml.edge_cases
```

Random Forest robustness experiments:

```bash
PYTHONPATH=src python3 -m diabetes_ml.robustness
```

Mobile model selection:

```bash
PYTHONPATH=src python3 -m diabetes_ml.deployment
```

Export the Flutter model:

```bash
PYTHONPATH=src python3 -m diabetes_ml.export_flutter
```

Generate deployment test vectors:

```bash
PYTHONPATH=src python3 -m diabetes_ml.parity
```

---

## Key Engineering Takeaways

This project demonstrates that model deployment involves more than selecting the classifier with the highest accuracy.

The final decision considered:

```text
Predictive Performance
        +
Cross Validation
        +
False Negatives
        +
Edge-Case Behavior
        +
Model Complexity
        +
Inference Cost
        +
Flutter Compatibility
```

The final **150-tree Random Forest** was selected as a practical trade-off for on-device deployment.

---

## Companion Flutter Project

For the mobile application and UI implementation:

### [github.com/sgsm74/diaease](https://github.com/sgsm74/diaease)

---

## References

* [UCI — Early Stage Diabetes Risk Prediction Dataset](https://archive.ics.uci.edu/dataset/529/early%2Bstage%2Bdiabetes%2Brisk%2Bprediction%2Bdataset)
* [SkLite for Flutter](https://pub.dev/packages/sklite)
* [SkLite Python Export Documentation](https://sklite.readthedocs.io/en/latest/user/quickstart.html)
* [scikit-learn](https://scikit-learn.org/)

---

## Author

**Hamid Ghasemi**

AI Engineer focused on Computer Vision, Medical AI, Edge AI, and practical model deployment.
