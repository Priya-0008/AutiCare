
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -------------------------------------------------
# 1. File locations
# -------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "resourses" / "autism_child_data.csv"
MODEL_PATH = Path(__file__).resolve().parent / "autism_model.joblib"
METRICS_PATH = Path(__file__).resolve().parent / "model_metrics.json"

# -------------------------------------------------
# 2. Load and prepare dataset
# -------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

# Repair the first column name if it contains the original file path.
columns = [str(col).strip() for col in df.columns]
columns[0] = "A1_Score"
df.columns = columns

feature_columns = [f"A{i}_Score" for i in range(1, 11)]
target_column = "Class/ASD"

required_columns = feature_columns + [target_column]

missing = [col for col in required_columns if col not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Keep only the ten questionnaire answers and the target.
df = df[required_columns].copy()

for col in feature_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[target_column] = (
    df[target_column].astype(str).str.strip().str.upper()
)

df = df.dropna()

# Only accept binary questionnaire answers and YES/NO labels.
for col in feature_columns:
    df = df[df[col].isin([0, 1])]

df = df[df[target_column].isin(["YES", "NO"])]

# -------------------------------------------------
# 3. Handle duplicate and conflicting responses
# -------------------------------------------------

# If identical questionnaire answers have different labels,
# remove that ambiguous answer combination.
label_counts = df.groupby(feature_columns)[target_column].nunique()

conflicting_groups = label_counts[label_counts > 1].index

conflict_count = len(conflicting_groups)

if conflict_count:
    row_index = pd.MultiIndex.from_frame(df[feature_columns])
    df = df.loc[~row_index.isin(conflicting_groups)].copy()

# Remove repeated questionnaire response combinations.
df = df.drop_duplicates(subset=feature_columns)

print("\nDATASET SUMMARY")
print("-----------------------------")
print("Usable unique records:", len(df))
print("Conflicting combinations removed:", conflict_count)
print("\nTarget distribution:")
print(df[target_column].value_counts())

if len(df) < 30:
    raise ValueError("Not enough usable records for a reliable train/test experiment.")

if df[target_column].nunique() != 2:
    raise ValueError("Both YES and NO classes are required.")

if df[target_column].value_counts().min() < 2:
    raise ValueError("Not enough examples in one target class.")

# -------------------------------------------------
# 4. Split training and testing data
# -------------------------------------------------

X = df[feature_columns]
y = df[target_column].map({"NO": 0, "YES": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -------------------------------------------------
# 5. Define machine-learning models
# -------------------------------------------------

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        class_weight="balanced",
        random_state=42
    ),

    "Support Vector Machine": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            class_weight="balanced",
            probability=True,
            random_state=42
        ))
    ])
}

# -------------------------------------------------
# 6. Train and evaluate each model
# -------------------------------------------------

results = {}
trained_models = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(
            y_test, predictions, zero_division=0
        )), 4),
        "recall": round(float(recall_score(
            y_test, predictions, zero_division=0
        )), 4),
        "f1_score": round(float(f1_score(
            y_test, predictions, zero_division=0
        )), 4),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist()
    }

    results[name] = metrics
    trained_models[name] = model

    print("Accuracy:", metrics["accuracy"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("F1 score:", metrics["f1_score"])

# -------------------------------------------------
# 7. Select model with highest test F1 score
# -------------------------------------------------

best_name = max(
    results,
    key=lambda name: results[name]["f1_score"]
)

best_model = trained_models[best_name]

# -------------------------------------------------
# 8. Save trained model and evaluation results
# -------------------------------------------------

joblib.dump(best_model, MODEL_PATH)

report = {
    "project": "AUTICARE",
    "experiment": "Child questionnaire classification",
    "features": feature_columns,
    "target": target_column,
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "conflicting_combinations_removed": conflict_count,
    "selected_model": best_name,
    "model_metrics": results,
    "note": (
        "Experimental classification of dataset labels only. "
        "This model is not a diagnostic tool and is not validated "
        "for clinical autism screening."
    )
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\n================================")
print("AUTICARE MODEL TRAINING COMPLETE")
print("================================")
print("Selected model:", best_name)
print("Saved model:", MODEL_PATH)
print("Saved metrics:", METRICS_PATH)

print("\nClassification report:")
print(classification_report(
    y_test,
    best_model.predict(X_test),
    target_names=["NO", "YES"],
    zero_division=0
))
