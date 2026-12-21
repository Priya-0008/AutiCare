
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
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

# ==========================================
# 1. FILE LOCATIONS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "resourses" / "autism_child_data.csv"

MODEL_PATH = Path(__file__).resolve().parent / "experiment_autism_model.joblib"

METRICS_PATH = Path(__file__).resolve().parent / "experiment_metrics.json"


# ==========================================
# 2. LOAD DATASET
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

# Fix the unusual first column name in memory only.
columns = list(df.columns)
columns[0] = "A1_Score"
df.columns = columns

feature_columns = [
    f"A{i}_Score" for i in range(1, 11)
]

target_column = "Class/ASD"

required_columns = feature_columns + [target_column]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[required_columns].copy()

for col in feature_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[target_column] = (
    df[target_column].astype(str).str.strip().str.upper()
)

df = df.dropna()

for col in feature_columns:
    df = df[df[col].isin([0, 1])]

df = df[df[target_column].isin(["YES", "NO"])]

# ==========================================
# 3. HANDLE DUPLICATE ANSWER COMBINATIONS
# ==========================================

# Keep identical answers in the same group.
# Remove combinations associated with conflicting labels.

label_counts = df.groupby(feature_columns)[target_column].nunique()

conflicting_groups = label_counts[
    label_counts > 1
].index

conflict_count = len(conflicting_groups)

if conflict_count:
    row_index = pd.MultiIndex.from_frame(
        df[feature_columns]
    )

    df = df.loc[
        ~row_index.isin(conflicting_groups)
    ].copy()

# Retain one copy of each unique answer combination.
df = df.drop_duplicates(
    subset=feature_columns
).copy()

print("\nDATASET SUMMARY")
print("------------------------------")
print("Usable unique records:", len(df))
print("Conflicting combinations removed:", conflict_count)
print("\nClass distribution:")
print(df[target_column].value_counts())

if len(df) < 30:
    raise ValueError("Not enough unique records.")

if df[target_column].nunique() != 2:
    raise ValueError("Both YES and NO classes are required.")

# ==========================================
# 4. PREPARE FEATURES AND LABELS
# ==========================================

X = df[feature_columns]

y = df[target_column].map({
    "NO": 0,
    "YES": 1
})

# Group by identical questionnaire answers.
groups = df[feature_columns].astype(str).agg(
    "|".join,
    axis=1
)

# ==========================================
# 5. GROUPED TRAIN/TEST SPLIT
# ==========================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

if y_train.nunique() != 2 or y_test.nunique() != 2:
    raise ValueError(
        "The grouped split did not include both classes. "
        "A different split strategy is needed."
    )

print("\nTRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

# ==========================================
# 6. DEFINE ML ALGORITHMS
# ==========================================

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

# ==========================================
# 7. TRAIN AND EVALUATE
# ==========================================

results = {}
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            float(accuracy_score(y_test, predictions)), 4
        ),

        "precision": round(
            float(precision_score(
                y_test, predictions, zero_division=0
            )), 4
        ),

        "recall": round(
            float(recall_score(
                y_test, predictions, zero_division=0
            )), 4
        ),

        "f1_score": round(
            float(f1_score(
                y_test, predictions, zero_division=0
            )), 4
        ),

        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).tolist()
    }

    results[name] = metrics
    trained_models[name] = model

    print("Accuracy:", metrics["accuracy"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("F1 score:", metrics["f1_score"])

# ==========================================
# 8. SELECT BEST EXPERIMENTAL MODEL
# ==========================================

best_name = max(
    results,
    key=lambda name: results[name]["f1_score"]
)

best_model = trained_models[best_name]

# ==========================================
# 9. SAVE SEPARATE EXPERIMENT FILES
# ==========================================

joblib.dump(best_model, MODEL_PATH)

report = {
    "project": "AUTICARE",

    "experiment": "Grouped child dataset classification",

    "features": feature_columns,

    "target": target_column,

    "training_records": len(X_train),

    "testing_records": len(X_test),

    "unique_records": len(df),

    "conflicting_combinations_removed": conflict_count,

    "split_method": "GroupShuffleSplit",

    "selected_model": best_name,

    "model_metrics": results,

    "note": (
        "Experimental classification of dataset labels only. "
        "The dataset labels are perfectly separated by the "
        "A1-A10 answer total. Results do not demonstrate "
        "clinical validity or autism diagnostic ability."
    )
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# ==========================================
# 10. DISPLAY FINAL RESULTS
# ==========================================

print("\n====================================")
print("AUTICARE EXPERIMENT COMPLETE")
print("====================================")

print("Selected model:", best_name)

print("Saved model:", MODEL_PATH)

print("Saved metrics:", METRICS_PATH)

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    best_model.predict(X_test),
    labels=[0, 1],
    target_names=["NO", "YES"],
    zero_division=0
))
