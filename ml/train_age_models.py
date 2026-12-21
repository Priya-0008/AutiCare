
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "resourses" / "kaggle_age_datasets"
OUTPUT_DIR = PROJECT_DIR / "ml"

OUTPUT_DIR.mkdir(exist_ok=True)

FEATURES = [f"A{i}" for i in range(1, 11)]

AGE_GROUPS = {
    "teen": DATA_DIR / "teen_data.csv",
    "adult": DATA_DIR / "adult_data.csv"
}


def train_age_model(group_name, data_path):

    print(f"\nTraining {group_name.upper()} model...")

    df = pd.read_csv(data_path)

    # Keep only questionnaire features and target.
    df = df[FEATURES + ["Class"]].copy()

    for column in FEATURES:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df["Class"] = (
        df["Class"].astype(str).str.strip().str.upper()
    )

    df = df.dropna()

    df = df[
        df["Class"].isin(["YES", "NO"])
    ]

    df = df[
        df[FEATURES].isin([0, 1]).all(axis=1)
    ]

    # Remove conflicting questionnaire patterns.
    conflicts = (
        df.groupby(FEATURES)["Class"].nunique()
    )

    conflicting_patterns = conflicts[conflicts > 1].index

    if len(conflicting_patterns) > 0:
        pattern_frame = pd.DataFrame(
            list(conflicting_patterns),
            columns=FEATURES
        )

        df = df.merge(
            pattern_frame.assign(_conflict=True),
            on=FEATURES,
            how="left"
        )

        df = df[df["_conflict"].isna()].drop(
            columns=["_conflict"]
        )

    # Keep one copy of each questionnaire pattern.
    df = df.drop_duplicates(subset=FEATURES)

    X = df[FEATURES]
    y = df["Class"].map({"NO": 0, "YES": 1})

    if y.nunique() != 2 or y.value_counts().min() < 2:
        print("Not enough records from both classes.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        )
    }

    results = {}
    best_model = None
    best_f1 = -1
    best_name = ""

    for name, model in models.items():

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "accuracy": round(
                accuracy_score(y_test, predictions), 4
            ),
            "precision": round(
                precision_score(
                    y_test, predictions, zero_division=0
                ), 4
            ),
            "recall": round(
                recall_score(
                    y_test, predictions, zero_division=0
                ), 4
            ),
            "f1_score": round(
                f1_score(
                    y_test, predictions, zero_division=0
                ), 4
            ),
            "confusion_matrix": confusion_matrix(
                y_test, predictions
            ).tolist()
        }

        results[name] = metrics

        print(f"\n{name}:")
        print(metrics)

        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_model = model
            best_name = name

    # Save separate files for each age group.
    model_path = OUTPUT_DIR / f"{group_name}_model.joblib"
    metrics_path = OUTPUT_DIR / f"{group_name}_metrics.json"

    joblib.dump(best_model, model_path)

    report = {
        "project": "AUTICARE",
        "age_group": group_name,
        "experiment": "Kaggle questionnaire-label classification",
        "original_records": int(len(pd.read_csv(data_path))),
        "unique_questionnaire_patterns": int(len(df)),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "features": FEATURES,
        "target": "Class",
        "selected_model": best_name,
        "model_metrics": results,
        "important_limitation": (
            "Experimental dataset-label classification only. "
            "Dataset labels are perfectly separated by the "
            "A1-A10 answer total. Results do not demonstrate "
            "clinical validity or autism diagnostic ability. "
            "This model is not connected to AUTICARE screening."
        )
    }

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\nSelected model: {best_name}")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":

    for group_name, data_path in AGE_GROUPS.items():
        train_age_model(group_name, data_path)

    print("\nBoth age-group experiments completed.")
