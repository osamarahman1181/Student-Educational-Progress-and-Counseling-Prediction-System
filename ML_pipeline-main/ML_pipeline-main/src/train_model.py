import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

# ---------------- CONFIG ----------------
DATA_PATH = "data/student_data.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---------------- LOAD DATA ----------------
df = pd.read_csv(DATA_PATH)

FEATURES = [
    "attendance_percentage",
    "quiz_1", "quiz_2", "quiz_3",
    "assignment_1", "assignment_2",
    "midterm_marks",
    "previous_gpa"
]

X = df[FEATURES]
y = df["final_result"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

# ---------------- PIPELINES ----------------

pipelines = {
    "logistic_regression": Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "random_forest": Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])
}

# ---------------- TRAIN & EVALUATE ----------------
results = {}

print("\n Training models...\n")

for name, pipeline in pipelines.items():
    print(f"🔹 Training {name}...")
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    f1 = f1_score(y_test, preds, average="weighted")

    print(f"\n Evaluation for {name}")
    print(classification_report(y_test, preds))
    print(f"Weighted F1-score: {f1:.4f}\n")

    results[name] = {
        "pipeline": pipeline,
        "f1_score": f1
    }

# ---------------- SELECT BEST MODEL ----------------
best_model_name = max(results, key=lambda x: results[x]["f1_score"])
best_pipeline = results[best_model_name]["pipeline"]
best_f1 = results[best_model_name]["f1_score"]

print(" BEST MODEL SELECTED")
print(f"Model: {best_model_name}")
print(f"Weighted F1-score: {best_f1:.4f}")

# ---------------- SAVE BEST MODEL ----------------
joblib.dump(best_pipeline, f"{MODEL_DIR}/best_student_risk_model.pkl")

print("\n Best model pipeline saved to /models")
