import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- CONFIG ----------------
DATA_PATH = "D:/ML_work/student_risk_analyzer/data/student_data.csv"
MODEL_PATH = "D:/ML_work/student_risk_analyzer/models/student_risk_model.pkl"

FEATURES = [
    "attendance_percentage",
    "quiz_1", "quiz_2", "quiz_3",
    "assignment_1", "assignment_2",
    "midterm_marks",
    "previous_gpa"
]

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---------------- LOAD DATA & MODEL ----------------
print("=" * 60)
print("MODEL EVALUATION PIPELINE")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

print(f"\n✓ Loaded model from: {MODEL_PATH}")
print(f"✓ Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")

# Recreate the same train-test split
from sklearn.model_selection import train_test_split

X = df[FEATURES]
y = df["final_result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=TEST_SIZE, 
    stratify=y, 
    random_state=RANDOM_STATE
)

print(f"\nTrain set: {len(X_train)} samples")
print(f"Test set:  {len(X_test)} samples")

# ---------------- 1. BASIC METRICS ----------------
print("\n" + "=" * 60)
print("1. BASIC PERFORMANCE METRICS")
print("=" * 60)

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate metrics for both sets
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

train_f1 = f1_score(y_train, y_train_pred, average='weighted')
test_f1 = f1_score(y_test, y_test_pred, average='weighted')

print("\nTRAINING SET:")
print(f"  Accuracy: {train_accuracy:.4f}")
print(f"  F1-Score: {train_f1:.4f}")

print("\nTEST SET:")
print(f"  Accuracy: {test_accuracy:.4f}")
print(f"  F1-Score: {test_f1:.4f}")

# Check for overfitting
accuracy_diff = train_accuracy - test_accuracy
f1_diff = train_f1 - test_f1

print("\nOVERFITTING CHECK:")
print(f"  Accuracy difference: {accuracy_diff:.4f}")
print(f"  F1-Score difference: {f1_diff:.4f}")

if accuracy_diff > 0.1 or f1_diff > 0.1:
    print("  ⚠️  WARNING: Possible overfitting detected!")
else:
    print("  ✓ Model generalizes well")

# ---------------- 2. DETAILED CLASSIFICATION REPORT ----------------
print("\n" + "=" * 60)
print("2. DETAILED CLASSIFICATION REPORT (TEST SET)")
print("=" * 60)
print(classification_report(y_test, y_test_pred))

# ---------------- 3. CONFUSION MATRIX ----------------
print("\n" + "=" * 60)
print("3. CONFUSION MATRIX (TEST SET)")
print("=" * 60)

cm = confusion_matrix(y_test, y_test_pred)
print("\nConfusion Matrix:")
print(cm)

# Calculate per-class metrics from confusion matrix
print("\nPer-Class Analysis:")
for i, class_label in enumerate(sorted(y.unique())):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp
    tn = cm.sum() - tp - fp - fn
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"\nClass '{class_label}':")
    print(f"  True Positives:  {tp}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Negatives:  {tn}")
    print(f"  Sensitivity (Recall): {sensitivity:.4f}")
    print(f"  Specificity: {specificity:.4f}")

# ---------------- 4. CROSS-VALIDATION ----------------
print("\n" + "=" * 60)
print("4. CROSS-VALIDATION (5-FOLD)")
print("=" * 60)

cv_scores = cross_val_score(model, X, y, cv=5, scoring='f1_weighted')

print(f"\nCV F1-Scores: {cv_scores}")
print(f"Mean CV F1:   {cv_scores.mean():.4f}")
print(f"Std CV F1:    {cv_scores.std():.4f}")
print(f"Min CV F1:    {cv_scores.min():.4f}")
print(f"Max CV F1:    {cv_scores.max():.4f}")

# ---------------- 5. PREDICTION EXAMPLES ----------------
print("\n" + "=" * 60)
print("5. SAMPLE PREDICTIONS (First 10 Test Cases)")
print("=" * 60)

comparison_df = pd.DataFrame({
    'Actual': y_test.values[:10],
    'Predicted': y_test_pred[:10],
    'Match': y_test.values[:10] == y_test_pred[:10]
})
print("\n", comparison_df.to_string(index=False))

# ---------------- 6. ERROR ANALYSIS ----------------
print("\n" + "=" * 60)
print("6. ERROR ANALYSIS")
print("=" * 60)

# Find misclassified samples
misclassified_mask = y_test != y_test_pred
misclassified_count = misclassified_mask.sum()
total_test = len(y_test)

print(f"\nTotal misclassifications: {misclassified_count}/{total_test}")
print(f"Error rate: {(misclassified_count/total_test)*100:.2f}%")

if misclassified_count > 0:
    print("\nFirst 5 Misclassified Examples:")
    misclassified_indices = np.where(misclassified_mask)[0][:5]
    
    for idx in misclassified_indices:
        actual_idx = X_test.index[idx]
        print(f"\nSample {actual_idx}:")
        print(f"  Actual: {y_test.iloc[idx]}, Predicted: {y_test_pred[idx]}")
        print(f"  Features: {X_test.iloc[idx].to_dict()}")

# ---------------- 7. FEATURE IMPORTANCE ----------------
print("\n" + "=" * 60)
print("7. FEATURE IMPORTANCE")
print("=" * 60)

# Check if it's a pipeline or standalone model
if hasattr(model, 'named_steps'):
    # It's a pipeline
    model_obj = model.named_steps['model']
else:
    # It's a standalone model
    model_obj = model

# Check if model has feature_importances_ (for tree-based models)
if hasattr(model_obj, 'feature_importances_'):
    importances = model_obj.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': FEATURES,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print("\n", feature_importance_df.to_string(index=False))
    
# For logistic regression, show coefficients
elif hasattr(model_obj, 'coef_'):
    coef = model_obj.coef_[0]
    feature_coef_df = pd.DataFrame({
        'Feature': FEATURES,
        'Coefficient': coef,
        'Abs_Coefficient': np.abs(coef)
    }).sort_values('Abs_Coefficient', ascending=False)
    
    print("\n", feature_coef_df.to_string(index=False))

# ---------------- 8. FINAL VERDICT ----------------
print("\n" + "=" * 60)
print("8. FINAL VERDICT")
print("=" * 60)

# Get model name
if hasattr(model, 'named_steps'):
    model_name = type(model.named_steps['model']).__name__
else:
    model_name = type(model).__name__

print(f"\n✓ Model Type: {model_name}")
print(f"✓ Test Accuracy: {test_accuracy:.4f}")
print(f"✓ Test F1-Score: {test_f1:.4f}")
print(f"✓ Cross-Val Mean F1: {cv_scores.mean():.4f}")

# Performance judgment
if test_f1 > 0.9:
    verdict = "EXCELLENT - Model performs very well"
elif test_f1 > 0.8:
    verdict = "GOOD - Model performs well"
elif test_f1 > 0.7:
    verdict = "ACCEPTABLE - Model is decent but has room for improvement"
else:
    verdict = "NEEDS IMPROVEMENT - Consider feature engineering or different models"

print(f"\n🎯 VERDICT: {verdict}")

# Overfitting check
if accuracy_diff < 0.05 and f1_diff < 0.05:
    print("✓ Generalization: Excellent (minimal overfitting)")
elif accuracy_diff < 0.1 and f1_diff < 0.1:
    print("✓ Generalization: Good (slight overfitting)")
else:
    print("⚠️  Generalization: Concerning (significant overfitting)")

print("\n" + "=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)