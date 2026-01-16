# Student Risk Prediction System - Detailed Evaluation Report

**Report Generated:** 2026-01-15 17:28:17

## Dataset Overview

### Data Quality Metrics
- Total Records: 1000
- Features: attendance_percentage, quiz_1, quiz_2, quiz_3, assignment_1, assignment_2, midterm_marks, previous_gpa, program, semester
- Target Classes: Pass, Probation, Fail

### Class Distribution

## Model Evaluations

### Logistic Regression

#### Performance Metrics
- **Training Accuracy:** 0.7913
- **Test Accuracy:** 0.7700
- **Training F1-Score:** 0.7969
- **Test F1-Score:** 0.7787
- **Cross-Validation Mean F1:** 0.7903
- **Cross-Validation Std F1:** 0.0233
- **Overfitting Indicator:** Acceptable

#### Classification Report
```
              precision    recall  f1-score   support

        Fail       0.92      0.76      0.83       132
        Pass       0.56      0.83      0.67         6
   Probation       0.60      0.79      0.68        62

    accuracy                           0.77       200
   macro avg       0.69      0.79      0.73       200
weighted avg       0.81      0.77      0.78       200

```

#### Confusion Matrix
```
[[100   0  32]
 [  0   5   1]
 [  9   4  49]]
```

---
### Random Forest

#### Performance Metrics
- **Training Accuracy:** 1.0000
- **Test Accuracy:** 0.9600
- **Training F1-Score:** 1.0000
- **Test F1-Score:** 0.9602
- **Cross-Validation Mean F1:** 0.9284
- **Cross-Validation Std F1:** 0.0220
- **Overfitting Indicator:** Acceptable

#### Classification Report
```
              precision    recall  f1-score   support

        Fail       0.98      0.96      0.97       132
        Pass       1.00      0.83      0.91         6
   Probation       0.91      0.97      0.94        62

    accuracy                           0.96       200
   macro avg       0.96      0.92      0.94       200
weighted avg       0.96      0.96      0.96       200

```

#### Confusion Matrix
```
[[127   0   5]
 [  0   5   1]
 [  2   0  60]]
```

---
### XGBoost

#### Performance Metrics
- **Training Accuracy:** 1.0000
- **Test Accuracy:** 0.9800
- **Training F1-Score:** 1.0000
- **Test F1-Score:** 0.9797
- **Cross-Validation Mean F1:** 0.9443
- **Cross-Validation Std F1:** 0.0153
- **Overfitting Indicator:** Acceptable

#### Classification Report
```
              precision    recall  f1-score   support

        Fail       0.98      1.00      0.99       132
        Pass       1.00      0.83      0.91         6
   Probation       0.98      0.95      0.97        62

    accuracy                           0.98       200
   macro avg       0.99      0.93      0.96       200
weighted avg       0.98      0.98      0.98       200

```

#### Confusion Matrix
```
[[132   0   0]
 [  0   5   1]
 [  3   0  59]]
```

---
### SVM

#### Performance Metrics
- **Training Accuracy:** 0.9500
- **Test Accuracy:** 0.8850
- **Training F1-Score:** 0.9506
- **Test F1-Score:** 0.8866
- **Cross-Validation Mean F1:** 0.8774
- **Cross-Validation Std F1:** 0.0126
- **Overfitting Indicator:** Acceptable

#### Classification Report
```
              precision    recall  f1-score   support

        Fail       0.94      0.89      0.92       132
        Pass       0.83      0.83      0.83         6
   Probation       0.78      0.87      0.82        62

    accuracy                           0.89       200
   macro avg       0.85      0.87      0.86       200
weighted avg       0.89      0.89      0.89       200

```

#### Confusion Matrix
```
[[118   0  14]
 [  0   5   1]
 [  7   1  54]]
```

---
